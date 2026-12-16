import gc
import math
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForMultimodalLM
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts
from peft import LoraConfig, get_peft_model

MODEL_ID = "thinkingmachines/Inkling-2-Mini-Base"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

NUMERIC_KEYS = [
    "nvme_util_pct",
    "nvme_hit_rate",
    "dirty_ratio_pct",
    "nvme_waf",
    "nvme_p99_ms",
    "ssd_iops_k",
    "ssd_qdepth",
    "compaction_backlog_gb",
    "ssd_p99_ms",
    "cold_data_pct",
    "hdd_bw_mbps",
    "cost_per_tb_usd",
    "rw_ratio",
    "zipf_skew",
    "top_tenant_iops_share",
    "hot_shift_rate",
    "delta_p99_ms",
    "sla_target_ms",
]


def extract_numeric_tensor(states: list[dict], device: str | torch.device = "cuda:0") -> torch.Tensor:
    vals = [[float(s[k]) for k in NUMERIC_KEYS] for s in states]
    return torch.tensor(vals, device=device, dtype=torch.float32)


def quantize_3d_per_row_int8(w_tensor: torch.Tensor, chunk_size: int = 32):
    """Symmetric per-row int8 quantization along the last dim."""
    n_exp, rows, cols = w_tensor.shape
    q_out = torch.empty((n_exp, rows, cols), dtype=torch.int8, device="cpu")
    s_out = torch.empty((n_exp, rows, 1), dtype=torch.bfloat16, device="cpu")
    for start in range(0, n_exp, chunk_size):
        end = min(start + chunk_size, n_exp)
        chunk = w_tensor[start:end].detach().float()
        max_abs = chunk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale_bf16 = (max_abs / 127.0).to(torch.bfloat16)
        q_chunk = torch.round(chunk / scale_bf16.float().clamp(min=1e-8)).clamp(-127, 127).to(torch.int8)
        q_out[start:end] = q_chunk
        s_out[start:end] = scale_bf16
    return q_out, s_out


class Int8Inkling2LoopExperts(nn.Module):
    """Frozen per-row INT8 MoE experts with on-the-fly BF16 dequantization for hit experts only."""

    def __init__(self, orig: Inkling2LoopExperts, chunk_size: int = 32):
        super().__init__()
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.act_fn = orig.act_fn

        gu_q, gu_s = quantize_3d_per_row_int8(orig.gate_up_proj, chunk_size=chunk_size)
        dn_q, dn_s = quantize_3d_per_row_int8(orig.down_proj, chunk_size=chunk_size)
        self.register_buffer("gate_up_q", gu_q, persistent=False)
        self.register_buffer("gate_up_scale", gu_s, persistent=False)
        self.register_buffer("down_q", dn_q, persistent=False)
        self.register_buffer("down_scale", dn_s, persistent=False)

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate, up)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            w_gu = self.gate_up_q[expert_idx].to(current_state.dtype) * self.gate_up_scale[expert_idx]
            w_dn = self.down_q[expert_idx].to(current_state.dtype) * self.down_scale[expert_idx]
            current_hidden_states = self._apply_gate(F.linear(current_state, w_gu))
            current_hidden_states = F.linear(current_hidden_states, w_dn)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states.to(hidden_states.dtype)


def quantize_3d_group_int4(w_tensor: torch.Tensor, group_size: int = 128, chunk_size: int = 8):
    """Symmetric group-wise int4 quantization packed into uint8 along the last dim."""
    n_exp, rows, cols = w_tensor.shape
    assert cols % 2 == 0, f"Expected even cols for packed int4, got {cols}"
    g_size = group_size if cols % group_size == 0 else math.gcd(cols, group_size)
    assert g_size >= 2 and cols % g_size == 0, f"Invalid group size {g_size} for cols={cols}"
    n_groups = cols // g_size
    q_out = torch.empty((n_exp, rows, cols // 2), dtype=torch.uint8, device="cpu")
    s_out = torch.empty((n_exp, rows, n_groups, 1), dtype=torch.bfloat16, device="cpu")
    for start in range(0, n_exp, chunk_size):
        end = min(start + chunk_size, n_exp)
        chunk = w_tensor[start:end].detach().float().view(end - start, rows, n_groups, g_size)
        max_abs = chunk.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale_bf16 = (max_abs / 7.0).to(torch.bfloat16)
        q = torch.round(chunk / scale_bf16.float().clamp(min=1e-8)).clamp(-7, 7).to(torch.int8)
        u = (q + 8).to(torch.uint8).reshape(end - start, rows, cols)
        packed = (u[..., 0::2] << 4) | (u[..., 1::2] & 0x0F)
        q_out[start:end] = packed
        s_out[start:end] = scale_bf16
    return q_out, s_out


def _dequant_int4(packed: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    u_hi = (packed >> 4).to(torch.int8) - 8
    u_lo = (packed & 0x0F).to(torch.int8) - 8
    unpacked = torch.stack((u_hi, u_lo), dim=-1).view(packed.shape[0], scale.shape[1], -1)
    return (unpacked.to(dtype) * (scale if scale.dtype == dtype else scale.to(dtype))).reshape(packed.shape[0], -1)


class Int4Inkling2LoopExperts(nn.Module):
    """Frozen group-128 packed INT4 MoE experts with on-the-fly BF16 dequantization for hit experts only."""

    def __init__(self, orig: Inkling2LoopExperts, group_size: int = 128, chunk_size: int = 8):
        super().__init__()
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.act_fn = orig.act_fn

        gu_q, gu_s = quantize_3d_group_int4(orig.gate_up_proj, group_size=group_size, chunk_size=chunk_size)
        dn_q, dn_s = quantize_3d_group_int4(orig.down_proj, group_size=group_size, chunk_size=chunk_size)
        self.register_buffer("gate_up_q", gu_q, persistent=False)
        self.register_buffer("gate_up_scale", gu_s, persistent=False)
        self.register_buffer("down_q", dn_q, persistent=False)
        self.register_buffer("down_scale", dn_s, persistent=False)

    def _apply_gate(self, gate_up: torch.Tensor) -> torch.Tensor:
        gate, up = gate_up.chunk(2, dim=-1)
        return self.act_fn(gate, up)

    def forward(
        self, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states, dtype=torch.float32)
        with torch.no_grad():
            expert_mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
            expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx in expert_hit:
            expert_idx = expert_idx[0]
            if expert_idx == self.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]
            w_gu = _dequant_int4(self.gate_up_q[expert_idx], self.gate_up_scale[expert_idx], current_state.dtype)
            w_dn = _dequant_int4(self.down_q[expert_idx], self.down_scale[expert_idx], current_state.dtype)
            current_hidden_states = self._apply_gate(F.linear(current_state, w_gu))
            current_hidden_states = F.linear(current_hidden_states, w_dn)
            current_hidden_states = current_hidden_states * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, current_hidden_states.to(final_hidden_states.dtype))

        return final_hidden_states.to(hidden_states.dtype)


def find_lm_backbone(peft_model: nn.Module) -> nn.Module:
    """Locate inner transformer backbone module containing layers and embed_tokens."""
    base = peft_model.get_base_model() if hasattr(peft_model, "get_base_model") else peft_model
    candidates = []
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        candidates.append(base.model.language_model)
    if hasattr(base, "language_model"):
        candidates.append(base.language_model)
    for mod in candidates:
        if hasattr(mod, "layers") and hasattr(mod, "embed_tokens"):
            return mod
    for name, mod in peft_model.named_modules():
        if name.endswith("language_model") and hasattr(mod, "layers") and hasattr(mod, "embed_tokens"):
            return mod
    raise RuntimeError("Failed to discover inner language_model backbone with layers and embed_tokens!")


class JevV2DecisionHead(nn.Module):
    """Single-forward multi-head Jev V2 module: Attention Pooling + 18-dim Numeric Bypass + 4 Parallel Typed Heads."""

    def __init__(self, hidden_dim: int, num_dim: int = 18, n_classes: int = 6):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_dim = num_dim
        self.n_classes = n_classes

        self.register_buffer("feat_mean", torch.zeros(1, hidden_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(1, hidden_dim, dtype=torch.float32))
        self.register_buffer("num_mean", torch.zeros(1, num_dim, dtype=torch.float32))
        self.register_buffer("num_std", torch.ones(1, num_dim, dtype=torch.float32))

        self.attn_query = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(self.attn_query.weight)

        self.llm_trunk = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
        )
        self.num_enc = nn.Sequential(
            nn.Linear(num_dim, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.05),
            nn.Linear(64, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
        )

        self.ins_head = nn.Linear(320, n_classes)
        self.act_head = nn.Linear(320 + n_classes, n_classes)
        self.risk_head = nn.Linear(320 + n_classes, n_classes)
        self.p99_head = nn.Linear(320 + n_classes, n_classes)

        self.log_temp_ins = nn.Parameter(torch.zeros(()))
        self.log_temp_act = nn.Parameter(torch.zeros(()))

    def reset_head_weights(self):
        nn.init.zeros_(self.attn_query.weight)
        for seq in (self.llm_trunk, self.num_enc):
            for m in seq:
                if hasattr(m, "reset_parameters"):
                    m.reset_parameters()
        self.ins_head.reset_parameters()
        self.act_head.reset_parameters()
        self.risk_head.reset_parameters()
        self.p99_head.reset_parameters()
        with torch.no_grad():
            self.log_temp_ins.zero_()
            self.log_temp_act.zero_()

    def forward(self, H: torch.Tensor, attn_mask: torch.Tensor, x_num: torch.Tensor):
        H_std = (
            (H.float() - self.feat_mean.unsqueeze(1)) / self.feat_std.unsqueeze(1).clamp(min=1e-2)
        ).clamp(-10.0, 10.0)
        scores = self.attn_query(H_std).squeeze(-1).masked_fill(attn_mask == 0, -1e4)
        attn_w = torch.softmax(scores, dim=-1)
        h_pool = (H_std * attn_w.unsqueeze(-1)).sum(dim=1)

        x_std = ((x_num.float() - self.num_mean) / self.num_std.clamp(min=1e-2)).clamp(-10.0, 10.0)
        z_fused = torch.cat([self.llm_trunk(h_pool), self.num_enc(x_std)], dim=-1)

        t_ins = torch.exp(torch.clamp(self.log_temp_ins, -0.5, 1.5))
        ins_logits = self.ins_head(z_fused) / t_ins
        ins_probs = torch.softmax(ins_logits, dim=-1)

        cond = torch.cat([z_fused, ins_probs], dim=-1)
        t_act = torch.exp(torch.clamp(self.log_temp_act, -0.5, 1.5))
        act_logits = self.act_head(cond) / t_act
        act_probs = torch.softmax(act_logits, dim=-1)

        risk_logits = self.risk_head(cond)
        risk_probs = torch.sigmoid(risk_logits)
        pred_p99_ms = 20.0 * F.softplus(self.p99_head(cond)) + 3.0
        return ins_logits, act_logits, risk_logits, ins_probs, act_probs, risk_probs, pred_p99_ms


total_vram_gb = torch.cuda.mem_get_info(0)[1] / 1024**3
print(f"Detected GPU VRAM: {total_vram_gb:.2f} GB")

print("=== Step 1: Loading Tokenizer ===")
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
print(f"Tokenizer loaded in {time.perf_counter() - t0:.1f}s | vocab_size={len(tokenizer)} | eos_id={tokenizer.eos_token_id}")

if total_vram_gb >= 75.0:
    print("\n=== Step 2: Direct BF16 Load onto High-VRAM GPU ===")
    t0 = time.perf_counter()
    base_model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        token=False,
    )
    JEV_MICRO_BS = 4
    JEV_EVAL_BS = 8
    JEV_QUANT_MODE = "BF16"
    print(f"Direct GPU load complete in {time.perf_counter() - t0:.1f}s")
elif total_vram_gb >= 35.0:
    print("\n=== Step 2: Loading Model onto CPU & Streaming INT8 Experts onto GPU ===")
    t0 = time.perf_counter()
    base_model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        token=False,
    )
    print(f"CPU load complete in {time.perf_counter() - t0:.1f}s ({type(base_model).__name__})")

    pruned_names = []
    if hasattr(base_model, "lm_head"):
        base_model.lm_head = nn.Identity()
        pruned_names.append("base_model.lm_head")
    for cname, container in [("base_model", base_model), ("base_model.model", getattr(base_model, "model", None))]:
        if container is None:
            continue
        for attr in ("vision_tower", "multi_modal_projector", "vision_model", "visual"):
            if hasattr(container, attr):
                setattr(container, attr, nn.Identity())
                pruned_names.append(f"{cname}.{attr}")
    print("Pruned unused modules on CPU:", pruned_names)
    gc.collect()

    t0 = time.perf_counter()
    expert_names = [name for name, mod in base_model.named_modules() if isinstance(mod, Inkling2LoopExperts)]
    for name in expert_names:
        parent_name, _, attr = name.rpartition(".")
        parent = base_model.get_submodule(parent_name)
        orig_mod = getattr(parent, attr)
        q_mod = Int8Inkling2LoopExperts(orig_mod, chunk_size=32).to("cuda:0")
        setattr(parent, attr, q_mod)
        del orig_mod
        gc.collect()
    print(f"Compressed {len(expert_names)} MoE expert modules to INT8 on GPU in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    base_model = base_model.to("cuda:0")
    JEV_MICRO_BS = 4
    JEV_EVAL_BS = 8
    JEV_QUANT_MODE = "INT8"
    print(f"Moved remaining base weights to cuda:0 in {time.perf_counter() - t0:.1f}s")
else:
    print("\n=== Step 2: <35GB GPU Mode -> Pruning Unused Non-LM Heads & Streaming Group-128 INT4 Experts ===")
    t0 = time.perf_counter()
    base_model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        token=False,
    )
    print(f"CPU load complete in {time.perf_counter() - t0:.1f}s ({type(base_model).__name__})")

    pruned_names = []
    if hasattr(base_model, "lm_head"):
        base_model.lm_head = nn.Identity()
        pruned_names.append("base_model.lm_head")
    for cname, container in [("base_model", base_model), ("base_model.model", getattr(base_model, "model", None))]:
        if container is None:
            continue
        for attr in ("vision_tower", "multi_modal_projector", "vision_model", "visual"):
            if hasattr(container, attr):
                setattr(container, attr, nn.Identity())
                pruned_names.append(f"{cname}.{attr}")
    print("Pruned unused modules on CPU:", pruned_names)
    gc.collect()

    t0 = time.perf_counter()
    expert_names = [name for name, mod in base_model.named_modules() if isinstance(mod, Inkling2LoopExperts)]
    for name in expert_names:
        parent_name, _, attr = name.rpartition(".")
        parent = base_model.get_submodule(parent_name)
        orig_mod = getattr(parent, attr)
        q_mod = Int4Inkling2LoopExperts(orig_mod, group_size=128, chunk_size=8).to("cuda:0")
        setattr(parent, attr, q_mod)
        del orig_mod
        gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:
        pass
    print(f"Compressed {len(expert_names)} MoE expert modules to Group-128 INT4 on GPU in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    base_model = base_model.to("cuda:0")
    JEV_MICRO_BS = 4
    JEV_EVAL_BS = 8
    JEV_QUANT_MODE = "INT4_G128"
    print(f"Moved remaining base weights to cuda:0 in {time.perf_counter() - t0:.1f}s | JEV_MICRO_BS={JEV_MICRO_BS} JEV_EVAL_BS={JEV_EVAL_BS}")

torch.cuda.synchronize()
alloc_gb = torch.cuda.memory_allocated() / 1024**3
free_b, total_b = torch.cuda.mem_get_info(0)
print(f"VRAM after base load -> allocated: {alloc_gb:.2f} GB | free: {free_b/1024**3:.2f}/{total_b/1024**3:.2f} GB")

print("\n=== Step 3: Attaching Light LoRA ===")
attn_target_full_names = [
    name
    for name, mod in base_model.named_modules()
    if isinstance(mod, nn.Linear)
    and "language_model." in name
    and ".self_attn." in name
    and mod.weight.dtype == torch.bfloat16
    and name.endswith(("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj"))
]
print(f"Found {len(attn_target_full_names)} BF16 language-model attention leaf Linear modules.")
assert len(attn_target_full_names) > 0, "No BF16 language-model attention leaf Linear modules found!"

lora_cfg = LoraConfig(
    r=16,
    lora_alpha=32,
    lora_dropout=0.05,
    target_modules=attn_target_full_names,
    bias="none",
    task_type="CAUSAL_LM",
)
model = get_peft_model(base_model, lora_cfg)
model.config.use_cache = False
if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
    try:
        model.base_model.model.config.use_cache = False
    except Exception:
        pass
try:
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    print("Gradient checkpointing enabled (use_reentrant=False)")
except Exception as e:
    print(f"use_reentrant=False fallback ({e}), enabling default gradient checkpointing")
    model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.print_trainable_parameters()

print("\n=== Step 4: Discovering Inner LM Backbone & Creating JevV2DecisionHead ===")
lm_backbone = find_lm_backbone(model)
lm_backbone.config.use_cache = False
print("Discovered lm_backbone:", type(lm_backbone).__name__)

model.eval()
dummy_enc = tokenizer(["Storage telemetry state check."], return_tensors="pt", padding=True).to("cuda:0")
with torch.no_grad():
    bb_out = lm_backbone(
        input_ids=dummy_enc["input_ids"],
        attention_mask=dummy_enc["attention_mask"],
        use_cache=False,
    )
hidden_dim = int(bb_out.last_hidden_state.shape[-1])
print(f"Detected backbone hidden_dim D = {hidden_dim}")
del dummy_enc, bb_out

jev_head = JevV2DecisionHead(hidden_dim=hidden_dim, num_dim=len(NUMERIC_KEYS), n_classes=6).to("cuda:0", dtype=torch.float32)
print(f"Created JevV2DecisionHead on cuda:0 (FP32) | trainable params: {sum(p.numel() for p in jev_head.parameters()):,}")


def jev_v2_forward(prompts: list[str], states: list[dict], batch_size: int | None = None):
    """Single-forward pass through lm_backbone (compact prompt, zero lm_head) + JevV2DecisionHead."""
    if batch_size is None or len(prompts) <= batch_size:
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda:0")
        bb_out = lm_backbone(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        )
        x_num = extract_numeric_tensor(states, device="cuda:0")
        return jev_head(bb_out.last_hidden_state.float(), enc["attention_mask"], x_num)

    chunks = [[] for _ in range(7)]
    for start in range(0, len(prompts), batch_size):
        outs = jev_v2_forward(prompts[start : start + batch_size], states[start : start + batch_size], batch_size=None)
        for j in range(7):
            chunks[j].append(outs[j])
    return tuple(torch.cat(c, dim=0) for c in chunks)


print(f"\n=== Step 5: Forward + Backward Probe (Zero lm_head! micro_bs={JEV_MICRO_BS}) ===")
sample_prompts = [
    (
        "### Storage Telemetry\n"
        "NVMe: util=88% hit=0.52 dirty=24% waf=2.6 p99=4.1ms | SSD: iops=38k qd=14 comp=26GB p99=22.4ms | "
        "HDD: cold=56% bw=145MB/s cost=$68/TB | Workload: rw=0.61 zipf=0.88 top_tenant=0.25 hot_shift=0.45 dp99=+6.2ms sla=16.5ms\n"
        "### Jev Decision State\n"
    ),
    (
        "### Storage Telemetry\n"
        "NVMe: util=52% hit=0.39 dirty=22% waf=1.3 p99=3.6ms | SSD: iops=78k qd=16 comp=22GB p99=25.1ms | "
        "HDD: cold=16% bw=152MB/s cost=$38/TB | Workload: rw=0.58 zipf=0.92 top_tenant=0.23 hot_shift=0.63 dp99=+9.4ms sla=16.5ms\n"
        "### Jev Decision State\n"
    ),
]
sample_states = [
    {
        "nvme_util_pct": 88.0, "nvme_hit_rate": 0.52, "dirty_ratio_pct": 24.0, "nvme_waf": 2.6,
        "nvme_p99_ms": 4.1, "ssd_iops_k": 38.0, "ssd_qdepth": 14.0, "compaction_backlog_gb": 26.0,
        "ssd_p99_ms": 22.4, "cold_data_pct": 56.0, "hdd_bw_mbps": 145.0, "cost_per_tb_usd": 68.0,
        "rw_ratio": 0.61, "zipf_skew": 0.88, "top_tenant_iops_share": 0.25, "hot_shift_rate": 0.45,
        "delta_p99_ms": 6.2, "sla_target_ms": 16.5,
    },
    {
        "nvme_util_pct": 52.0, "nvme_hit_rate": 0.39, "dirty_ratio_pct": 22.0, "nvme_waf": 1.3,
        "nvme_p99_ms": 3.6, "ssd_iops_k": 78.0, "ssd_qdepth": 16.0, "compaction_backlog_gb": 22.0,
        "ssd_p99_ms": 25.1, "cold_data_pct": 16.0, "hdd_bw_mbps": 152.0, "cost_per_tb_usd": 38.0,
        "rw_ratio": 0.58, "zipf_skew": 0.92, "top_tenant_iops_share": 0.23, "hot_shift_rate": 0.63,
        "delta_p99_ms": 9.4, "sla_target_ms": 16.5,
    },
]

lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
head_params = [p for p in jev_head.parameters() if p.requires_grad]

torch.cuda.reset_peak_memory_stats()
model.train()
jev_head.train()
probe_prompts = [sample_prompts[i % 2] for i in range(JEV_MICRO_BS)]
probe_states = [sample_states[i % 2] for i in range(JEV_MICRO_BS)]
opt = torch.optim.AdamW([{"params": lora_params, "lr": 2e-4}, {"params": head_params, "lr": 1e-3}])
opt.zero_grad(set_to_none=True)

t0 = time.perf_counter()
outs = jev_v2_forward(probe_prompts, probe_states)
ins_l, act_l, risk_l, ins_p, act_p, risk_p, pred_p99 = outs
for t in outs:
    assert t.shape == (JEV_MICRO_BS, 6), f"Expected ({JEV_MICRO_BS}, 6), got {t.shape}"
    assert torch.isfinite(t).all(), "Non-finite output in V2 probe!"

y_ins = torch.tensor([1 if i % 2 == 0 else 0 for i in range(JEV_MICRO_BS)], device="cuda:0", dtype=torch.long)
y_act = torch.tensor([1 if i % 2 == 0 else 0 for i in range(JEV_MICRO_BS)], device="cuda:0", dtype=torch.long)
y_risk = torch.tensor([0.0 if i % 2 == 0 else 1.0 for i in range(JEV_MICRO_BS)], device="cuda:0", dtype=torch.float32)
y_p99 = torch.tensor([9.5 if i % 2 == 0 else 18.0 for i in range(JEV_MICRO_BS)], device="cuda:0", dtype=torch.float32)
r_idx = torch.arange(JEV_MICRO_BS, device="cuda:0")

loss_probe = (
    F.cross_entropy(act_l, y_act)
    + 0.6 * F.cross_entropy(ins_l, y_ins)
    + 0.5 * ((risk_p[r_idx, y_act] - y_risk) ** 2).mean()
    + 0.5 * F.smooth_l1_loss(pred_p99[r_idx, y_act] / 20.0, y_p99 / 20.0, beta=0.25)
)
loss_probe.backward()

lora_grads = [p.grad.norm().item() for p in lora_params if p.grad is not None]
head_grads = [p.grad.norm().item() for p in head_params if p.grad is not None]
attn_q_grad = float(jev_head.attn_query.weight.grad.norm().item()) if jev_head.attn_query.weight.grad is not None else 0.0
assert len(lora_grads) == len(lora_params), f"Expected {len(lora_params)} LoRA grads, got {len(lora_grads)}"
assert len(head_grads) == len(head_params), f"Expected {len(head_params)} head grads, got {len(head_grads)}"
assert all(torch.isfinite(p.grad).all() for p in lora_params + head_params), "Non-finite probe grads!"
assert attn_q_grad > 0.0, "Expected non-zero gradient on attn_query!"

opt.step()
opt.zero_grad(set_to_none=True)
torch.cuda.synchronize()
step_sec = time.perf_counter() - t0
peak_gb = torch.cuda.max_memory_allocated() / 1024**3
print(
    f"Probe complete -> step_time={step_sec:.2f}s | peak_VRAM={peak_gb:.2f} GB "
    f"| LoRA grads={len(lora_grads)}/{len(lora_params)} | Head grads={len(head_grads)}/{len(head_params)} "
    f"| attn_query grad norm={attn_q_grad:.4f}"
)

if peak_gb > 20.0 and total_vram_gb < 35.0:
    JEV_MICRO_BS = 2
    JEV_EVAL_BS = 4
    print(f"Peak VRAM > 20.0 GB on L4 -> lowered to JEV_MICRO_BS={JEV_MICRO_BS}, JEV_EVAL_BS={JEV_EVAL_BS}")

with torch.no_grad():
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.zero_()
jev_head.reset_head_weights()

del opt, outs, ins_l, act_l, risk_l, ins_p, act_p, risk_p, pred_p99, loss_probe
gc.collect()
torch.cuda.empty_cache()
print("JEV_V2_STAGE1_OK")
