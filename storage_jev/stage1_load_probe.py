import gc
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


def quantize_3d_per_row_int8(w_tensor: torch.Tensor, chunk_size: int = 64):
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

    def __init__(self, orig: Inkling2LoopExperts):
        super().__init__()
        self.num_experts = orig.num_experts
        self.hidden_dim = orig.hidden_dim
        self.intermediate_dim = orig.intermediate_dim
        self.act_fn = orig.act_fn

        gu_q, gu_s = quantize_3d_per_row_int8(orig.gate_up_proj)
        dn_q, dn_s = quantize_3d_per_row_int8(orig.down_proj)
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


total_vram_gb = torch.cuda.mem_get_info(0)[1] / 1024**3
print(f"Detected GPU VRAM: {total_vram_gb:.2f} GB")

print("=== Step 1: Loading Tokenizer ===")
t0 = time.perf_counter()
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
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
    print(f"Direct GPU load complete in {time.perf_counter() - t0:.1f}s")
else:
    print("\n=== Step 2: Loading Model onto CPU & Compressing Experts to INT8 ===")
    t0 = time.perf_counter()
    base_model = AutoModelForMultimodalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        token=False,
    )
    print(f"CPU load complete in {time.perf_counter() - t0:.1f}s ({type(base_model).__name__})")

    t0 = time.perf_counter()
    expert_targets = [(name, mod) for name, mod in base_model.named_modules() if isinstance(mod, Inkling2LoopExperts)]
    for name, orig_mod in expert_targets:
        parent_name, _, attr = name.rpartition(".")
        parent = base_model.get_submodule(parent_name)
        setattr(parent, attr, Int8Inkling2LoopExperts(orig_mod))
        del orig_mod
    gc.collect()
    print(f"Compressed {len(expert_targets)} MoE expert modules in {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    base_model = base_model.to("cuda:0")
    print(f"Moved to cuda:0 in {time.perf_counter() - t0:.1f}s")

torch.cuda.synchronize()
alloc_gb = torch.cuda.memory_allocated() / 1024**3
resv_gb = torch.cuda.memory_reserved() / 1024**3
free_b, total_b = torch.cuda.mem_get_info(0)
print(f"VRAM -> allocated: {alloc_gb:.2f} GB | reserved: {resv_gb:.2f} GB | free: {free_b/1024**3:.2f}/{total_b/1024**3:.2f} GB")

print("\n=== Step 3: Discovering Language Model BF16 Attention Leaf Linear Modules ===")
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

print("\n=== Step 4: Base Model 24-Token Completion Sanity Check ===")
base_model.eval()
prompt = "Storage NVMe utilization is 92% with low cache hit rate 0.38. Recommended storage action:"
inputs = tokenizer(prompt, return_tensors="pt").to("cuda:0")
with torch.no_grad():
    out = base_model.generate(
        **inputs,
        max_new_tokens=24,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
gen_text = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print("Completion output:", repr(gen_text))

print("\n=== Step 5: Attaching Light LoRA & 1-Step Backward Probe ===")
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

torch.cuda.reset_peak_memory_stats()
model.train()
dummy_ids = torch.randint(10, 1000, (1, 256), device="cuda:0")
dummy_labels = dummy_ids.clone()
dummy_labels[:, :200] = -100
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-4)

t0 = time.perf_counter()
opt.zero_grad(set_to_none=True)
outputs = model(input_ids=dummy_ids, labels=dummy_labels)
loss = outputs.loss
print("Dummy loss:", float(loss.detach()))
loss.backward()
grad_norms = [p.grad.norm().item() for p in model.parameters() if p.requires_grad and p.grad is not None]
print(f"Non-None grads: {len(grad_norms)} | mean grad norm: {sum(grad_norms)/max(len(grad_norms), 1):.4f}")
assert len(grad_norms) > 0, "Expected gradients on LoRA weights!"
opt.step()
opt.zero_grad(set_to_none=True)
torch.cuda.synchronize()
step_sec = time.perf_counter() - t0
peak_gb = torch.cuda.max_memory_allocated() / 1024**3
print(f"1-step forward+backward+step succeeded in {step_sec:.2f}s | peak VRAM: {peak_gb:.2f} GB")

with torch.no_grad():
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.zero_()
del opt, outputs, loss, dummy_ids, dummy_labels
gc.collect()
torch.cuda.empty_cache()
print("LoRA probe complete and weights reset cleanly.")
