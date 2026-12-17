import copy
import ctypes
import gc
import json
import math
import os
import re
import sys
import tarfile
import time

os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from transformers import AutoModelForMultimodalLM, AutoTokenizer
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopExperts

MODEL_ID = "thinkingmachines/Inkling-2-Mini-Base"
DATASET_PATH = os.environ.get("RCAEVAL_DATA", "/content/rcaeval_dataset.json")
RESULTS_PATH = os.environ.get("RCAEVAL_V2_RESULTS", "/content/rcaeval_v2_results.json")
TIER2_CKPT_PATH = "/content/rcaeval_v2_tier2_head.pt"
SAVED_LORA_DIR = "/content/saved_rcaeval_v2_lora"
SEED = 42

# Scale-invariant & cluster-size-invariant indices (excludes p90_z & frac_spike)
INV_IDX = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 33, 34, 35, 36, 37]
MAX_Z_IDX = [0, 4, 8, 12, 16, 20, 24, 28]
MAX_LR_IDX = [2, 6, 10, 14, 18, 22, 26, 30]


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_inv38(samples: list[dict]) -> np.ndarray:
    """38 scale- & cluster-size-invariant features: 16 [max_z,max_lr] + 6 log + 16 relative shares."""
    X = np.asarray([s["x_num"] for s in samples], dtype=np.float32)
    base = X[:, INV_IDX]
    mz = np.maximum(X[:, MAX_Z_IDX], 0.0)
    shares_z = mz / (mz.sum(axis=1, keepdims=True) + 1.0)
    ml = np.maximum(X[:, MAX_LR_IDX], 0.0)
    shares_lr = ml / (ml.sum(axis=1, keepdims=True) + 0.5)
    return np.concatenate([base, shares_z, shares_lr], axis=1).astype(np.float32)


def build_compact_prompt(s: dict) -> str:
    """Compact ~35-60 word (~110-165 token) alert triage prompt with zero truncation and minimal padding."""
    lines = s["prompt"].splitlines()
    peaks = ""
    anoms = []
    log_sig = ""
    logs = []
    mode = None
    for ln in lines:
        if ln.startswith("Metric Peaks"):
            peaks = ln.replace("Metric Peaks (max_z): ", "Peaks:")
        elif ln == "Top Metric Anomalies:":
            mode = "anom"
        elif ln.startswith("Log Signals:"):
            mode = None
            log_sig = ln.replace("Log Signals: ", "Logs:")
        elif ln == "Top Error/Warning Logs:":
            mode = "logs"
        elif ln.startswith("Diagnose "):
            mode = None
        elif mode == "anom" and ln.startswith("- ") and len(anoms) < 4:
            anoms.append(ln[2:].replace(": z=", "=").replace(" (", "(").replace(" -> ", "->"))
        elif mode == "logs" and ln.startswith("- ") and ln != "- None" and len(logs) < 2:
            txt = re.sub(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\s*", "", ln[2:])
            txt = re.sub(r"INFO\s+\d+\s+---\s+\[[^\]]+\]\s+\S+\s*:\s*", "", txt)
            logs.append(txt[:72])
    anom_str = "; ".join(anoms) if anoms else "none"
    log_str = " | ".join(logs) if logs else "none"
    return (
        f"Alert Triage\n{peaks}\nAnom: {anom_str}\n{log_sig}\nErr: {log_str}\n"
        "A=normal B=cpu C=mem D=disk E=delay F=loss G=socket\nAnswer:"
    )


def l1_scale_free_probe(x_num: list[float] | np.ndarray) -> np.ndarray:
    """Label-free Read-Only L1 Diagnostic Probe: subsystem-relative evidence vector over 7 classes."""
    cpu_z, cpu_lr = max(0.0, float(x_num[0])), float(x_num[2])
    mem_z, mem_lr = max(0.0, float(x_num[4])), float(x_num[6])
    dsk_z, dsk_lr = max(0.0, float(x_num[8])), float(x_num[10])
    sck_z, sck_lr = max(0.0, float(x_num[12])), float(x_num[14])
    l50_z, l50_lr = max(0.0, float(x_num[16])), float(x_num[18])
    l90_z, l90_lr = max(0.0, float(x_num[20])), float(x_num[22])
    err_z = max(0.0, float(x_num[24]))
    wrk_z = float(x_num[28])
    err_r, new_e, dsk_kw, net_kw = float(x_num[33]), float(x_num[35]), float(x_num[36]), float(x_num[37])

    lat_z = max(l50_z, l90_z)
    lat_lr = max(l50_lr, l90_lr)
    svc_load = max(cpu_z, mem_z, err_z)

    # 0. Normal: quiet or isolated background burst with no cascade
    e_norm = float(np.clip((18.0 - max(cpu_z, mem_z, lat_z, err_z)) / 18.0, 0.01, 1.0) * np.clip((1.2 - lat_lr) / 1.2, 0.1, 1.0))
    if max(cpu_z, mem_z, err_z) < 8.0 and lat_z < 12.0 and dsk_z >= 25.0 and lat_lr < 0.5:
        e_norm = max(e_norm, 0.7)

    # 3. Disk: iostat / diskio surge coupled with cascade
    dsk_dom = float(np.clip((dsk_lr - 1.2) / 4.0, 0.0, 1.0) * np.clip(dsk_z / 18.0, 0.0, 1.0))
    cascade = float(np.clip((svc_load / 15.0 + lat_z / 20.0 + max(0.0, dsk_kw)) / 1.5, 0.15, 1.0))
    e_disk = dsk_dom * cascade

    # 2. Mem: strong mem_z (robust against JVM pre-allocated low mem_lr), penalized if disk dominates
    mem_sig = float(np.clip(mem_z / 22.0, 0.0, 1.0) * (0.5 + 0.5 * np.clip(mem_lr / 0.2, 0.0, 1.0)))
    e_mem = mem_sig * (1.0 - 0.70 * e_disk) * float(np.clip((mem_z - 5.0) / 15.0, 0.0, 1.0))

    # 6. Socket: elevated socket z & ratio
    e_sock = float(np.clip((sck_z - 4.0) / 22.0, 0.0, 1.0) * np.clip((sck_lr - 0.10) / 0.35, 0.1, 1.0)) * (1.0 - 0.5 * e_disk)

    # 1. CPU: CPU saturation without disk/mem/socket dominating
    e_cpu = (
        float(np.clip((cpu_z - 12.0) / 28.0, 0.0, 1.0) * np.clip((cpu_lr - 0.6) / 1.5, 0.1, 1.0))
        * (1.0 - 0.65 * max(e_disk, e_mem))
        * (1.0 - 0.45 * e_sock)
    )

    # 4. Delay vs 5. Loss: high latency with low CPU
    net_dom = float(np.clip((lat_z - 15.0) / 30.0, 0.0, 1.0) * np.clip(lat_lr / 0.8, 0.0, 1.0) * np.clip(1.15 - cpu_z / 25.0, 0.08, 1.0))
    loss_ev = float(
        np.clip(
            0.35 * np.clip(sck_z / 12.0, 0.0, 1.0)
            + 0.30 * np.clip(err_z / 10.0, 0.0, 1.0)
            + 0.35 * np.clip(new_e / 0.20, 0.0, 1.0)
            + 0.25 * np.clip(net_kw / 0.8, 0.0, 1.0)
            + 0.25 * np.clip(-wrk_z / 2.0, 0.0, 1.0),
            0.0,
            1.0,
        )
    )
    e_loss = net_dom * (0.12 + 0.88 * loss_ev)
    e_delay = net_dom * (1.0 - 0.82 * loss_ev)

    arr = np.array([e_norm, e_cpu, e_mem, e_disk, e_delay, e_loss, e_sock], dtype=np.float64)
    return arr / (arr.sum() + 1e-8)


# ---------------------------------------------------------------------------
# Group-128 Packed INT4 MoE Replacement
# ---------------------------------------------------------------------------

def quantize_3d_group_int4(w_tensor: torch.Tensor, group_size: int = 128, chunk_size: int = 8):
    n_exp, rows, cols = w_tensor.shape
    assert cols % 2 == 0
    g_size = group_size if cols % group_size == 0 else math.gcd(cols, group_size)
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


def find_lm_backbone(model_or_peft: nn.Module) -> nn.Module:
    base = model_or_peft.get_base_model() if hasattr(model_or_peft, "get_base_model") else model_or_peft
    for cand in (getattr(getattr(base, "model", None), "language_model", None), getattr(base, "language_model", None)):
        if cand is not None and hasattr(cand, "layers") and hasattr(cand, "embed_tokens"):
            return cand
    for name, mod in model_or_peft.named_modules():
        if name.endswith("language_model") and hasattr(mod, "layers") and hasattr(mod, "embed_tokens"):
            return mod
    raise RuntimeError("Failed to discover inner language_model backbone!")


# ---------------------------------------------------------------------------
# Jev V3 Hybrid Residual Head (AttnPool + 38d Invariant Numeric + Prior Skip)
# ---------------------------------------------------------------------------

class JevV3AlertHead(nn.Module):
    def __init__(self, hidden_dim: int, num_dim: int = 38, n_classes: int = 7):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(1, hidden_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(1, hidden_dim, dtype=torch.float32))
        self.register_buffer("num_mean", torch.zeros(1, num_dim, dtype=torch.float32))
        self.register_buffer("num_std", torch.ones(1, num_dim, dtype=torch.float32))

        # Frozen regularized scale-invariant linear prior from train_ID
        self.register_buffer("prior_W", torch.zeros(n_classes, num_dim, dtype=torch.float32))
        self.register_buffer("prior_b", torch.zeros(n_classes, dtype=torch.float32))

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
        self.rca_delta = nn.Linear(320, n_classes)
        with torch.no_grad():
            self.rca_delta.weight.mul_(0.05)
            self.rca_delta.bias.zero_()

        self.risk_head = nn.Linear(320 + n_classes, 1)
        self.log_prior_scale = nn.Parameter(torch.zeros(()))
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, H: torch.Tensor, attn_mask: torch.Tensor, x_inv: torch.Tensor):
        H_std = ((H.float() - self.feat_mean.unsqueeze(1)) / self.feat_std.unsqueeze(1).clamp(min=1e-2)).clamp(-10.0, 10.0)
        scores = self.attn_query(H_std).squeeze(-1).masked_fill(attn_mask == 0, -1e4)
        attn_w = torch.softmax(scores, dim=-1)
        h_pool = (H_std * attn_w.unsqueeze(-1)).sum(dim=1)

        x_std = ((x_inv.float() - self.num_mean) / self.num_std.clamp(min=1e-2)).clamp(-10.0, 10.0)
        z_fused = torch.cat([self.llm_trunk(h_pool), self.num_enc(x_std)], dim=-1)

        prior_logits = F.linear(x_std, self.prior_W, self.prior_b)
        p_scale = torch.exp(torch.clamp(self.log_prior_scale, -0.5, 1.0))
        delta_logits = self.rca_delta(z_fused)
        temp = torch.exp(torch.clamp(self.log_temp, -0.5, 1.5))

        rca_logits = (p_scale * prior_logits + delta_logits) / temp
        rca_probs = torch.softmax(rca_logits, dim=-1)

        cond = torch.cat([z_fused, rca_probs], dim=-1)
        risk_logits = self.risk_head(cond).squeeze(-1)
        risk_probs = torch.sigmoid(risk_logits)
        return rca_logits, rca_probs, risk_logits, risk_probs, delta_logits


# ---------------------------------------------------------------------------
# Evaluation Metrics & Utilities
# ---------------------------------------------------------------------------

def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (conf >= bins[i]) & (conf <= bins[i + 1]) if i == 0 else (conf > bins[i]) & (conf <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def evaluate_probs(
    probs: np.ndarray,
    y_true: np.ndarray,
    ms_per_alert: float,
    risk_scores: np.ndarray | None = None,
) -> dict:
    probs = np.asarray(probs, dtype=np.float64)
    probs = np.clip(probs, 1e-8, 1.0)
    probs = probs / probs.sum(axis=-1, keepdims=True)
    y_true = np.asarray(y_true, dtype=np.int64)

    pred = probs.argmax(axis=-1)
    acc_7 = float((pred == y_true).mean())
    macro_f1_7 = float(f1_score(y_true, pred, labels=list(range(7)), average="macro", zero_division=0))

    fault_mask = y_true > 0
    fault_acc_6_overall = float((pred[fault_mask] == y_true[fault_mask]).mean())
    fault_pred_cond = probs[fault_mask, 1:].argmax(axis=-1) + 1
    fault_acc_6_cond = float((fault_pred_cond == y_true[fault_mask]).mean())

    disk_mask = y_true == 3
    disk_recall = float((pred[disk_mask] == 3).mean()) if disk_mask.sum() > 0 else 0.0

    onehot = np.eye(7, dtype=np.float64)[y_true]
    brier = float(((probs - onehot) ** 2).sum(axis=-1).mean())
    ece = compute_ece(probs, y_true, n_bins=10)

    p_normal = probs[:, 0]
    p_real_fault = 1.0 - p_normal if risk_scores is None else np.asarray(risk_scores, dtype=np.float64)
    normal_mask = y_true == 0

    real_fault_pnorm_max = float(p_normal[fault_mask].max()) if fault_mask.sum() > 0 else 0.0
    auto_fold_100rec = float((p_normal[normal_mask] > real_fault_pnorm_max).mean()) if normal_mask.sum() > 0 else 0.0
    thresh_95 = float(np.percentile(p_normal[fault_mask], 95)) if fault_mask.sum() > 0 else 1.0
    auto_fold_95rec = float((p_normal[normal_mask] > thresh_95).mean()) if normal_mask.sum() > 0 else 0.0

    folded_80 = p_normal >= 0.80
    fold_80_normal_rate = float(folded_80[normal_mask].mean()) if normal_mask.sum() > 0 else 0.0
    fold_80_fn_faults = int((folded_80 & fault_mask).sum())
    fold_80_fault_fnr = float(fold_80_fn_faults / max(int(fault_mask.sum()), 1))
    real_fault_acc = float(((p_real_fault >= 0.5) == fault_mask).mean())

    gating = {}
    conf = probs.max(axis=-1)
    for tau in (0.60, 0.70, 0.80, 0.90):
        m = conf >= tau
        cov = float(m.mean())
        gacc = float((pred[m] == y_true[m]).mean()) if m.sum() > 0 else None
        gating[f"tau_{tau:.2f}"] = {"coverage": cov, "acc": gacc, "n": int(m.sum())}

    return {
        "n": int(len(y_true)),
        "acc_7": acc_7,
        "macro_f1_7": macro_f1_7,
        "fault_acc_6_overall": fault_acc_6_overall,
        "fault_acc_6_cond": fault_acc_6_cond,
        "disk_recall": disk_recall,
        "real_fault_bin_acc": real_fault_acc,
        "ece": ece,
        "brier": brier,
        "auto_fold_100rec": auto_fold_100rec,
        "auto_fold_95rec": auto_fold_95rec,
        "fold_80_normal_rate": fold_80_normal_rate,
        "fold_80_fault_fn_count": fold_80_fn_faults,
        "fold_80_fault_fnr": fold_80_fault_fnr,
        "gating": gating,
        "ms_per_alert": float(ms_per_alert),
    }


def format_brief(name: str, res_id: dict, res_ood: dict) -> str:
    return (
        f"{name:26s} | ID: acc7={res_id['acc_7']:.3f} f6={res_id['fault_acc_6_cond']:.3f} "
        f"brier={res_id['brier']:.3f} ece={res_id['ece']:.3f} fold100={res_id['auto_fold_100rec']:.2f} "
        f"({res_id['ms_per_alert']:.0f}ms) "
        f"|| OOD: acc7={res_ood['acc_7']:.3f} f6={res_ood['fault_acc_6_cond']:.3f} "
        f"brier={res_ood['brier']:.3f} ece={res_ood['ece']:.3f} fn80={res_ood['fold_80_fault_fn_count']} "
        f"tau0.8={res_ood['gating']['tau_0.80']['acc'] or 0:.3f}@{res_ood['gating']['tau_0.80']['coverage']:.2f}"
    )


def save_results_checkpoint(results: dict):
    tmp = RESULTS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, RESULTS_PATH)


def multiclass_brier_loss(probs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    onehot = F.one_hot(y, num_classes=7).float()
    return ((probs - onehot) ** 2).sum(dim=-1).mean()


@torch.no_grad()
def extract_cached_hidden(
    lm_backbone: nn.Module,
    prompts: list[str],
    x_inv: np.ndarray,
    samples: list[dict],
    tokenizer,
    batch_size: int = 16,
    max_length: int = 224,
):
    lm_backbone.eval()
    N = len(prompts)
    tok_lens = [min(max_length, len(tokenizer.encode(p, add_special_tokens=False)) + 2) for p in prompts]
    global_L = max(tok_lens)
    order = sorted(range(N), key=lambda i: tok_lens[i], reverse=True)

    H_out = None
    mask_out = torch.zeros((N, global_L), dtype=torch.long)
    t0 = time.perf_counter()
    for start in range(0, N, batch_size):
        idxs = order[start : start + batch_size]
        batch = [prompts[i] for i in idxs]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        out = lm_backbone(
            input_ids=enc["input_ids"].to("cuda:0"),
            attention_mask=enc["attention_mask"].to("cuda:0"),
            use_cache=False,
        )
        hs = out.last_hidden_state.to(torch.bfloat16).cpu()
        if H_out is None:
            H_out = torch.zeros((N, global_L, hs.shape[-1]), dtype=torch.bfloat16)
        bL = hs.shape[1]
        idx_t = torch.as_tensor(idxs, dtype=torch.long)
        H_out[idx_t, :bL, :] = hs
        mask_out[idx_t, :bL] = enc["attention_mask"]
    elapsed = time.perf_counter() - t0
    return {
        "H": H_out,
        "mask": mask_out,
        "x_inv": torch.tensor(x_inv, dtype=torch.float32),
        "y": torch.tensor([s["label"] for s in samples], dtype=torch.long),
        "is_real": torch.tensor([s["is_real_fault"] for s in samples], dtype=torch.float32),
        "max_tok": global_L,
        "sec": elapsed,
    }


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    set_seed(SEED)
    print(f"=== Loading Dataset from {DATASET_PATH} ===", flush=True)
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        ds = json.load(f)

    splits = ds["splits"]
    train_id = splits["train_ID"]
    test_id = splits["test_ID"]
    online_ood = splits["online_OOD"]
    test_ood = splits["test_OOD"]

    y_train_id = np.asarray([s["label"] for s in train_id], dtype=np.int64)
    y_test_id = np.asarray([s["label"] for s in test_id], dtype=np.int64)
    y_online_ood = np.asarray([s["label"] for s in online_ood], dtype=np.int64)
    y_test_ood = np.asarray([s["label"] for s in test_ood], dtype=np.int64)

    x_train_inv = build_inv38(train_id)
    x_test_inv = build_inv38(test_id)
    x_on_inv = build_inv38(online_ood)
    x_ood_inv = build_inv38(test_ood)

    tr_prompts = [build_compact_prompt(s) for s in train_id]
    te_id_prompts = [build_compact_prompt(s) for s in test_id]
    on_prompts = [build_compact_prompt(s) for s in online_ood]
    te_ood_prompts = [build_compact_prompt(s) for s in test_ood]

    all_results = {"meta": {"seed": SEED, "version": "V2_Compact_Inv38_VerifierAblation"}, "tiers": {}}

    # -----------------------------------------------------------------------
    # TIER 0 (Scale-Invariant 38d Baselines + Prior Fitting on train_ID)
    # -----------------------------------------------------------------------
    print("\n=== TIER 0: Scale-Invariant 38d Baselines (CPU) ===", flush=True)
    t0_models = {
        "T0_LogReg_Inv38": make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1500, random_state=SEED)),
        "T0_RF_Inv38": RandomForestClassifier(n_estimators=300, max_depth=10, random_state=SEED, n_jobs=-1),
        "T0_HGB_Inv38": HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.08, random_state=SEED),
    }
    for name, clf in t0_models.items():
        t0 = time.perf_counter()
        clf.fit(x_train_inv, y_train_id)
        fit_s = time.perf_counter() - t0
        ti = time.perf_counter()
        p_id = clf.predict_proba(x_test_inv)
        ms_id = (time.perf_counter() - ti) * 1000.0 / len(x_test_inv)
        to = time.perf_counter()
        p_ood = clf.predict_proba(x_ood_inv)
        ms_ood = (time.perf_counter() - to) * 1000.0 / len(x_ood_inv)
        res_id = evaluate_probs(p_id, y_test_id, ms_id)
        res_ood = evaluate_probs(p_ood, y_test_ood, ms_ood)
        all_results["tiers"][name] = {"fit_sec": fit_s, "ID": res_id, "OOD": res_ood}
        print(format_brief(name, res_id, res_ood), flush=True)

    # Pure physics L1 Probe zero-training baseline evaluation
    p_l1_id = np.asarray([l1_scale_free_probe(s["x_num"]) for s in test_id], dtype=np.float64)
    p_l1_ood = np.asarray([l1_scale_free_probe(s["x_num"]) for s in test_ood], dtype=np.float64)
    p_l1_on = np.asarray([l1_scale_free_probe(s["x_num"]) for s in online_ood], dtype=np.float64)
    res_l1_id = evaluate_probs(p_l1_id, y_test_id, 0.05)
    res_l1_ood = evaluate_probs(p_l1_ood, y_test_ood, 0.05)
    all_results["tiers"]["L1_PhysicsProbe_ZeroShot"] = {"fit_sec": 0.0, "ID": res_l1_id, "OOD": res_l1_ood}
    print(format_brief("L1_PhysicsProbe_ZeroShot", res_l1_id, res_l1_ood), flush=True)
    save_results_checkpoint(all_results)

    # Extract fitted linear prior weights from T0_LogReg_Inv38
    lr_pipe = t0_models["T0_LogReg_Inv38"]
    scaler: StandardScaler = lr_pipe.named_steps["standardscaler"]
    logreg: LogisticRegression = lr_pipe.named_steps["logisticregression"]
    prior_mean_t = torch.tensor(scaler.mean_, dtype=torch.float32).unsqueeze(0)
    prior_std_t = torch.tensor(scaler.scale_, dtype=torch.float32).clamp(min=1e-2).unsqueeze(0)
    prior_W_t = torch.tensor(logreg.coef_, dtype=torch.float32)
    prior_b_t = torch.tensor(logreg.intercept_, dtype=torch.float32)

    # -----------------------------------------------------------------------
    # Load Inkling-2-Mini-Base onto GPU
    # -----------------------------------------------------------------------
    total_vram_gb = torch.cuda.mem_get_info(0)[1] / 1024**3
    print(f"\n=== Loading {MODEL_ID} ({total_vram_gb:.2f} GB VRAM) ===", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tok_check = max(
        len(tokenizer.encode(p, add_special_tokens=False))
        for p in (tr_prompts + te_id_prompts + on_prompts + te_ood_prompts)
    )
    max_seq_len = tok_check + 16
    print(f"Compact prompt max tokens across all 360 samples = {tok_check} -> max_seq_len={max_seq_len}", flush=True)
    all_results["meta"]["compact_max_tokens"] = tok_check
    assert tok_check <= 350, f"Compact prompt longer than expected: {tok_check}"

    t0 = time.perf_counter()
    if total_vram_gb >= 75.0:
        quant_mode = "BF16"
        base_model = AutoModelForMultimodalLM.from_pretrained(MODEL_ID, dtype=torch.bfloat16, device_map="cuda:0", token=False)
        base_model.lm_head = nn.Identity()
        for attr in ("vision_tower", "multi_modal_projector", "vision_model", "visual"):
            if hasattr(base_model, attr):
                setattr(base_model, attr, nn.Identity())
            if hasattr(getattr(base_model, "model", None), attr):
                setattr(base_model.model, attr, nn.Identity())
    else:
        quant_mode = "INT4_G128"
        base_model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID, dtype=torch.bfloat16, device_map="cpu", low_cpu_mem_usage=True, token=False
        )
        base_model.lm_head = nn.Identity()
        for attr in ("vision_tower", "multi_modal_projector", "vision_model", "visual"):
            if hasattr(base_model, attr):
                setattr(base_model, attr, nn.Identity())
            if hasattr(getattr(base_model, "model", None), attr):
                setattr(base_model.model, attr, nn.Identity())
        gc.collect()
        expert_names = [name for name, mod in base_model.named_modules() if isinstance(mod, Inkling2LoopExperts)]
        for name in expert_names:
            parent_name, _, attr = name.rpartition(".")
            parent = base_model.get_submodule(parent_name)
            orig_mod = getattr(parent, attr)
            setattr(parent, attr, Int4Inkling2LoopExperts(orig_mod, group_size=128, chunk_size=8).to("cuda:0"))
            del orig_mod
            gc.collect()
        try:
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        base_model = base_model.to("cuda:0")
    torch.cuda.empty_cache()
    alloc_gb = torch.cuda.memory_allocated() / 1024**3
    print(f"Loaded {quant_mode} in {time.perf_counter() - t0:.1f}s | VRAM={alloc_gb:.2f}/{total_vram_gb:.2f} GB", flush=True)
    all_results["meta"]["quant_mode"] = quant_mode
    all_results["meta"]["gpu_name"] = torch.cuda.get_device_name(0)

    lm_backbone = find_lm_backbone(base_model)
    lm_backbone.config.use_cache = False
    base_model.eval()

    # -----------------------------------------------------------------------
    # TIER 2 V3: Cache Compact Hidden States & Train Prior-Residual Head
    # -----------------------------------------------------------------------
    print("\n=== TIER 2 V3: Extracting Compact Frozen Hidden States ===", flush=True)
    cache_tr = extract_cached_hidden(lm_backbone, tr_prompts, x_train_inv, train_id, tokenizer, batch_size=16, max_length=max_seq_len)
    cache_id = extract_cached_hidden(lm_backbone, te_id_prompts, x_test_inv, test_id, tokenizer, batch_size=16, max_length=max_seq_len)
    cache_on = extract_cached_hidden(lm_backbone, on_prompts, x_on_inv, online_ood, tokenizer, batch_size=16, max_length=max_seq_len)
    cache_ood = extract_cached_hidden(lm_backbone, te_ood_prompts, x_ood_inv, test_ood, tokenizer, batch_size=16, max_length=max_seq_len)
    cache_sec = cache_tr["sec"] + cache_id["sec"] + cache_on["sec"] + cache_ood["sec"]
    per_alert_bb_ms = cache_sec * 1000.0 / 360.0
    print(f"Cached all 360 compact prompts in {cache_sec:.1f}s ({per_alert_bb_ms:.0f} ms/alert)", flush=True)

    hidden_dim = int(cache_tr["H"].shape[-1])
    num_dim = int(cache_tr["x_inv"].shape[-1])
    with torch.no_grad():
        H_tr_f = cache_tr["H"].float()
        M_tr_f = cache_tr["mask"].float().unsqueeze(-1)
        tok_cnt = M_tr_f.sum(dim=(0, 1)).clamp(min=1.0)
        feat_mean = (H_tr_f * M_tr_f).sum(dim=(0, 1)) / tok_cnt
        feat_std = ((((H_tr_f - feat_mean) ** 2) * M_tr_f).sum(dim=(0, 1)) / tok_cnt).sqrt().clamp(min=1e-2)
    del H_tr_f, M_tr_f

    head_v3 = JevV3AlertHead(hidden_dim=hidden_dim, num_dim=num_dim, n_classes=7).to("cuda:0")
    with torch.no_grad():
        head_v3.feat_mean.copy_(feat_mean.unsqueeze(0).to("cuda:0"))
        head_v3.feat_std.copy_(feat_std.unsqueeze(0).to("cuda:0"))
        head_v3.num_mean.copy_(prior_mean_t.to("cuda:0"))
        head_v3.num_std.copy_(prior_std_t.to("cuda:0"))
        head_v3.prior_W.copy_(prior_W_t.to("cuda:0"))
        head_v3.prior_b.copy_(prior_b_t.to("cuda:0"))

    H_tr_g, m_tr_g, x_tr_g = cache_tr["H"].to("cuda:0"), cache_tr["mask"].to("cuda:0"), cache_tr["x_inv"].to("cuda:0")
    y_tr_g, r_tr_g = cache_tr["y"].to("cuda:0"), cache_tr["is_real"].to("cuda:0")
    H_id_g, m_id_g, x_id_g = cache_id["H"].to("cuda:0"), cache_id["mask"].to("cuda:0"), cache_id["x_inv"].to("cuda:0")
    H_ood_g, m_ood_g, x_ood_g = cache_ood["H"].to("cuda:0"), cache_ood["mask"].to("cuda:0"), cache_ood["x_inv"].to("cuda:0")

    opt_2 = torch.optim.AdamW(head_v3.parameters(), lr=2.5e-3, weight_decay=2e-2)
    sched_2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2, T_max=250)
    t0 = time.perf_counter()
    head_v3.train()
    for _ in range(250):
        opt_2.zero_grad(set_to_none=True)
        logits, probs, risk_l, _, delta_l = head_v3(H_tr_g, m_tr_g, x_tr_g)
        loss = (
            multiclass_brier_loss(probs, y_tr_g)
            + 0.4 * F.cross_entropy(logits, y_tr_g)
            + 0.6 * F.binary_cross_entropy_with_logits(risk_l, r_tr_g)
            + 0.02 * (delta_l ** 2).mean()
        )
        loss.backward()
        opt_2.step()
        sched_2.step()
    fit_2_s = time.perf_counter() - t0

    head_v3.eval()
    with torch.no_grad():
        _, p_2_id, _, r_2_id, _ = head_v3(H_id_g, m_id_g, x_id_g)
        _, p_2_ood, _, r_2_ood, _ = head_v3(H_ood_g, m_ood_g, x_ood_g)
        _, p_2_tr, _, _, _ = head_v3(H_tr_g, m_tr_g, x_tr_g)
        p_anchor_tr_cpu = p_2_tr.detach().cpu()

    res_2_id = evaluate_probs(p_2_id.cpu().numpy(), y_test_id, per_alert_bb_ms, risk_scores=r_2_id.cpu().numpy())
    res_2_ood = evaluate_probs(p_2_ood.cpu().numpy(), y_test_ood, per_alert_bb_ms, risk_scores=r_2_ood.cpu().numpy())
    all_results["tiers"]["T2_V3_FrozenHybrid"] = {"fit_sec": fit_2_s, "ID": res_2_id, "OOD": res_2_ood}
    print(format_brief("T2_V3_FrozenHybrid", res_2_id, res_2_ood), flush=True)
    save_results_checkpoint(all_results)

    torch.save(
        {"head_state": head_v3.state_dict(), "hidden_dim": hidden_dim, "num_dim": num_dim, "n_classes": 7},
        TIER2_CKPT_PATH,
    )

    del H_tr_g, m_tr_g, x_tr_g, y_tr_g, r_tr_g, H_id_g, m_id_g, x_id_g, H_ood_g, m_ood_g, x_ood_g
    del cache_tr, cache_id, cache_on, cache_ood, opt_2, sched_2
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Attach Light LoRA (r=16) for Tier 3a & 3-Arm Verifier RLCD+
    # -----------------------------------------------------------------------
    print("\n=== TIER 3: Attaching Light LoRA (r=16) on Compact Prompts ===", flush=True)
    attn_target_full_names = [
        name
        for name, mod in base_model.named_modules()
        if isinstance(mod, nn.Linear)
        and "language_model." in name
        and ".self_attn." in name
        and mod.weight.dtype == torch.bfloat16
        and name.endswith(("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj"))
    ]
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
    except Exception:
        model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    lm_backbone_lora = find_lm_backbone(model)
    lm_backbone_lora.config.use_cache = False

    tr_x = torch.tensor(x_train_inv, dtype=torch.float32)
    tr_y = torch.tensor([s["label"] for s in train_id], dtype=torch.long)
    tr_r = torch.tensor([s["is_real_fault"] for s in train_id], dtype=torch.float32)

    te_id_x = torch.tensor(x_test_inv, dtype=torch.float32)
    on_x = torch.tensor(x_on_inv, dtype=torch.float32)
    on_r = torch.tensor([s["is_real_fault"] for s in online_ood], dtype=torch.float32)
    te_ood_x = torch.tensor(x_ood_inv, dtype=torch.float32)

    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = [p for p in head_v3.parameters() if p.requires_grad]
    head_init_state = copy.deepcopy(head_v3.state_dict())

    # Adaptive worst-case VRAM probe on compact longest sequences (4, 2, 1)
    MICRO_BS = None
    GRAD_ACCUM = None
    EVAL_BS = 16
    for cand_bs in (4, 2, 1):
        longest_idx = sorted(range(len(tr_prompts)), key=lambda i: len(tr_prompts[i]), reverse=True)[:cand_bs]
        probe_enc = bb_out = p_prb = rl_prb = loss_prb = delta_prb = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model.train()
            head_v3.train()
            model.zero_grad(set_to_none=True)
            head_v3.zero_grad(set_to_none=True)
            probe_enc = tokenizer(
                [tr_prompts[i] for i in longest_idx], return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len
            ).to("cuda:0")
            idx_t = torch.as_tensor(longest_idx, dtype=torch.long)
            bb_out = lm_backbone_lora(input_ids=probe_enc["input_ids"], attention_mask=probe_enc["attention_mask"], use_cache=False)
            _, p_prb, rl_prb, _, delta_prb = head_v3(
                bb_out.last_hidden_state.float(), probe_enc["attention_mask"], tr_x[idx_t].to("cuda:0")
            )
            loss_prb = (
                multiclass_brier_loss(p_prb, tr_y[idx_t].to("cuda:0"))
                + 0.5 * F.binary_cross_entropy_with_logits(rl_prb, tr_r[idx_t].to("cuda:0"))
                + 0.02 * (delta_prb ** 2).mean()
            )
            loss_prb.backward()
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            print(f"LoRA probe cand_bs={cand_bs} L={probe_enc['input_ids'].shape[1]} | peak_VRAM={peak_gb:.2f} GB", flush=True)
            if peak_gb <= total_vram_gb - 1.2 or cand_bs == 1:
                MICRO_BS = cand_bs
                GRAD_ACCUM = max(1, 16 // cand_bs)
                break
        except torch.cuda.OutOfMemoryError as e:
            print(f"LoRA probe cand_bs={cand_bs} OOM -> shrinking ({e})", flush=True)
        finally:
            model.zero_grad(set_to_none=True)
            head_v3.zero_grad(set_to_none=True)
            del probe_enc, bb_out, p_prb, rl_prb, loss_prb, delta_prb
            gc.collect()
            torch.cuda.empty_cache()

    assert MICRO_BS is not None
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.zero_()
    head_v3.load_state_dict(head_init_state)
    print(f"Selected LoRA training config: MICRO_BS={MICRO_BS}, GRAD_ACCUM={GRAD_ACCUM}, EVAL_BS={EVAL_BS}", flush=True)

    @torch.no_grad()
    def eval_lora_split(prompts_list, x_ten, bs=EVAL_BS):
        model.eval()
        head_v3.eval()
        N = len(prompts_list)
        order = sorted(range(N), key=lambda i: len(prompts_list[i]), reverse=True)
        out_p = np.zeros((N, 7), dtype=np.float64)
        out_r = np.zeros((N,), dtype=np.float64)
        t0 = time.perf_counter()
        for s in range(0, N, bs):
            idxs = order[s : s + bs]
            enc = tokenizer(
                [prompts_list[i] for i in idxs], return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len
            ).to("cuda:0")
            b_x = x_ten[torch.as_tensor(idxs, dtype=torch.long)].to("cuda:0")
            out = lm_backbone_lora(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            _, p, _, rp, _ = head_v3(out.last_hidden_state.float(), enc["attention_mask"], b_x)
            p_np = p.cpu().numpy()
            r_np = rp.cpu().numpy()
            for bi, orig_i in enumerate(idxs):
                out_p[orig_i] = p_np[bi]
                out_r[orig_i] = r_np[bi]
        ms = (time.perf_counter() - t0) * 1000.0 / N
        return out_p, out_r, ms

    # -----------------------------------------------------------------------
    # TIER 3a V3: Light LoRA Calibration on train_ID (2 epochs)
    # -----------------------------------------------------------------------
    print("\n--- Tier 3a V3: Fine-Tuning Light LoRA on train_ID (2 epochs) ---", flush=True)
    opt_3a = torch.optim.AdamW(
        [{"params": lora_params, "lr": 1.8e-4, "weight_decay": 1e-2}, {"params": head_params, "lr": 6e-4, "weight_decay": 2e-2}]
    )
    n_tr = len(tr_prompts)
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    model.train()
    head_v3.train()
    opt_3a.zero_grad(set_to_none=True)
    step_cnt = 0
    for ep in range(2):
        perm = rng.permutation(n_tr)
        ep_loss = 0.0
        for s in range(0, n_tr, MICRO_BS):
            idx_np = perm[s : s + MICRO_BS]
            idx = torch.as_tensor(idx_np, dtype=torch.long)
            enc = tokenizer(
                [tr_prompts[int(i)] for i in idx_np], return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len
            ).to("cuda:0")
            b_x = tr_x[idx].to("cuda:0")
            b_y = tr_y[idx].to("cuda:0")
            b_r = tr_r[idx].to("cuda:0")
            b_ref = p_anchor_tr_cpu[idx].to("cuda:0").clamp(min=1e-6)

            out = lm_backbone_lora(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            logits, probs, risk_l, _, delta_l = head_v3(out.last_hidden_state.float(), enc["attention_mask"], b_x)

            kl_anc = (b_ref * (b_ref.log() - probs.clamp(min=1e-6).log())).sum(dim=-1).mean()
            loss = (
                multiclass_brier_loss(probs, b_y)
                + 0.4 * F.cross_entropy(logits, b_y)
                + 0.6 * F.binary_cross_entropy_with_logits(risk_l, b_r)
                + 0.02 * (delta_l ** 2).mean()
                + 0.06 * kl_anc
            )
            (loss / GRAD_ACCUM).backward()
            ep_loss += float(loss.item()) * len(idx)
            step_cnt += 1
            if step_cnt % GRAD_ACCUM == 0 or (s + MICRO_BS >= n_tr):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt_3a.step()
                opt_3a.zero_grad(set_to_none=True)
            done = min(s + MICRO_BS, n_tr)
            if done % 80 == 0 or done == n_tr:
                print(f"  T3a Ep {ep+1}/2 | {done}/{n_tr} ({time.perf_counter() - t0:.1f}s)", flush=True)
        print(f"  Epoch {ep+1}/2 | avg_loss={ep_loss/n_tr:.4f}", flush=True)
    fit_3a_s = time.perf_counter() - t0

    p_3a_id, r_3a_id, ms_3a_id = eval_lora_split(te_id_prompts, te_id_x)
    p_3a_ood, r_3a_ood, ms_3a_ood = eval_lora_split(te_ood_prompts, te_ood_x)
    res_3a_id = evaluate_probs(p_3a_id, y_test_id, ms_3a_id, risk_scores=r_3a_id)
    res_3a_ood = evaluate_probs(p_3a_ood, y_test_ood, ms_3a_ood, risk_scores=r_3a_ood)
    all_results["tiers"]["T3a_V3_LoRA_ID"] = {"fit_sec": fit_3a_s, "ID": res_3a_id, "OOD": res_3a_ood}
    print(format_brief("T3a_V3_LoRA_ID", res_3a_id, res_3a_ood), flush=True)
    save_results_checkpoint(all_results)

    # Snapshot clean T3a weights + anchor logits before 3-Arm Verifier Ablation
    t3a_lora_snap = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
    t3a_head_snap = copy.deepcopy(head_v3.state_dict())

    p_3a_on, _, _ = eval_lora_split(on_prompts, on_x)
    p_3a_tr, _, _ = eval_lora_split(tr_prompts, tr_x)
    p_3a_on_cpu = torch.tensor(p_3a_on, dtype=torch.float32)
    p_3a_tr_cpu = torch.tensor(p_3a_tr, dtype=torch.float32)
    p_l1_on_t = torch.tensor(p_l1_on, dtype=torch.float32)

    def restore_t3a_snapshot():
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in t3a_lora_snap:
                    p.copy_(t3a_lora_snap[n].to(p.device, dtype=p.dtype))
        head_v3.load_state_dict(copy.deepcopy(t3a_head_snap))
        model.zero_grad(set_to_none=True)
        head_v3.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Helper to Run 1 Verifier Arm over 4 Rounds of RLCD+ on online_OOD
    # -----------------------------------------------------------------------
    def run_verifier_arm(arm_name: str, arm_mode: str, n_rounds: int = 4):
        print(f"\n=== Running Verifier Ablation Arm: {arm_name} (mode={arm_mode}, {n_rounds} rounds) ===", flush=True)
        restore_t3a_snapshot()
        set_seed(SEED)
        arm_rng = np.random.default_rng(SEED + hash(arm_mode) % 1000)
        opt = torch.optim.AdamW(
            [{"params": lora_params, "lr": 1.2e-4, "weight_decay": 1e-2}, {"params": head_params, "lr": 4e-4, "weight_decay": 2e-2}]
        )
        t_arm0 = time.perf_counter()
        n_on = len(on_prompts)
        rounds_log = []

        for rnd in range(n_rounds):
            p_curr, _, _ = eval_lora_split(on_prompts, on_x)
            top2 = np.argsort(-p_curr, axis=-1)[:, :2]
            top1_acc = float((top2[:, 0] == y_online_ood).mean())
            top2_hit = float(np.mean([(y_online_ood[i] in (top2[i, 0], top2[i, 1])) for i in range(n_on)]))
            rounds_log.append({"round": rnd + 1, "pre_top1": top1_acc, "pre_top2_hit": top2_hit})
            print(f"  [{arm_name}] Rnd {rnd+1}/{n_rounds} pre: top1={top1_acc:.3f}, top2_hit={top2_hit:.3f}", flush=True)

            # Active High-Value Focus after round 1
            if rnd == 0:
                sel_ood = list(range(n_on))
            else:
                conf = p_curr.max(axis=-1)
                if arm_mode == "L1_L2_L3":
                    is_hard = [(conf[i] < 0.88 or top2[i, 0] != y_online_ood[i]) for i in range(n_on)]
                else:
                    l1_p1 = p_l1_on.argmax(axis=-1)
                    is_hard = [(conf[i] < 0.88 or top2[i, 0] != l1_p1[i]) for i in range(n_on)]
                hard_ids = [i for i in range(n_on) if is_hard[i]]
                if len(hard_ids) < 32:
                    rest = [i for i in range(n_on) if not is_hard[i]]
                    rest.sort(key=lambda i: conf[i])
                    sel_ood = hard_ids + rest[: (32 - len(hard_ids))]
                else:
                    sel_ood = hard_ids

            replay_idx = arm_rng.choice(n_tr, size=16, replace=False)
            items = [("ood", int(i)) for i in sel_ood] + [("id", int(j)) for j in replay_idx]
            perm_items = [items[k] for k in arm_rng.permutation(len(items))]

            model.train()
            head_v3.train()
            opt.zero_grad(set_to_none=True)
            rnd_loss = 0.0
            for b_start in range(0, len(perm_items), MICRO_BS):
                chunk = perm_items[b_start : b_start + MICRO_BS]
                b_prompts = [on_prompts[idx] if kind == "ood" else tr_prompts[idx] for kind, idx in chunk]
                enc = tokenizer(b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len).to("cuda:0")
                b_x = torch.stack([on_x[idx] if kind == "ood" else tr_x[idx] for kind, idx in chunk]).to("cuda:0")

                out = lm_backbone_lora(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
                logits, probs, risk_l, _, delta_l = head_v3(out.last_hidden_state.float(), enc["attention_mask"], b_x)

                losses = []
                for bi, (kind, idx) in enumerate(chunk):
                    p_i = probs[bi].clamp(1e-5, 1.0 - 1e-5)
                    l_i = logits[bi]
                    d_reg = 0.02 * (delta_l[bi] ** 2).mean()

                    if kind == "id":
                        yi = tr_y[idx].to("cuda:0")
                        ri = tr_r[idx].to("cuda:0")
                        ref_i = p_3a_tr_cpu[idx].to("cuda:0").clamp(min=1e-6)
                        kl_i = (ref_i * (ref_i.log() - p_i.log())).sum()
                        li = (
                            ((p_i - F.one_hot(yi, num_classes=7).float()) ** 2).sum()
                            + 0.4 * F.cross_entropy(l_i.unsqueeze(0), yi.unsqueeze(0))
                            + 0.6 * F.binary_cross_entropy_with_logits(risk_l[bi], ri)
                            + 0.08 * kl_i
                            + d_reg
                        )
                        losses.append(li)
                        continue

                    # Online OOD sample: apply strictly Arm-specific Verifier!
                    ref_i = p_3a_on_cpu[idx].to("cuda:0").clamp(min=1e-6)
                    kl_i = (ref_i * (ref_i.log() - p_i.log())).sum()
                    probe_dist = p_l1_on_t[idx].to("cuda:0").clamp(min=1e-5)
                    p_sorted = torch.sort(probe_dist)[0]
                    probe_margin = float((p_sorted[-1] - p_sorted[-2]).item())
                    probe_w = 1.0 if probe_margin >= 0.12 else 0.35

                    if arm_mode == "L1_ONLY":
                        # ZERO labels: soft evidence distillation + KL anchor
                        kl_probe = (probe_dist * (probe_dist.log() - p_i.log())).sum()
                        li = probe_w * kl_probe + 0.08 * kl_i + d_reg
                    elif arm_mode == "L1_L2":
                        # ZERO multi-class fault labels: L1 probe + L2 delayed escalation (3x FN penalty)
                        ri = on_r[idx].to("cuda:0")
                        c1 = int(top2[idx, 0])
                        fn_w = 3.0 if (float(ri.item()) > 0.5 and c1 == 0) else 1.2
                        kl_probe = (probe_dist * (probe_dist.log() - p_i.log())).sum()
                        p_fault = (1.0 - p_i[0]).clamp(min=1e-5)
                        l2_loss = (
                            fn_w * (-torch.log(p_fault) if float(ri.item()) > 0.5 else torch.tensor(0.0, device="cuda:0"))
                            + (1.5 * (-torch.log(p_i[0])) if float(ri.item()) < 0.5 else torch.tensor(0.0, device="cuda:0"))
                            + 1.0 * F.binary_cross_entropy_with_logits(risk_l[bi], ri)
                        )
                        li = probe_w * kl_probe + l2_loss + 0.08 * kl_i + d_reg
                    else:
                        # L1 + L2 + L3 Hybrid Verifiable Feedback
                        c1, c2 = int(top2[idx, 0]), int(top2[idx, 1])
                        yi_true = int(y_online_ood[idx])
                        ri = on_r[idx].to("cuda:0")
                        w_u = 1.8 if (float(p_curr[idx].max()) < 0.80 or c1 != yi_true) else 1.0
                        fn_w = 2.0 if (yi_true > 0 and c1 == 0) else 0.8
                        bce_r = fn_w * F.binary_cross_entropy_with_logits(risk_l[bi], ri)

                        if yi_true in (c1, c2):
                            y_pos = yi_true
                            y_bad = c2 if y_pos == c1 else c1
                            core = (
                                ((p_i - F.one_hot(torch.tensor(y_pos, device="cuda:0"), num_classes=7).float()) ** 2).sum()
                                + 0.5 * F.nll_loss(p_i.log().unsqueeze(0), torch.tensor([y_pos], device="cuda:0"))
                                + 0.35 * F.softplus(l_i[y_bad] - l_i[y_pos] + 0.5)
                            )
                            li = w_u * core + bce_r + 0.08 * kl_i + d_reg
                        else:
                            # Top-2 miss: negative unlikelihood on {c1,c2} + L2 fault check + L1 counterfactual hint
                            unlik = -0.6 * (torch.log1p(-p_i[c1]) + torch.log1p(-p_i[c2]))
                            if yi_true == 0:
                                core = unlik - 1.5 * torch.log(p_i[0])
                            else:
                                unlik = unlik - 1.0 * torch.log1p(-p_i[0])
                                # Pick best alternative class from L1 physical probe excluding {0, c1, c2}
                                cand_e = probe_dist.clone()
                                cand_e[0] = -1.0
                                cand_e[c1] = -1.0
                                cand_e[c2] = -1.0
                                k_hint = int(torch.argmax(cand_e).item())
                                core = (
                                    unlik
                                    + 0.35 * F.nll_loss(p_i.log().unsqueeze(0), torch.tensor([k_hint], device="cuda:0"))
                                    + 0.25 * F.softplus(l_i[c1] - l_i[k_hint] + 0.3)
                                )
                            li = w_u * core + bce_r + 0.08 * kl_i + d_reg
                    losses.append(li)

                step_loss = torch.stack(losses).mean()
                (step_loss / GRAD_ACCUM).backward()
                rnd_loss += float(step_loss.item()) * len(chunk)
                if ((b_start // MICRO_BS) + 1) % GRAD_ACCUM == 0 or (b_start + MICRO_BS >= len(perm_items)):
                    torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
            print(f"  [{arm_name}] Rnd {rnd+1} done (n={len(perm_items)}, loss={rnd_loss/len(perm_items):.4f}, {time.perf_counter()-t_arm0:.1f}s)", flush=True)

        p_end_on, _, _ = eval_lora_split(on_prompts, on_x)
        top2_end = np.argsort(-p_end_on, axis=-1)[:, :2]
        rounds_log.append({
            "round": n_rounds + 1,
            "post_top1": float((top2_end[:, 0] == y_online_ood).mean()),
            "post_top2_hit": float(np.mean([(y_online_ood[i] in (top2_end[i, 0], top2_end[i, 1])) for i in range(n_on)])),
        })

        p_id_f, r_id_f, ms_id_f = eval_lora_split(te_id_prompts, te_id_x)
        p_ood_f, r_ood_f, ms_ood_f = eval_lora_split(te_ood_prompts, te_ood_x)
        res_id_f = evaluate_probs(p_id_f, y_test_id, ms_id_f, risk_scores=r_id_f)
        res_ood_f = evaluate_probs(p_ood_f, y_test_ood, ms_ood_f, risk_scores=r_ood_f)
        all_results["tiers"][arm_name] = {
            "fit_sec": time.perf_counter() - t_arm0,
            "rounds": rounds_log,
            "ID": res_id_f,
            "OOD": res_ood_f,
        }
        print(format_brief(arm_name, res_id_f, res_ood_f), flush=True)
        save_results_checkpoint(all_results)

    run_verifier_arm("T3b_ArmA_L1ProbeOnly", "L1_ONLY", n_rounds=4)
    run_verifier_arm("T3b_ArmB_L1_L2_Esc", "L1_L2", n_rounds=4)
    run_verifier_arm("T3b_ArmC_L1_L2_L3_Hybrid", "L1_L2_L3", n_rounds=4)

    # Save final Arm C LoRA + head checkpoint
    os.makedirs(SAVED_LORA_DIR, exist_ok=True)
    model.save_pretrained(SAVED_LORA_DIR)
    torch.save(
        {"head_state": head_v3.state_dict(), "hidden_dim": hidden_dim, "num_dim": num_dim, "n_classes": 7},
        os.path.join(SAVED_LORA_DIR, "jev_v3_alert_head.pt"),
    )
    tar_path = "/content/saved_rcaeval_v2_lora.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(SAVED_LORA_DIR, arcname=os.path.basename(SAVED_LORA_DIR))

    save_results_checkpoint(all_results)
    print(f"\nSaved V2 benchmark -> {RESULTS_PATH} & {tar_path}", flush=True)
    print("RCAEVAL_V2_OK", flush=True)


if __name__ == "__main__":
    main()
