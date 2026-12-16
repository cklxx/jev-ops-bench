import copy
import ctypes
import gc
import json
import math
import os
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
DATASET_PATH = "/content/rcaeval_dataset.json"
RESULTS_PATH = "/content/rcaeval_results.json"
TIER2_CKPT_PATH = "/content/rcaeval_tier2_head.pt"
SAVED_LORA_DIR = "/content/saved_rcaeval_lora"

SEED = 42


def set_seed(seed: int = SEED):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# Group-128 Packed INT4 MoE Replacement (Proven on Colab L4 22 GB VRAM)
# ---------------------------------------------------------------------------

def quantize_3d_group_int4(w_tensor: torch.Tensor, group_size: int = 128, chunk_size: int = 8):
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
    candidates = []
    if hasattr(base, "model") and hasattr(base.model, "language_model"):
        candidates.append(base.model.language_model)
    if hasattr(base, "language_model"):
        candidates.append(base.language_model)
    for mod in candidates:
        if hasattr(mod, "layers") and hasattr(mod, "embed_tokens"):
            return mod
    for name, mod in model_or_peft.named_modules():
        if name.endswith("language_model") and hasattr(mod, "layers") and hasattr(mod, "embed_tokens"):
            return mod
    raise RuntimeError("Failed to discover inner language_model backbone!")


# ---------------------------------------------------------------------------
# Jev V2 Heads (LLM-Only & Hybrid LLM + 38d Numeric Bypass)
# ---------------------------------------------------------------------------

class LLMOnlyAlertHead(nn.Module):
    def __init__(self, hidden_dim: int, n_classes: int = 7):
        super().__init__()
        self.register_buffer("feat_mean", torch.zeros(1, hidden_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(1, hidden_dim, dtype=torch.float32))
        self.attn_query = nn.Linear(hidden_dim, 1, bias=False)
        nn.init.zeros_(self.attn_query.weight)
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
        )
        self.cls_head = nn.Linear(128, n_classes)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, H: torch.Tensor, attn_mask: torch.Tensor, x_num: torch.Tensor | None = None):
        H_std = ((H.float() - self.feat_mean.unsqueeze(1)) / self.feat_std.unsqueeze(1).clamp(min=1e-2)).clamp(-10.0, 10.0)
        scores = self.attn_query(H_std).squeeze(-1).masked_fill(attn_mask == 0, -1e4)
        attn_w = torch.softmax(scores, dim=-1)
        h_pool = (H_std * attn_w.unsqueeze(-1)).sum(dim=1)
        z = self.trunk(h_pool)
        temp = torch.exp(torch.clamp(self.log_temp, -0.5, 1.5))
        logits = self.cls_head(z) / temp
        probs = torch.softmax(logits, dim=-1)
        risk_prob = 1.0 - probs[:, 0]
        return logits, probs, risk_prob


class JevV2AlertHead(nn.Module):
    def __init__(self, hidden_dim: int, num_dim: int = 38, n_classes: int = 7):
        super().__init__()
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
        self.rca_head = nn.Linear(320, n_classes)
        self.risk_head = nn.Linear(320 + n_classes, 1)
        self.log_temp = nn.Parameter(torch.zeros(()))

    def forward(self, H: torch.Tensor, attn_mask: torch.Tensor, x_num: torch.Tensor):
        H_std = ((H.float() - self.feat_mean.unsqueeze(1)) / self.feat_std.unsqueeze(1).clamp(min=1e-2)).clamp(-10.0, 10.0)
        scores = self.attn_query(H_std).squeeze(-1).masked_fill(attn_mask == 0, -1e4)
        attn_w = torch.softmax(scores, dim=-1)
        h_pool = (H_std * attn_w.unsqueeze(-1)).sum(dim=1)

        x_std = ((x_num.float() - self.num_mean) / self.num_std.clamp(min=1e-2)).clamp(-10.0, 10.0)
        z_fused = torch.cat([self.llm_trunk(h_pool), self.num_enc(x_std)], dim=-1)

        temp = torch.exp(torch.clamp(self.log_temp, -0.5, 1.5))
        rca_logits = self.rca_head(z_fused) / temp
        rca_probs = torch.softmax(rca_logits, dim=-1)

        cond = torch.cat([z_fused, rca_probs], dim=-1)
        risk_logits = self.risk_head(cond).squeeze(-1)
        risk_probs = torch.sigmoid(risk_logits)
        return rca_logits, rca_probs, risk_logits, risk_probs


# ---------------------------------------------------------------------------
# Shared Evaluation Suite
# ---------------------------------------------------------------------------

def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> float:
    conf = probs.max(axis=-1)
    pred = probs.argmax(axis=-1)
    acc = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == 0:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf > lo) & (conf <= hi)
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
    fault_pred_overall = pred[fault_mask]
    fault_acc_6_overall = float((fault_pred_overall == y_true[fault_mask]).mean())
    fault_pred_cond = probs[fault_mask, 1:].argmax(axis=-1) + 1
    fault_acc_6_cond = float((fault_pred_cond == y_true[fault_mask]).mean())

    disk_mask = y_true == 3
    disk_recall = float((pred[disk_mask] == 3).mean()) if disk_mask.sum() > 0 else 0.0

    # Multi-class Brier score
    onehot = np.eye(7, dtype=np.float64)[y_true]
    brier = float(((probs - onehot) ** 2).sum(axis=-1).mean())
    ece = compute_ece(probs, y_true, n_bins=10)

    # Alert noise auto-fold metrics (normal = class 0)
    p_normal = probs[:, 0]
    p_real_fault = 1.0 - p_normal if risk_scores is None else np.asarray(risk_scores, dtype=np.float64)
    normal_mask = y_true == 0

    # Max auto-fold rate of normal alerts without missing ANY real fault (P_normal_like >= thresh -> fold)
    # Using p_normal: higher p_normal means more confident alert is noise
    real_fault_pnorm_max = float(p_normal[fault_mask].max()) if fault_mask.sum() > 0 else 0.0
    # Strict zero-FN threshold requires p_normal > max(p_normal[fault_mask])
    auto_fold_100rec = float((p_normal[normal_mask] > real_fault_pnorm_max).mean()) if normal_mask.sum() > 0 else 0.0

    # Allowing up to 5% missed real alerts (95% real-fault recall):
    thresh_95 = float(np.percentile(p_normal[fault_mask], 95)) if fault_mask.sum() > 0 else 1.0
    auto_fold_95rec = float((p_normal[normal_mask] > thresh_95).mean()) if normal_mask.sum() > 0 else 0.0

    # Fixed threshold P(normal) >= 0.80
    folded_80 = p_normal >= 0.80
    fold_80_normal_rate = float(folded_80[normal_mask].mean()) if normal_mask.sum() > 0 else 0.0
    fold_80_fn_faults = int((folded_80 & fault_mask).sum())
    fold_80_fault_fnr = float(fold_80_fn_faults / max(int(fault_mask.sum()), 1))

    # Binary real-fault AUC-like / threshold check using risk_scores too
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
        f"{name:24s} | ID: acc7={res_id['acc_7']:.3f} f6={res_id['fault_acc_6_cond']:.3f} "
        f"brier={res_id['brier']:.3f} ece={res_id['ece']:.3f} fold100={res_id['auto_fold_100rec']:.2f} "
        f"tau0.8={res_id['gating']['tau_0.80']['acc'] or 0:.3f}@{res_id['gating']['tau_0.80']['coverage']:.2f} "
        f"({res_id['ms_per_alert']:.1f}ms) "
        f"|| OOD: acc7={res_ood['acc_7']:.3f} f6={res_ood['fault_acc_6_cond']:.3f} "
        f"brier={res_ood['brier']:.3f} fold100={res_ood['auto_fold_100rec']:.2f}"
    )


# ---------------------------------------------------------------------------
# Helpers for Tier 1 Native Readout & Hidden Extraction
# ---------------------------------------------------------------------------

def save_results_checkpoint(results: dict):
    tmp = RESULTS_PATH + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, RESULTS_PATH)


def build_few_shot_prefix(train_samples: list[dict], tokenizer) -> str:
    """Select 1 ultra-compact representative example per class A..G (~25 tokens each) so total < 768 tokens."""
    by_lbl = {}
    for s in train_samples:
        lbl = s["label"]
        if lbl not in by_lbl:
            by_lbl[lbl] = s
        elif lbl > 0 and max(s["x_num"][:32]) > max(by_lbl[lbl]["x_num"][:32]):
            by_lbl[lbl] = s

    blocks = ["Classify microservice alert into A=normal, B=cpu, C=mem, D=disk, E=delay, F=loss, G=socket.\n"]
    for lbl in (0, 3, 1, 4, 2, 5, 6):
        s = by_lbl[lbl]
        xn = s["x_num"]
        blocks.append(
            f"Ex: cpu={round(xn[0])} mem={round(xn[4])} disk={round(xn[8])} sock={round(xn[12])} "
            f"lat90={round(xn[20])} err={round(xn[24])} logErr={xn[33]:.1f} -> {s['letter']}\n"
        )
    blocks.append("Now classify:\n")
    return "".join(blocks)


@torch.no_grad()
def project_native_hidden(
    H: torch.Tensor,
    attn_mask: torch.Tensor,
    letter_proj_w: torch.Tensor,
    letter_proj_b: torch.Tensor | None,
    letter_mode: str,
    logit_softcap: float | None = None,
) -> np.ndarray:
    """Project last non-pad hidden states [N, L, D] through cloned lm_head slice + softcap."""
    last_idx = attn_mask.sum(dim=1) - 1
    r_idx = torch.arange(len(H))
    h_last = H[r_idx, last_idx, :].to("cuda:0").float()
    logits_raw = F.linear(h_last, letter_proj_w, letter_proj_b)
    if logit_softcap is not None and logit_softcap > 0.0:
        logits_raw = torch.tanh(logits_raw / logit_softcap) * logit_softcap
    if letter_mode == "pair_logsumexp":
        logits_7 = torch.logsumexp(logits_raw.view(len(H), 7, 2), dim=-1)
    else:
        logits_7 = logits_raw
    return torch.softmax(logits_7, dim=-1).cpu().numpy()


@torch.no_grad()
def run_native_eval(
    lm_backbone: nn.Module,
    letter_proj_w: torch.Tensor,
    letter_proj_b: torch.Tensor | None,
    letter_mode: str,
    prompts: list[str],
    tokenizer,
    batch_size: int = 4,
    max_length: int = 1024,
    logit_softcap: float | None = None,
    label: str = "Native",
) -> tuple[np.ndarray, float]:
    """Length-sorted dynamic-padded single-forward evaluation projecting last non-pad hidden state."""
    lm_backbone.eval()
    N = len(prompts)
    tok_lens = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(N), key=lambda i: tok_lens[i], reverse=True)
    out_probs = np.zeros((N, 7), dtype=np.float64)

    t0 = time.perf_counter()
    for start in range(0, N, batch_size):
        idxs = order[start : start + batch_size]
        batch = [prompts[i] for i in idxs]
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=max_length).to("cuda:0")
        out = lm_backbone(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
        last_idx = enc["attention_mask"].sum(dim=1) - 1
        r_idx = torch.arange(len(batch), device="cuda:0")
        h_last = out.last_hidden_state[r_idx, last_idx, :].float()
        logits_raw = F.linear(h_last, letter_proj_w, letter_proj_b)
        if logit_softcap is not None and logit_softcap > 0.0:
            logits_raw = torch.tanh(logits_raw / logit_softcap) * logit_softcap
        if letter_mode == "pair_logsumexp":
            logits_7 = torch.logsumexp(logits_raw.view(len(batch), 7, 2), dim=-1)
        else:
            logits_7 = logits_raw
        probs = torch.softmax(logits_7, dim=-1).cpu().numpy()
        for bi, orig_i in enumerate(idxs):
            out_probs[orig_i] = probs[bi]
        done = min(start + batch_size, N)
        if done % 20 == 0 or done == N:
            print(f"  [{label}] {done}/{N} ({time.perf_counter() - t0:.1f}s)", flush=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0 / max(N, 1)
    return out_probs, elapsed_ms


@torch.no_grad()
def extract_cached_hidden(
    lm_backbone: nn.Module,
    samples: list[dict],
    tokenizer,
    batch_size: int = 8,
    max_length: int = 640,
):
    """Length-sorted dynamic-padded hidden-state extraction, scattered back into original index order."""
    lm_backbone.eval()
    prompts = [s["prompt"] for s in samples]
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
        ids_b = enc["input_ids"].to("cuda:0")
        msk_b = enc["attention_mask"].to("cuda:0")
        out = lm_backbone(input_ids=ids_b, attention_mask=msk_b, use_cache=False)
        hs = out.last_hidden_state.to(torch.bfloat16).cpu()
        if H_out is None:
            H_out = torch.zeros((N, global_L, hs.shape[-1]), dtype=torch.bfloat16)
        bL = hs.shape[1]
        idx_t = torch.as_tensor(idxs, dtype=torch.long)
        H_out[idx_t, :bL, :] = hs
        mask_out[idx_t, :bL] = enc["attention_mask"]
    elapsed = time.perf_counter() - t0
    x_num = torch.tensor([s["x_num"] for s in samples], dtype=torch.float32)
    y = torch.tensor([s["label"] for s in samples], dtype=torch.long)
    is_real = torch.tensor([s["is_real_fault"] for s in samples], dtype=torch.float32)
    return {"H": H_out, "mask": mask_out, "x_num": x_num, "y": y, "is_real": is_real, "max_tok": global_L, "sec": elapsed}


def multiclass_brier_loss(probs: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    onehot = F.one_hot(y, num_classes=7).float()
    return ((probs - onehot) ** 2).sum(dim=-1).mean()


def main():
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass
    set_seed(SEED)
    print(f"=== Loading Dataset from {DATASET_PATH} ===")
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

    x_train_id = np.asarray([s["x_num"] for s in train_id], dtype=np.float32)
    x_test_id = np.asarray([s["x_num"] for s in test_id], dtype=np.float32)
    x_test_ood = np.asarray([s["x_num"] for s in test_ood], dtype=np.float32)

    DONE_PRE_TIER3 = (
        "T0_LogReg",
        "T0_RF",
        "T0_HGB",
        "T1_Native_0Shot",
        "T2_Frozen_LLMOnly",
        "T2_Frozen_JevV2Hybrid",
        "T1_Native_7Shot",
    )
    resume_from_tier2 = False
    all_results = {"meta": {"seed": SEED, "splits": {k: len(v) for k, v in splits.items()}}, "tiers": {}}
    if os.path.exists(RESULTS_PATH) and os.path.exists(TIER2_CKPT_PATH):
        try:
            with open(RESULTS_PATH, "r", encoding="utf-8") as f:
                prev_res = json.load(f)
            if all(k in prev_res.get("tiers", {}) for k in DONE_PRE_TIER3):
                all_results = prev_res
                resume_from_tier2 = True
                print("Found completed Tier 0-2 results + Tier 2 head checkpoint -> resuming directly into Tier 3!", flush=True)
        except Exception as e:
            print(f"Resume check ignored ({e}); running full benchmark.", flush=True)

    # -----------------------------------------------------------------------
    # TIER 0: Traditional Tabular ML Baselines (CPU, Numeric Only)
    # -----------------------------------------------------------------------
    if not resume_from_tier2:
        print("\n=== TIER 0: Traditional ML Baselines (38-dim Metric+Log Stats Only) ===")
        t0_models = {
            "T0_LogReg": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1500, random_state=SEED)),
            "T0_RF": RandomForestClassifier(n_estimators=300, max_depth=10, random_state=SEED, n_jobs=-1),
            "T0_HGB": HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.08, random_state=SEED),
        }
        for name, clf in t0_models.items():
            t0 = time.perf_counter()
            clf.fit(x_train_id, y_train_id)
            fit_s = time.perf_counter() - t0

            t_inf0 = time.perf_counter()
            p_id = clf.predict_proba(x_test_id)
            ms_id = (time.perf_counter() - t_inf0) * 1000.0 / len(x_test_id)

            t_inf1 = time.perf_counter()
            p_ood = clf.predict_proba(x_test_ood)
            ms_ood = (time.perf_counter() - t_inf1) * 1000.0 / len(x_test_ood)

            res_id = evaluate_probs(p_id, y_test_id, ms_id)
            res_ood = evaluate_probs(p_ood, y_test_ood, ms_ood)
            all_results["tiers"][name] = {"fit_sec": fit_s, "ID": res_id, "OOD": res_ood}
            print(format_brief(name, res_id, res_ood), flush=True)
        save_results_checkpoint(all_results)

    # -----------------------------------------------------------------------
    # Load Inkling-2-Mini-Base -> Verify lm_head slice -> Stream INT4 onto L4
    # -----------------------------------------------------------------------
    total_vram_gb = torch.cuda.mem_get_info(0)[1] / 1024**3
    print(f"\n=== Loading {MODEL_ID} onto L4 ({total_vram_gb:.2f} GB VRAM) ===")
    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, token=False)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    letters = ["A", "B", "C", "D", "E", "F", "G"]
    tok_nospace = [tokenizer.encode(ch, add_special_tokens=False) for ch in letters]
    tok_space = [tokenizer.encode(" " + ch, add_special_tokens=False) for ch in letters]
    print(f"Letter tokens (no space): {tok_nospace} | (space): {tok_space}")
    assert all(len(t) == 1 for t in tok_nospace), f"Unexpected multi-token no-space letter: {tok_nospace}"

    # Check if space-prefixed are all single tokens too; support logsumexp over [nospace, space]
    use_pair = all(len(t) == 1 for t in tok_space) and all(tok_space[i][0] != tok_nospace[i][0] for i in range(7))
    if use_pair:
        extract_ids = [aid for i in range(7) for aid in (tok_nospace[i][0], tok_space[i][0])]
        letter_mode = "pair_logsumexp"
    else:
        extract_ids = [tok_nospace[i][0] for i in range(7)]
        letter_mode = "single"
    print(f"Selected lm_head letter readout mode: {letter_mode} | ids={extract_ids}")

    if total_vram_gb >= 75.0:
        quant_mode = "BF16"
        print(f"\n=== High-VRAM Mode ({total_vram_gb:.2f} GB >= 75 GB): Direct BF16 Load onto cuda:0 ===")
        base_model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            token=False,
        )
        print(f"Direct GPU BF16 load complete in {time.perf_counter() - t0:.1f}s")

        assert hasattr(base_model, "lm_head"), "Expected base_model.lm_head to exist!"
        logit_softcap = float(getattr(getattr(base_model, "logit_softcap", None), "softcap", 0.0) or 0.0)
        print(f"Detected logit_softcap={logit_softcap}")
        lm_head_w_gpu = base_model.lm_head.weight.detach()[extract_ids].float().clone()
        lm_head_b_gpu = (
            base_model.lm_head.bias.detach()[extract_ids].float().clone()
            if getattr(base_model.lm_head, "bias", None) is not None
            else None
        )

        lm_backbone_gpu = find_lm_backbone(base_model)
        test_enc = tokenizer(["Alert peak: disk z=+18.4. Answer:"], return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            full_out = base_model(input_ids=test_enc["input_ids"], attention_mask=test_enc["attention_mask"], use_cache=False)
            full_logits = full_out.logits[0, -1, extract_ids].float()
            bb_out = lm_backbone_gpu(input_ids=test_enc["input_ids"], attention_mask=test_enc["attention_mask"], use_cache=False)
            slice_logits = F.linear(bb_out.last_hidden_state[0, -1, :].float(), lm_head_w_gpu, lm_head_b_gpu)
            if logit_softcap > 0.0:
                slice_logits = torch.tanh(slice_logits / logit_softcap) * logit_softcap
            max_diff = float((full_logits - slice_logits).abs().max().item())
        print(f"lm_head 1-sample GPU equivalence max_abs_diff = {max_diff:.6f}")
        assert max_diff < 5e-2, f"lm_head slice equivalence failed: max_diff={max_diff}"
        del test_enc, full_out, full_logits, bb_out, slice_logits

        base_model.lm_head = nn.Identity()
        for cname, container in [("base_model", base_model), ("base_model.model", getattr(base_model, "model", None))]:
            if container is None:
                continue
            for attr in ("vision_tower", "multi_modal_projector", "vision_model", "visual"):
                if hasattr(container, attr):
                    setattr(container, attr, nn.Identity())
        gc.collect()
        torch.cuda.empty_cache()
    else:
        quant_mode = "INT4_G128"
        print(f"\n=== <75 GB Mode ({total_vram_gb:.2f} GB): CPU Load + Equivalence Check + Streaming INT4 ===")
        base_model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
            device_map="cpu",
            low_cpu_mem_usage=True,
            token=False,
        )
        print(f"CPU load complete in {time.perf_counter() - t0:.1f}s")

        assert hasattr(base_model, "lm_head"), "Expected base_model.lm_head to exist!"
        logit_softcap = float(getattr(getattr(base_model, "logit_softcap", None), "softcap", 0.0) or 0.0)
        print(f"Detected logit_softcap={logit_softcap}")
        lm_head_w = base_model.lm_head.weight.detach()[extract_ids].float().clone()
        lm_head_b = (
            base_model.lm_head.bias.detach()[extract_ids].float().clone()
            if getattr(base_model.lm_head, "bias", None) is not None
            else None
        )

        lm_backbone_cpu = find_lm_backbone(base_model)
        test_enc = tokenizer(["Alert peak: disk z=+18.4. Answer:"], return_tensors="pt")
        with torch.no_grad():
            full_out = base_model(input_ids=test_enc["input_ids"], attention_mask=test_enc["attention_mask"], use_cache=False)
            full_logits = full_out.logits[0, -1, extract_ids].float()
            bb_out = lm_backbone_cpu(input_ids=test_enc["input_ids"], attention_mask=test_enc["attention_mask"], use_cache=False)
            slice_logits = F.linear(bb_out.last_hidden_state[0, -1, :].float(), lm_head_w, lm_head_b)
            if logit_softcap > 0.0:
                slice_logits = torch.tanh(slice_logits / logit_softcap) * logit_softcap
            max_diff = float((full_logits - slice_logits).abs().max().item())
        print(f"lm_head 1-sample CPU equivalence max_abs_diff = {max_diff:.6f}")
        assert max_diff < 5e-2, f"lm_head slice equivalence failed: max_diff={max_diff}"
        del test_enc, full_out, full_logits, bb_out, slice_logits

        base_model.lm_head = nn.Identity()
        for cname, container in [("base_model", base_model), ("base_model.model", getattr(base_model, "model", None))]:
            if container is None:
                continue
            for attr in ("vision_tower", "multi_modal_projector", "vision_model", "visual"):
                if hasattr(container, attr):
                    setattr(container, attr, nn.Identity())
        gc.collect()

        t_q = time.perf_counter()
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
            ctypes.CDLL("libc.so.6").malloc_trim(0)
        except Exception:
            pass
        base_model = base_model.to("cuda:0")
        lm_head_w_gpu = lm_head_w.to("cuda:0")
        lm_head_b_gpu = lm_head_b.to("cuda:0") if lm_head_b is not None else None
        del lm_head_w, lm_head_b
        print(f"INT4 MoE + remaining weights loaded to GPU in {time.perf_counter() - t_q:.1f}s")

    alloc_gb = torch.cuda.memory_allocated() / 1024**3
    free_b, total_b = torch.cuda.mem_get_info(0)
    print(
        f"GPU ready ({quant_mode}) | allocated={alloc_gb:.2f} GB | free={free_b/1024**3:.2f}/{total_b/1024**3:.2f} GB"
    )
    all_results["meta"]["quant_mode"] = quant_mode
    all_results["meta"]["gpu_name"] = torch.cuda.get_device_name(0)
    all_results["meta"]["logit_softcap"] = logit_softcap
    all_results["meta"]["lm_head_equivalence_max_diff"] = max_diff
    all_results["meta"]["vram_after_load_gb"] = alloc_gb

    lm_backbone = find_lm_backbone(base_model)
    lm_backbone.config.use_cache = False
    base_model.eval()

    tok_check = max(len(tokenizer.encode(s["prompt"], add_special_tokens=False)) for arr in splits.values() for s in arr)
    max_seq_len = tok_check + 16
    assert tok_check < max_seq_len
    print(f"Actual max prompt token length across all 360 samples = {tok_check} -> max_seq_len={max_seq_len}", flush=True)

    if resume_from_tier2:
        del lm_head_w_gpu, lm_head_b_gpu
        torch.cuda.empty_cache()
        ckpt = torch.load(TIER2_CKPT_PATH, map_location="cuda:0")
        hidden_dim = int(ckpt["hidden_dim"])
        num_dim = int(ckpt["num_dim"])
        head_v2 = JevV2AlertHead(hidden_dim=hidden_dim, num_dim=num_dim, n_classes=int(ckpt["n_classes"])).to("cuda:0")
        head_v2.load_state_dict(ckpt["head_state"])
        p_anchor_tr_cpu = None
        print(f"Loaded {TIER2_CKPT_PATH} cleanly (hidden_dim={hidden_dim}, num_dim={num_dim})", flush=True)
    else:
        # -------------------------------------------------------------------
        # Shared Frozen-Base Feature Extraction (Powers Tier 1 0-Shot & Tier 2)
        # -------------------------------------------------------------------
        print("\n=== Caching Frozen-Base Hidden States (360 samples, zero truncation) ===")
        cache_tr_id = extract_cached_hidden(lm_backbone, train_id, tokenizer, batch_size=8, max_length=max_seq_len)
        print(f"  Cached train_ID ({len(train_id)}) in {cache_tr_id['sec']:.1f}s | L={cache_tr_id['max_tok']}", flush=True)
        cache_te_id = extract_cached_hidden(lm_backbone, test_id, tokenizer, batch_size=8, max_length=max_seq_len)
        print(f"  Cached test_ID ({len(test_id)}) in {cache_te_id['sec']:.1f}s | L={cache_te_id['max_tok']}", flush=True)
        cache_on_ood = extract_cached_hidden(lm_backbone, online_ood, tokenizer, batch_size=8, max_length=max_seq_len)
        print(f"  Cached online_OOD ({len(online_ood)}) in {cache_on_ood['sec']:.1f}s | L={cache_on_ood['max_tok']}", flush=True)
        cache_te_ood = extract_cached_hidden(lm_backbone, test_ood, tokenizer, batch_size=8, max_length=max_seq_len)
        print(f"  Cached test_OOD ({len(test_ood)}) in {cache_te_ood['sec']:.1f}s | L={cache_te_ood['max_tok']}", flush=True)
        cache_sec = cache_tr_id["sec"] + cache_te_id["sec"] + cache_on_ood["sec"] + cache_te_ood["sec"]
        print(f"Cached all 360 hidden sequences in {cache_sec:.1f}s | train H shape={tuple(cache_tr_id['H'].shape)}", flush=True)

        # -------------------------------------------------------------------
        # TIER 1a: Native Inkling-2-Mini-Base Zero-Shot (Exact Reuse of Cached H)
        # -------------------------------------------------------------------
        print("\n=== TIER 1a: Native Inkling-2-Mini-Base Zero-Shot ===")
        prompts_test_id = [s["prompt"] for s in test_id]
        prompts_test_ood = [s["prompt"] for s in test_ood]

        p_native0_id = project_native_hidden(
            cache_te_id["H"], cache_te_id["mask"], lm_head_w_gpu, lm_head_b_gpu, letter_mode, logit_softcap=logit_softcap
        )
        p_native0_ood = project_native_hidden(
            cache_te_ood["H"], cache_te_ood["mask"], lm_head_w_gpu, lm_head_b_gpu, letter_mode, logit_softcap=logit_softcap
        )
        ms_n0_id = cache_te_id["sec"] * 1000.0 / len(test_id)
        ms_n0_ood = cache_te_ood["sec"] * 1000.0 / len(test_ood)
        res_n0_id = evaluate_probs(p_native0_id, y_test_id, ms_n0_id)
        res_n0_ood = evaluate_probs(p_native0_ood, y_test_ood, ms_n0_ood)
        all_results["tiers"]["T1_Native_0Shot"] = {"fit_sec": 0.0, "ID": res_n0_id, "OOD": res_n0_ood}
        print(format_brief("T1_Native_0Shot", res_n0_id, res_n0_ood), flush=True)
        save_results_checkpoint(all_results)

        # -------------------------------------------------------------------
        # TIER 2: Train Lightweight Heads Immediately (~3s!) on Cached Hidden States
        # -------------------------------------------------------------------
        print("\n=== TIER 2: Training Lightweight Heads on Cached Hidden States (~3s) ===")

        hidden_dim = int(cache_tr_id["H"].shape[-1])
        num_dim = int(cache_tr_id["x_num"].shape[-1])

        with torch.no_grad():
            H_tr = cache_tr_id["H"].float()
            M_tr = cache_tr_id["mask"].float().unsqueeze(-1)
            tok_cnt = M_tr.sum(dim=(0, 1)).clamp(min=1.0)
            feat_mean = (H_tr * M_tr).sum(dim=(0, 1)) / tok_cnt
            feat_var = (((H_tr - feat_mean) ** 2) * M_tr).sum(dim=(0, 1)) / tok_cnt
            feat_std = feat_var.sqrt().clamp(min=1e-2)

            num_mean = cache_tr_id["x_num"].mean(dim=0, keepdim=True)
            num_std = cache_tr_id["x_num"].std(dim=0, keepdim=True).clamp(min=1e-2)
        del H_tr, M_tr

        H_tr_g = cache_tr_id["H"].to("cuda:0")
        m_tr_g = cache_tr_id["mask"].to("cuda:0")
        x_tr_g = cache_tr_id["x_num"].to("cuda:0")
        y_tr_g = cache_tr_id["y"].to("cuda:0")
        r_tr_g = cache_tr_id["is_real"].to("cuda:0")

        H_id_g = cache_te_id["H"].to("cuda:0")
        m_id_g = cache_te_id["mask"].to("cuda:0")
        x_id_g = cache_te_id["x_num"].to("cuda:0")

        H_ood_g = cache_te_ood["H"].to("cuda:0")
        m_ood_g = cache_te_ood["mask"].to("cuda:0")
        x_ood_g = cache_te_ood["x_num"].to("cuda:0")

        # Tier 2a: Frozen Base + LLM-Only Head
        head_llm = LLMOnlyAlertHead(hidden_dim=hidden_dim, n_classes=7).to("cuda:0")
        head_llm.feat_mean.copy_(feat_mean.unsqueeze(0).to("cuda:0"))
        head_llm.feat_std.copy_(feat_std.unsqueeze(0).to("cuda:0"))
        opt_2a = torch.optim.AdamW(head_llm.parameters(), lr=3e-3, weight_decay=1e-2)
        sched_2a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2a, T_max=300)

        t0 = time.perf_counter()
        head_llm.train()
        for step in range(300):
            opt_2a.zero_grad(set_to_none=True)
            logits, probs, _ = head_llm(H_tr_g, m_tr_g)
            loss = multiclass_brier_loss(probs, y_tr_g) + 0.4 * F.cross_entropy(logits, y_tr_g)
            loss.backward()
            opt_2a.step()
            sched_2a.step()
        fit_2a_s = time.perf_counter() - t0

        head_llm.eval()
        with torch.no_grad():
            _, p_2a_id_t, _ = head_llm(H_id_g, m_id_g)
            _, p_2a_ood_t, _ = head_llm(H_ood_g, m_ood_g)
            p_2a_id = p_2a_id_t.cpu().numpy()
            p_2a_ood = p_2a_ood_t.cpu().numpy()
        per_alert_bb_ms = cache_sec * 1000.0 / 360.0
        res_2a_id = evaluate_probs(p_2a_id, y_test_id, per_alert_bb_ms)
        res_2a_ood = evaluate_probs(p_2a_ood, y_test_ood, per_alert_bb_ms)
        all_results["tiers"]["T2_Frozen_LLMOnly"] = {"fit_sec": fit_2a_s, "ID": res_2a_id, "OOD": res_2a_ood}
        print(format_brief("T2_Frozen_LLMOnly", res_2a_id, res_2a_ood), flush=True)
        save_results_checkpoint(all_results)

        # Tier 2b: Frozen Base + JevV2 Hybrid Head
        head_v2 = JevV2AlertHead(hidden_dim=hidden_dim, num_dim=num_dim, n_classes=7).to("cuda:0")
        head_v2.feat_mean.copy_(feat_mean.unsqueeze(0).to("cuda:0"))
        head_v2.feat_std.copy_(feat_std.unsqueeze(0).to("cuda:0"))
        head_v2.num_mean.copy_(num_mean.to("cuda:0"))
        head_v2.num_std.copy_(num_std.to("cuda:0"))
        opt_2b = torch.optim.AdamW(head_v2.parameters(), lr=3e-3, weight_decay=1e-2)
        sched_2b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2b, T_max=300)

        t0 = time.perf_counter()
        head_v2.train()
        for step in range(300):
            opt_2b.zero_grad(set_to_none=True)
            logits, probs, risk_l, risk_p = head_v2(H_tr_g, m_tr_g, x_tr_g)
            loss = (
                multiclass_brier_loss(probs, y_tr_g)
                + 0.4 * F.cross_entropy(logits, y_tr_g)
                + 0.5 * F.binary_cross_entropy_with_logits(risk_l, r_tr_g)
            )
            loss.backward()
            opt_2b.step()
            sched_2b.step()
        fit_2b_s = time.perf_counter() - t0

        head_v2.eval()
        with torch.no_grad():
            _, p_2b_id_t, _, r_2b_id_t = head_v2(H_id_g, m_id_g, x_id_g)
            _, p_2b_ood_t, _, r_2b_ood_t = head_v2(H_ood_g, m_ood_g, x_ood_g)
            _, p_2b_tr_t, _, _ = head_v2(H_tr_g, m_tr_g, x_tr_g)
            p_2b_id = p_2b_id_t.cpu().numpy()
            r_2b_id = r_2b_id_t.cpu().numpy()
            p_2b_ood = p_2b_ood_t.cpu().numpy()
            r_2b_ood = r_2b_ood_t.cpu().numpy()
            p_anchor_tr_cpu = p_2b_tr_t.detach().cpu()

        res_2b_id = evaluate_probs(p_2b_id, y_test_id, per_alert_bb_ms, risk_scores=r_2b_id)
        res_2b_ood = evaluate_probs(p_2b_ood, y_test_ood, per_alert_bb_ms, risk_scores=r_2b_ood)
        all_results["tiers"]["T2_Frozen_JevV2Hybrid"] = {"fit_sec": fit_2b_s, "ID": res_2b_id, "OOD": res_2b_ood}
        print(format_brief("T2_Frozen_JevV2Hybrid", res_2b_id, res_2b_ood), flush=True)
        save_results_checkpoint(all_results)

        torch.save(
            {"head_state": head_v2.state_dict(), "hidden_dim": hidden_dim, "num_dim": num_dim, "n_classes": 7},
            TIER2_CKPT_PATH,
        )

        del H_tr_g, m_tr_g, x_tr_g, y_tr_g, r_tr_g, H_id_g, m_id_g, x_id_g, H_ood_g, m_ood_g, x_ood_g
        del head_llm, opt_2a, sched_2a, opt_2b, sched_2b, cache_tr_id, cache_te_id, cache_on_ood, cache_te_ood
        gc.collect()
        torch.cuda.empty_cache()

        # -------------------------------------------------------------------
        # TIER 1b: Native Inkling-2-Mini-Base 7-Shot (Zero Truncation, Dynamic Pad)
        # -------------------------------------------------------------------
        print("\n=== TIER 1b: Native Inkling-2-Mini-Base 7-Shot (Zero Truncation) ===")
        few_prefix = build_few_shot_prefix(train_id, tokenizer)
        max_few_tok = max(
            len(tokenizer.encode(few_prefix + p, add_special_tokens=False)) for p in (prompts_test_id + prompts_test_ood)
        )
        print(f"Built ultra-compact 7-shot prefix | max total tokens across test sets = {max_few_tok}", flush=True)
        assert max_few_tok < 1024, f"7-shot prompt too long ({max_few_tok} >= 1024)!"
        few_max_len = max_few_tok + 16

        p_native7_id, ms_n7_id = run_native_eval(
            lm_backbone,
            lm_head_w_gpu,
            lm_head_b_gpu,
            letter_mode,
            [few_prefix + p for p in prompts_test_id],
            tokenizer,
            batch_size=4,
            max_length=few_max_len,
            logit_softcap=logit_softcap,
            label="7Shot-ID",
        )
        p_native7_ood, ms_n7_ood = run_native_eval(
            lm_backbone,
            lm_head_w_gpu,
            lm_head_b_gpu,
            letter_mode,
            [few_prefix + p for p in prompts_test_ood],
            tokenizer,
            batch_size=4,
            max_length=few_max_len,
            logit_softcap=logit_softcap,
            label="7Shot-OOD",
        )
        res_n7_id = evaluate_probs(p_native7_id, y_test_id, ms_n7_id)
        res_n7_ood = evaluate_probs(p_native7_ood, y_test_ood, ms_n7_ood)
        all_results["tiers"]["T1_Native_7Shot"] = {
            "fit_sec": 0.0,
            "max_tokens": max_few_tok,
            "ID": res_n7_id,
            "OOD": res_n7_ood,
        }
        print(format_brief("T1_Native_7Shot", res_n7_id, res_n7_ood), flush=True)
        save_results_checkpoint(all_results)

        del lm_head_w_gpu, lm_head_b_gpu
        torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # TIER 3: Light LoRA (r=16) + Cross-System RLCD+ Self-Evolution (Dynamic Padding)
    # -----------------------------------------------------------------------
    print("\n=== TIER 3: Attaching Light LoRA (r=16) + RLCD+ ===", flush=True)
    attn_target_full_names = [
        name
        for name, mod in base_model.named_modules()
        if isinstance(mod, nn.Linear)
        and "language_model." in name
        and ".self_attn." in name
        and mod.weight.dtype == torch.bfloat16
        and name.endswith(("q_proj.linear", "k_proj.linear", "v_proj.linear", "o_proj.linear", "o_proj.gate_proj"))
    ]
    print(f"Found {len(attn_target_full_names)} BF16 attention leaf Linear modules for LoRA.")
    assert len(attn_target_full_names) > 0, "No BF16 attention leaf modules found!"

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

    def prep_split_tensors(samples: list[dict]):
        prompts = [s["prompt"] for s in samples]
        x_num = torch.tensor([s["x_num"] for s in samples], dtype=torch.float32)
        y = torch.tensor([s["label"] for s in samples], dtype=torch.long)
        r = torch.tensor([s["is_real_fault"] for s in samples], dtype=torch.float32)
        return prompts, x_num, y, r

    tr_prompts, tr_x, tr_y, tr_r = prep_split_tensors(train_id)
    te_id_prompts, te_id_x, _, _ = prep_split_tensors(test_id)
    on_prompts, on_x, on_y, on_r = prep_split_tensors(online_ood)
    te_ood_prompts, te_ood_x, _, _ = prep_split_tensors(test_ood)

    # Adaptive worst-case probe across (2, 1) since L=586 at bs=4 exceeds 22 GB L4
    EVAL_BS = 4
    lora_params = [p for p in model.parameters() if p.requires_grad]
    head_params = [p for p in head_v2.parameters() if p.requires_grad]
    head_v2_init_state = copy.deepcopy(head_v2.state_dict())

    MICRO_BS = None
    GRAD_ACCUM = None
    probe_cands = [4, 2, 1] if total_vram_gb >= 75.0 else [2, 1]
    for cand_bs in probe_cands:
        longest_tr_idx = sorted(range(len(tr_prompts)), key=lambda i: len(tr_prompts[i]), reverse=True)[:cand_bs]
        probe_enc = None
        bb_out = p_prb = rl_prb = loss_prb = None
        try:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            model.train()
            head_v2.train()
            model.zero_grad(set_to_none=True)
            head_v2.zero_grad(set_to_none=True)
            probe_enc = tokenizer(
                [tr_prompts[i] for i in longest_tr_idx],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            ).to("cuda:0")
            probe_idx_t = torch.as_tensor(longest_tr_idx, dtype=torch.long)
            bb_out = lm_backbone_lora(
                input_ids=probe_enc["input_ids"],
                attention_mask=probe_enc["attention_mask"],
                use_cache=False,
            )
            _, p_prb, rl_prb, _ = head_v2(
                bb_out.last_hidden_state.float(), probe_enc["attention_mask"], tr_x[probe_idx_t].to("cuda:0")
            )
            loss_prb = multiclass_brier_loss(p_prb, tr_y[probe_idx_t].to("cuda:0")) + 0.5 * F.binary_cross_entropy_with_logits(
                rl_prb, tr_r[probe_idx_t].to("cuda:0")
            )
            loss_prb.backward()
            torch.cuda.synchronize()
            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            print(
                f"LoRA worst-case backward probe | cand_bs={cand_bs} L={probe_enc['input_ids'].shape[1]} | peak_VRAM={peak_gb:.2f} GB",
                flush=True,
            )
            if peak_gb <= total_vram_gb - 1.2 or cand_bs == 1:
                MICRO_BS = cand_bs
                GRAD_ACCUM = max(1, 16 // cand_bs)
                break
        except torch.cuda.OutOfMemoryError as e:
            print(f"LoRA probe cand_bs={cand_bs} hit OOM -> shrinking micro_bs ({e})", flush=True)
        finally:
            model.zero_grad(set_to_none=True)
            head_v2.zero_grad(set_to_none=True)
            del probe_enc, bb_out, p_prb, rl_prb, loss_prb
            gc.collect()
            torch.cuda.empty_cache()

    assert MICRO_BS is not None, "Failed all LoRA probe batch sizes!"
    print(f"Selected LoRA training config: MICRO_BS={MICRO_BS}, GRAD_ACCUM={GRAD_ACCUM}, EVAL_BS={EVAL_BS}", flush=True)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.zero_()
    head_v2.load_state_dict(head_v2_init_state)
    torch.cuda.empty_cache()

    @torch.no_grad()
    def eval_lora_split(prompts_list, x_num, bs=None):
        if bs is None:
            bs = EVAL_BS
        model.eval()
        head_v2.eval()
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
            b_x = x_num[torch.as_tensor(idxs, dtype=torch.long)].to("cuda:0")
            out = lm_backbone_lora(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            _, p, _, rp = head_v2(out.last_hidden_state.float(), enc["attention_mask"], b_x)
            p_np = p.cpu().numpy()
            r_np = rp.cpu().numpy()
            for bi, orig_i in enumerate(idxs):
                out_p[orig_i] = p_np[bi]
                out_r[orig_i] = r_np[bi]
        ms = (time.perf_counter() - t0) * 1000.0 / N
        return out_p, out_r, ms

    if p_anchor_tr_cpu is None:
        print("Computing Tier 2b proximal anchor logits on train_ID (lora_B==0)...", flush=True)
        p_anc_np, _, _ = eval_lora_split(tr_prompts, tr_x)
        p_anchor_tr_cpu = torch.tensor(p_anc_np, dtype=torch.float32)

    # --- Tier 3a: Light LoRA supervised+RLCD calibration on train_ID ---
    print("\n--- Tier 3a: Fine-Tuning Light LoRA on train_ID (2 epochs) ---", flush=True)
    opt_3a = torch.optim.AdamW(
        [{"params": lora_params, "lr": 2.0e-4, "weight_decay": 1e-2}, {"params": head_params, "lr": 8e-4, "weight_decay": 1e-2}]
    )
    n_tr = len(tr_prompts)
    rng = np.random.default_rng(SEED)
    t0 = time.perf_counter()
    model.train()
    head_v2.train()
    opt_3a.zero_grad(set_to_none=True)
    step_cnt = 0
    for ep in range(2):
        perm = rng.permutation(n_tr)
        ep_loss = 0.0
        for s in range(0, n_tr, MICRO_BS):
            idx_np = perm[s : s + MICRO_BS]
            idx = torch.as_tensor(idx_np, dtype=torch.long)
            enc = tokenizer(
                [tr_prompts[int(i)] for i in idx_np],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_seq_len,
            ).to("cuda:0")
            b_x = tr_x[idx].to("cuda:0")
            b_y = tr_y[idx].to("cuda:0")
            b_r = tr_r[idx].to("cuda:0")
            b_ref = p_anchor_tr_cpu[idx].to("cuda:0").clamp(min=1e-6)

            out = lm_backbone_lora(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            logits, probs, risk_l, _ = head_v2(out.last_hidden_state.float(), enc["attention_mask"], b_x)

            kl_anc = (b_ref * (b_ref.log() - probs.clamp(min=1e-6).log())).sum(dim=-1).mean()
            loss = (
                multiclass_brier_loss(probs, b_y)
                + 0.4 * F.cross_entropy(logits, b_y)
                + 0.5 * F.binary_cross_entropy_with_logits(risk_l, b_r)
                + 0.05 * kl_anc
            )
            (loss / GRAD_ACCUM).backward()
            ep_loss += float(loss.item()) * len(idx)
            step_cnt += 1
            if step_cnt % GRAD_ACCUM == 0 or (s + MICRO_BS >= n_tr):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt_3a.step()
                opt_3a.zero_grad(set_to_none=True)
            done = min(s + MICRO_BS, n_tr)
            if done % 40 == 0 or done == n_tr:
                print(f"  T3a Ep {ep+1}/2 | {done}/{n_tr} ({time.perf_counter() - t0:.1f}s)", flush=True)
        print(f"  Epoch {ep+1}/2 | avg_loss={ep_loss/n_tr:.4f}", flush=True)
    fit_3a_s = time.perf_counter() - t0

    p_3a_id, r_3a_id, ms_3a_id = eval_lora_split(te_id_prompts, te_id_x)
    p_3a_ood, r_3a_ood, ms_3a_ood = eval_lora_split(te_ood_prompts, te_ood_x)
    res_3a_id = evaluate_probs(p_3a_id, y_test_id, ms_3a_id, risk_scores=r_3a_id)
    res_3a_ood = evaluate_probs(p_3a_ood, y_test_ood, ms_3a_ood, risk_scores=r_3a_ood)
    all_results["tiers"]["T3a_LoRA_ID"] = {"fit_sec": fit_3a_s, "ID": res_3a_id, "OOD": res_3a_ood}
    print(format_brief("T3a_LoRA_ID", res_3a_id, res_3a_ood), flush=True)
    save_results_checkpoint(all_results)

    # Cache T3a probabilities on online_OOD and train_ID for proximal KL anchoring during Tier 3b
    p_3a_on, _, _ = eval_lora_split(on_prompts, on_x)
    p_3a_tr, _, _ = eval_lora_split(tr_prompts, tr_x)
    p_3a_on_cpu = torch.tensor(p_3a_on, dtype=torch.float32)
    p_3a_tr_cpu = torch.tensor(p_3a_tr, dtype=torch.float32)

    # --- Tier 3b: Cross-System RLCD+ Self-Evolution on Unseen RE2-TT (online_OOD) ---
    print("\n--- Tier 3b: Cross-System RLCD+ Self-Evolution on online_OOD (Verifiable Top-2 Feedback) ---", flush=True)
    opt_3b = torch.optim.AdamW(
        [{"params": lora_params, "lr": 1.0e-4, "weight_decay": 1e-2}, {"params": head_params, "lr": 5e-4, "weight_decay": 1e-2}]
    )
    t0 = time.perf_counter()
    rlcd_rounds = []
    n_on = len(on_prompts)

    for rnd in range(2):
        p_curr_on, _, _ = eval_lora_split(on_prompts, on_x)
        top2 = np.argsort(-p_curr_on, axis=-1)[:, :2]
        hits = np.array([(y_online_ood[i] == top2[i, 0] or y_online_ood[i] == top2[i, 1]) for i in range(n_on)])
        top1_acc_on = float((top2[:, 0] == y_online_ood).mean())
        top2_hit_on = float(hits.mean())
        print(f"  RLCD+ Round {rnd+1} pre-update on online_OOD: top1={top1_acc_on:.3f}, top2_hit={top2_hit_on:.3f} ({int(hits.sum())}/{n_on})", flush=True)
        rlcd_rounds.append({"round": rnd + 1, "pre_top1": top1_acc_on, "pre_top2_hit": top2_hit_on})

        replay_idx = rng.choice(n_tr, size=16, replace=False)
        items = [("ood", i) for i in range(n_on)] + [("id", int(j)) for j in replay_idx]
        perm_items = [items[k] for k in rng.permutation(len(items))]

        model.train()
        head_v2.train()
        opt_3b.zero_grad(set_to_none=True)
        rnd_loss = 0.0
        for b_start in range(0, len(perm_items), MICRO_BS):
            chunk = perm_items[b_start : b_start + MICRO_BS]
            b_prompts = [on_prompts[idx] if kind == "ood" else tr_prompts[idx] for kind, idx in chunk]
            enc = tokenizer(b_prompts, return_tensors="pt", padding=True, truncation=True, max_length=max_seq_len).to("cuda:0")
            b_x = torch.stack([on_x[idx] if kind == "ood" else tr_x[idx] for kind, idx in chunk]).to("cuda:0")

            out = lm_backbone_lora(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], use_cache=False)
            logits, probs, risk_l, _ = head_v2(out.last_hidden_state.float(), enc["attention_mask"], b_x)

            losses = []
            for bi, (kind, idx) in enumerate(chunk):
                p_i = probs[bi].clamp(1e-5, 1.0 - 1e-5)
                l_i = logits[bi]
                if kind == "id":
                    yi = tr_y[idx].to("cuda:0")
                    ri = tr_r[idx].to("cuda:0")
                    ref_i = p_3a_tr_cpu[idx].to("cuda:0").clamp(min=1e-6)
                    kl_i = (ref_i * (ref_i.log() - p_i.log())).sum()
                    li = (
                        ((p_i - F.one_hot(yi, num_classes=7).float()) ** 2).sum()
                        + 0.4 * F.cross_entropy(l_i.unsqueeze(0), yi.unsqueeze(0))
                        + 0.5 * F.binary_cross_entropy_with_logits(risk_l[bi], ri)
                        + 0.08 * kl_i
                    )
                    losses.append(li)
                else:
                    c1, c2 = int(top2[idx, 0]), int(top2[idx, 1])
                    yi_true = int(y_online_ood[idx])
                    ri = on_r[idx].to("cuda:0")
                    ref_i = p_3a_on_cpu[idx].to("cuda:0").clamp(min=1e-6)
                    kl_i = (ref_i * (ref_i.log() - p_i.log())).sum()

                    bce_r = 0.6 * F.binary_cross_entropy_with_logits(risk_l[bi], ri)
                    if yi_true in (c1, c2):
                        y_pos = yi_true
                        y_bad = c2 if y_pos == c1 else c1
                        li = (
                            ((p_i - F.one_hot(torch.tensor(y_pos, device="cuda:0"), num_classes=7).float()) ** 2).sum()
                            + 0.4 * F.nll_loss(p_i.log().unsqueeze(0), torch.tensor([y_pos], device="cuda:0"))
                            + 0.3 * F.softplus(l_i[y_bad] - l_i[y_pos] + 0.5)
                            + bce_r
                            + 0.08 * kl_i
                        )
                    else:
                        unlik = -0.5 * (torch.log1p(-p_i[c1]) + torch.log1p(-p_i[c2]))
                        if yi_true > 0:
                            unlik = unlik - 0.5 * torch.log1p(-p_i[0])
                        else:
                            unlik = unlik - 0.8 * torch.log(p_i[0])
                        li = unlik + bce_r + 0.08 * kl_i
                    losses.append(li)

            step_loss = torch.stack(losses).mean()
            (step_loss / GRAD_ACCUM).backward()
            rnd_loss += float(step_loss.item()) * len(chunk)
            if ((b_start // MICRO_BS) + 1) % GRAD_ACCUM == 0 or (b_start + MICRO_BS >= len(perm_items)):
                torch.nn.utils.clip_grad_norm_(lora_params + head_params, 1.0)
                opt_3b.step()
                opt_3b.zero_grad(set_to_none=True)
            done = min(b_start + MICRO_BS, len(perm_items))
            if done % 40 == 0 or done == len(perm_items):
                print(f"  T3b Rnd {rnd+1}/2 | {done}/{len(perm_items)} ({time.perf_counter() - t0:.1f}s)", flush=True)
        print(f"  RLCD+ Round {rnd+1} avg_loss={rnd_loss/len(perm_items):.4f}", flush=True)

    fit_3b_s = time.perf_counter() - t0
    p_3b_id, r_3b_id, ms_3b_id = eval_lora_split(te_id_prompts, te_id_x)
    p_3b_ood, r_3b_ood, ms_3b_ood = eval_lora_split(te_ood_prompts, te_ood_x)
    res_3b_id = evaluate_probs(p_3b_id, y_test_id, ms_3b_id, risk_scores=r_3b_id)
    res_3b_ood = evaluate_probs(p_3b_ood, y_test_ood, ms_3b_ood, risk_scores=r_3b_ood)
    all_results["tiers"]["T3b_RLCD_OOD_SelfEvo"] = {
        "fit_sec": fit_3b_s,
        "rounds": rlcd_rounds,
        "ID": res_3b_id,
        "OOD": res_3b_ood,
    }
    print(format_brief("T3b_RLCD_OOD_SelfEvo", res_3b_id, res_3b_ood), flush=True)
    save_results_checkpoint(all_results)

    # Save LoRA + JevV2 head checkpoint + tarball
    os.makedirs(SAVED_LORA_DIR, exist_ok=True)
    model.save_pretrained(SAVED_LORA_DIR)
    torch.save(
        {"head_state": head_v2.state_dict(), "hidden_dim": hidden_dim, "num_dim": num_dim, "n_classes": 7},
        os.path.join(SAVED_LORA_DIR, "jev_v2_alert_head.pt"),
    )
    tar_path = "/content/saved_rcaeval_lora.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(SAVED_LORA_DIR, arcname=os.path.basename(SAVED_LORA_DIR))

    with open(RESULTS_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)

    print(f"\nSaved benchmark results -> {RESULTS_PATH}")
    print(f"Saved Tier2 head -> {TIER2_CKPT_PATH}")
    print(f"Saved Tier3 LoRA + head -> {SAVED_LORA_DIR} & {tar_path}")
    print("RCAEVAL_BENCHMARK_OK")


if __name__ == "__main__":
    main()
