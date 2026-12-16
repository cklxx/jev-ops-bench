import gc
import json
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

assert "model" in globals() and "lm_backbone" in globals() and "train_A" in globals() and "jev_results" in globals(), "Run stages 1-2 first!"

gc.collect()
torch.cuda.empty_cache()

# 1. Zero all lora_B back to clean frozen Base
model.enable_adapter_layers()
with torch.no_grad():
    for n, p in model.named_parameters():
        if "lora_B" in n:
            p.zero_()


# 2. Hot-swap JevDecisionHead with persistent Feature Standardization + LayerNorm(256) trunk
class JevDecisionHead(nn.Module):
    """Single-forward multi-head Jev decision module with standardized mean-pooled features."""

    def __init__(self, hidden_dim: int, n_classes: int = 6):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.n_classes = n_classes
        self.register_buffer("feat_mean", torch.zeros(1, hidden_dim, dtype=torch.float32))
        self.register_buffer("feat_std", torch.ones(1, hidden_dim, dtype=torch.float32))
        self.trunk = nn.Sequential(
            nn.Linear(hidden_dim, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(0.1),
        )
        self.ins_head = nn.Linear(256, n_classes)
        self.act_head = nn.Linear(256 + n_classes, n_classes)
        self.risk_head = nn.Linear(256, n_classes)
        self.log_temp_ins = nn.Parameter(torch.zeros(()))
        self.log_temp_act = nn.Parameter(torch.zeros(()))

    def forward(self, h: torch.Tensor):
        h_std = ((h.float() - self.feat_mean) / self.feat_std.clamp(min=1e-2)).clamp(-10.0, 10.0)
        z = self.trunk(h_std)

        t_ins = torch.exp(torch.clamp(self.log_temp_ins, -0.5, 1.5))
        ins_logits = self.ins_head(z) / t_ins
        ins_probs = torch.softmax(ins_logits, dim=-1)

        act_in = torch.cat([z, ins_probs], dim=-1)
        t_act = torch.exp(torch.clamp(self.log_temp_act, -0.5, 1.5))
        act_logits = self.act_head(act_in) / t_act
        act_probs = torch.softmax(act_logits, dim=-1)

        risk_logits = self.risk_head(z)
        risk_probs = torch.sigmoid(risk_logits)
        return ins_logits, act_logits, risk_logits, ins_probs, act_probs, risk_probs


jev_head = JevDecisionHead(hidden_dim=hidden_dim, n_classes=6).to("cuda:0", dtype=torch.float32)
print(f"Hot-swapped JevDecisionHead (mean-pool + FeatureStandardizer) | params: {sum(p.numel() for p in jev_head.parameters()):,}", flush=True)


# 3. Redefine jev_forward using masked mean-pooling across all non-padding tokens
def jev_forward(prompts: list[str], batch_size: int | None = None):
    """Single-forward pass through lm_backbone with masked mean-pooling + JevDecisionHead."""
    if batch_size is None or len(prompts) <= batch_size:
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda:0")
        bb_out = lm_backbone(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        )
        mask = enc["attention_mask"].unsqueeze(-1).float()
        h = (bb_out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        return jev_head(h)

    chunks = [[] for _ in range(6)]
    for start in range(0, len(prompts), batch_size):
        sub = prompts[start : start + batch_size]
        outs = jev_forward(sub, batch_size=None)
        for j in range(6):
            chunks[j].append(outs[j])
    return tuple(torch.cat(c, dim=0) for c in chunks)


# 4. Extract frozen-Base mean-pooled features on train_A (N=96) and set feat_mean / feat_std
print("\n=== Stage 0a: Extracting Frozen-Base Mean-Pool Features on train_A (N=96) ===", flush=True)
model.eval()
t0 = time.perf_counter()
train_prompts = [build_jev_prompt(r["state"]) for r in train_A]
h_chunks = []
with torch.no_grad():
    for start in range(0, len(train_prompts), JEV_EVAL_BS):
        sub = train_prompts[start : start + JEV_EVAL_BS]
        enc = tokenizer(sub, return_tensors="pt", padding=True).to("cuda:0")
        bb_out = lm_backbone(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            use_cache=False,
        )
        mask = enc["attention_mask"].unsqueeze(-1).float()
        h_sub = (bb_out.last_hidden_state.float() * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        h_chunks.append(h_sub.detach())
        del enc, bb_out, mask, h_sub

h_train = torch.cat(h_chunks, dim=0)
with torch.no_grad():
    f_mean = h_train.mean(dim=0, keepdim=True)
    f_std = h_train.std(dim=0, keepdim=True).clamp(min=1e-2)
    jev_head.feat_mean.copy_(f_mean)
    jev_head.feat_std.copy_(f_std)

hn = F.normalize(h_train - f_mean, dim=-1)
cos_c = hn @ hn.T
off_diag = (cos_c.sum() - len(h_train)) / float(len(h_train) * (len(h_train) - 1))
print(
    f"Extracted h_train {tuple(h_train.shape)} in {time.perf_counter() - t0:.1f}s "
    f"| centered off-diag cos={float(off_diag):.4f} | mean raw std={float(h_train.std(dim=0).mean()):.4f}",
    flush=True,
)

# 5. Fast Head-Only Calibrated Warmup on cached train_A features (120 full-batch steps)
y_ins = torch.tensor([int(r["true_insight_idx"]) for r in train_A], device="cuda:0", dtype=torch.long)
y_act = torch.tensor([int(r["oracle_action_idx"]) for r in train_A], device="cuda:0", dtype=torch.long)
y_risk = torch.tensor(
    [1.0 if env_A.simulate(r["state"], r["oracle_action_idx"])["sla_violated"] else 0.0 for r in train_A],
    device="cuda:0",
    dtype=torch.float32,
)
y_ins_oh = F.one_hot(y_ins, num_classes=6).float()
y_act_oh = F.one_hot(y_act, num_classes=6).float()
row_all = torch.arange(len(train_A), device="cuda:0")

torch.manual_seed(2026)
head_opt = torch.optim.AdamW(jev_head.parameters(), lr=3e-3, weight_decay=0.05)
jev_head.train()
t_h0 = time.perf_counter()
for hstep in range(1, 121):
    head_opt.zero_grad(set_to_none=True)
    ins_logits, act_logits, _, ins_probs, act_probs, risk_probs = jev_head(h_train)
    brier_ins = ((ins_probs - y_ins_oh) ** 2).sum(dim=-1).mean()
    brier_act = ((act_probs - y_act_oh) ** 2).sum(dim=-1).mean()
    l_ins = 1.5 * brier_ins + 0.35 * F.cross_entropy(ins_logits, y_ins)
    l_act = 1.5 * brier_act + 0.35 * F.cross_entropy(act_logits, y_act)
    l_risk = ((risk_probs[row_all, y_act] - y_risk) ** 2).mean()
    loss_h = l_act + 0.6 * l_ins + 0.4 * l_risk
    assert torch.isfinite(loss_h), f"Non-finite Stage 0a loss at step {hstep}: {loss_h}"
    loss_h.backward()
    torch.nn.utils.clip_grad_norm_(jev_head.parameters(), 1.0)
    head_opt.step()
    if hstep in (30, 60, 120):
        with torch.no_grad():
            tr_acc = float((act_probs.argmax(dim=-1) == y_act).float().mean() * 100.0)
        print(f"  [Head-Only step {hstep}/120] loss={float(loss_h.detach()):.4f} | train_A_acc={tr_acc:.1f}%", flush=True)

del head_opt, h_train, h_chunks, y_ins, y_act, y_risk, y_ins_oh, y_act_oh, row_all
gc.collect()
torch.cuda.empty_cache()
print(f"Stage 0a Head-Only Warmup complete in {time.perf_counter() - t_h0:.2f}s", flush=True)

print("\n=== Evaluating Head-Only (Frozen Base) ===")
m_head_A, _ = evaluate_jev(test_A, env_A, batch_size=JEV_EVAL_BS)
m_head_B, _ = evaluate_jev(test_B, env_B, batch_size=JEV_EVAL_BS)
jev_results["runs"]["Head-Only (Frozen Base)"] = {"A": m_head_A, "B": m_head_B}
with open(RESULTS_PATH, "w") as f:
    json.dump(jev_results, f, indent=2)

print("Head-Only (Frozen Base) | Regime A:", {k: v for k, v in m_head_A.items() if k != "selective_gating"}, flush=True)
print("Head-Only (Frozen Base) | Regime B:", {k: v for k, v in m_head_B.items() if k != "selective_gating"}, flush=True)
assert m_head_A["action_acc"] >= 60.0, f"Expected Head-Only test_A >= 60%, got {m_head_A['action_acc']}%"
print("JEV_STAGE2B_OK")
