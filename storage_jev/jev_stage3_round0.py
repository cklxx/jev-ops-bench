import gc
import json
import math
import os
import random
import time
import torch
import torch.nn.functional as F

assert "model" in globals() and "jev_head" in globals() and "train_A" in globals() and "jev_results" in globals(), "Run jev_stage2_env.py first!"

gc.collect()
torch.cuda.empty_cache()

model.enable_adapter_layers()
model.config.use_cache = False
lm_backbone.config.use_cache = False

lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
head_params = [p for p in jev_head.parameters() if p.requires_grad]
print(
    f"Round 0 Jev warmup params -> LoRA: {sum(p.numel() for p in lora_params):,} | JevHead: {sum(p.numel() for p in head_params):,}",
    flush=True,
)

# Precompute single known Regime A oracle action outcome per training row (strictly fair with previous Round 0)
round0_rows = []
for r in train_A:
    sim_orc = env_A.simulate(r["state"], r["oracle_action_idx"])
    round0_rows.append({
        "prompt": build_jev_prompt(r["state"]),
        "y_ins": int(r["true_insight_idx"]),
        "y_act": int(r["oracle_action_idx"]),
        "sla_viol_oracle": 1.0 if sim_orc["sla_violated"] else 0.0,
    })

EPOCHS = 2
BS = 4
total_steps = math.ceil(len(round0_rows) / BS) * EPOCHS
BASE_LR_LORA = 1.5e-4
BASE_LR_HEAD = 3.0e-4
MIN_SCALE = 0.10
WARMUP = 4

optimizer = torch.optim.AdamW(
    [
        {"params": lora_params, "lr": BASE_LR_LORA, "weight_decay": 0.01},
        {"params": head_params, "lr": BASE_LR_HEAD, "weight_decay": 0.02},
    ]
)


def cosine_scale(step: int, max_steps: int, warmup: int = WARMUP, min_scale: float = MIN_SCALE) -> float:
    if step < warmup:
        return float(step + 1) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, max_steps - warmup))
    return min_scale + 0.5 * (1.0 - min_scale) * (1.0 + math.cos(math.pi * progress))


print(f"\n=== Round 0: Calibrated Proper-Scoring Warmup on Regime A (N={len(round0_rows)}, epochs={EPOCHS}, bs={BS}, steps={total_steps}) ===", flush=True)
torch.cuda.reset_peak_memory_stats()
rng = random.Random(2026)
t_start = time.perf_counter()
step_idx = 0
losses = []

for ep in range(EPOCHS):
    order = list(range(len(round0_rows)))
    rng.shuffle(order)
    for b_start in range(0, len(order), BS):
        batch = [round0_rows[k] for k in order[b_start : b_start + BS]]
        scale = cosine_scale(step_idx, total_steps)
        optimizer.param_groups[0]["lr"] = BASE_LR_LORA * scale
        optimizer.param_groups[1]["lr"] = BASE_LR_HEAD * scale

        model.train()
        jev_head.train()
        optimizer.zero_grad(set_to_none=True)

        batch_loss_val = 0.0
        for sb_start in range(0, len(batch), JEV_MICRO_BS):
            sub = batch[sb_start : sb_start + JEV_MICRO_BS]
            prompts = [x["prompt"] for x in sub]
            y_ins = torch.tensor([x["y_ins"] for x in sub], device="cuda:0", dtype=torch.long)
            y_act = torch.tensor([x["y_act"] for x in sub], device="cuda:0", dtype=torch.long)
            y_risk = torch.tensor([x["sla_viol_oracle"] for x in sub], device="cuda:0", dtype=torch.float32)

            ins_logits, act_logits, _, ins_probs, act_probs, risk_probs = jev_forward(prompts)

            y_ins_oh = F.one_hot(y_ins, num_classes=6).float()
            y_act_oh = F.one_hot(y_act, num_classes=6).float()

            brier_ins = ((ins_probs - y_ins_oh) ** 2).sum(dim=-1).mean()
            brier_act = ((act_probs - y_act_oh) ** 2).sum(dim=-1).mean()

            l_ins = 1.5 * brier_ins + 0.35 * F.cross_entropy(ins_logits, y_ins)
            l_act = 1.5 * brier_act + 0.35 * F.cross_entropy(act_logits, y_act)

            row_idx = torch.arange(len(sub), device="cuda:0")
            l_risk = ((risk_probs[row_idx, y_act] - y_risk) ** 2).mean()

            loss = l_act + 0.6 * l_ins + 0.4 * l_risk
            assert torch.isfinite(loss), f"Non-finite Round 0 loss at step {step_idx}: {loss}"
            scaled_loss = loss * (float(len(sub)) / float(len(batch)))
            scaled_loss.backward()
            batch_loss_val += float(scaled_loss.detach())
            del ins_logits, act_logits, ins_probs, act_probs, risk_probs, loss, scaled_loss

        torch.nn.utils.clip_grad_norm_(lora_params + head_params, 0.5)
        optimizer.step()

        losses.append(batch_loss_val)
        step_idx += 1
        if step_idx % 6 == 0 or step_idx == total_steps:
            elapsed = time.perf_counter() - t_start
            t_ins_val = float(torch.exp(torch.clamp(jev_head.log_temp_ins, -0.5, 1.5)).detach())
            t_act_val = float(torch.exp(torch.clamp(jev_head.log_temp_act, -0.5, 1.5)).detach())
            print(
                f"  ep={ep+1}/{EPOCHS} step={step_idx}/{total_steps} | loss={sum(losses[-6:])/len(losses[-6:]):.4f} "
                f"| T_ins={t_ins_val:.3f} T_act={t_act_val:.3f} | elapsed={elapsed:.1f}s",
                flush=True,
            )

del optimizer
gc.collect()
torch.cuda.empty_cache()
print(f"Round 0 Jev warmup finished in {time.perf_counter() - t_start:.1f}s | peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB", flush=True)

print("\n=== Evaluating Jev Round 0 ===")
t_ev = time.perf_counter()
m_r0_A, round0_preds_A = evaluate_jev(test_A, env_A, batch_size=JEV_EVAL_BS)
m_r0_B, round0_preds_B = evaluate_jev(test_B, env_B, batch_size=JEV_EVAL_BS)
jev_results["runs"]["Round 0 (Jev Calibrated SFT)"] = {"A": m_r0_A, "B": m_r0_B}
jev_results["round0_preds_B"] = round0_preds_B

r0_adapter_dir = os.path.join(OUT_DIR, "round0_adapter")
model.save_pretrained(r0_adapter_dir)
torch.save(jev_head.state_dict(), os.path.join(OUT_DIR, "round0_jev_head.pt"))
with open(RESULTS_PATH, "w") as f:
    json.dump(jev_results, f, indent=2)

print(f"Round 0 evaluated in {time.perf_counter() - t_ev:.1f}s", flush=True)
print("Jev Round 0 | Regime A:", {k: v for k, v in m_r0_A.items() if k != "selective_gating"}, flush=True)
print("Jev Round 0 | Regime B:", {k: v for k, v in m_r0_B.items() if k != "selective_gating"}, flush=True)
