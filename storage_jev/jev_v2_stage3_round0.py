import gc
import json
import math
import os
import random
import time
import torch
import torch.nn.functional as F

assert "model" in globals() and "jev_head" in globals() and "train_A" in globals() and "jev_v2_results" in globals(), "Run jev_v2_stage2 first!"

gc.collect()
torch.cuda.empty_cache()

model.enable_adapter_layers()
model.config.use_cache = False
lm_backbone.config.use_cache = False

lora_params = [p for n, p in model.named_parameters() if p.requires_grad]
head_params = [p for p in jev_head.parameters() if p.requires_grad]
print(f"Round 0 V3 joint params -> LoRA: {sum(p.numel() for p in lora_params):,} | JevV2Head: {sum(p.numel() for p in head_params):,}", flush=True)

round0_rows = []
for r in train_A:
    sim_orc = env_A.simulate(r["state"], r["oracle_action_idx"])
    round0_rows.append({
        "prompt": build_jev_prompt(r["state"]),
        "state": r["state"],
        "y_ins": int(r["true_insight_idx"]),
        "y_act": int(r["oracle_action_idx"]),
        "sla_viol_oracle": 1.0 if sim_orc["sla_violated"] else 0.0,
        "p99_oracle": float(sim_orc["p99_after_ms"]),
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


print(f"\n=== Round 0: Joint LoRA + Warm JevV2Head Calibrated Fine-Tune on Regime A (N={len(round0_rows)}, epochs={EPOCHS}, bs={BS}, steps={total_steps}) ===", flush=True)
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
            states = [x["state"] for x in sub]
            y_ins = torch.tensor([x["y_ins"] for x in sub], device="cuda:0", dtype=torch.long)
            y_act = torch.tensor([x["y_act"] for x in sub], device="cuda:0", dtype=torch.long)
            y_risk = torch.tensor([x["sla_viol_oracle"] for x in sub], device="cuda:0", dtype=torch.float32)
            y_p99 = torch.tensor([x["p99_oracle"] for x in sub], device="cuda:0", dtype=torch.float32)

            ins_logits, act_logits, _, ins_probs, act_probs, risk_probs, pred_p99 = jev_v2_forward(prompts, states)

            y_ins_oh = F.one_hot(y_ins, num_classes=6).float()
            y_act_oh = F.one_hot(y_act, num_classes=6).float()

            brier_ins = ((ins_probs - y_ins_oh) ** 2).sum(dim=-1).mean()
            brier_act = ((act_probs - y_act_oh) ** 2).sum(dim=-1).mean()

            l_ins = 1.5 * brier_ins + 0.35 * F.cross_entropy(ins_logits, y_ins)
            l_act = 1.5 * brier_act + 0.35 * F.cross_entropy(act_logits, y_act)

            row_idx = torch.arange(len(sub), device="cuda:0")
            l_risk = ((risk_probs[row_idx, y_act] - y_risk) ** 2).mean()
            l_p99 = F.smooth_l1_loss(pred_p99[row_idx, y_act] / 20.0, y_p99 / 20.0, beta=0.25)

            loss = l_act + 0.6 * l_ins + 0.5 * l_risk + 0.5 * l_p99
            assert torch.isfinite(loss), f"Non-finite V3 Round 0 loss at step {step_idx}: {loss}"
            scaled_loss = loss * (float(len(sub)) / float(len(batch)))
            scaled_loss.backward()
            batch_loss_val += float(scaled_loss.detach())
            del ins_logits, act_logits, ins_probs, act_probs, risk_probs, pred_p99, loss, scaled_loss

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
print(f"Round 0 V3 joint fine-tune finished in {time.perf_counter() - t_start:.1f}s | peak VRAM: {torch.cuda.max_memory_allocated()/1024**3:.2f} GB", flush=True)

# Snapshot Round 0 LoRA weights on GPU for proximal anchor regularization in Rounds 1-3
r0_lora_snap = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
print(f"Snapshotted {len(r0_lora_snap)} Round 0 LoRA tensors ({sum(p.numel()*2 for p in r0_lora_snap.values())/1024**2:.1f} MB) for proximal regularization.", flush=True)

print("\n=== Evaluating V3 Round 0 ===")
t_ev = time.perf_counter()
m_r0_A, round0_preds_A = evaluate_jev_v2(test_A, env_A, batch_size=JEV_EVAL_BS)
m_r0_B, round0_preds_B = evaluate_jev_v2(test_B, env_B, batch_size=JEV_EVAL_BS)
jev_v2_results["runs"]["Round 0 (Jev+ Warmup)"] = {"A": m_r0_A, "B": m_r0_B}
jev_v2_results["round0_preds_B"] = round0_preds_B

r0_adapter_dir = os.path.join(OUT_DIR, "round0_adapter")
model.save_pretrained(r0_adapter_dir)
torch.save(jev_head.state_dict(), os.path.join(OUT_DIR, "round0_jev_head.pt"))
with open(RESULTS_PATH, "w") as f:
    json.dump(jev_v2_results, f, indent=2)

print(f"Round 0 evaluated in {time.perf_counter() - t_ev:.1f}s", flush=True)
print("V3 Round 0 | Regime A:", {k: v for k, v in m_r0_A.items() if k not in ("selective_gating", "dual_gating")}, flush=True)
print("V3 Round 0 | Regime B:", {k: v for k, v in m_r0_B.items() if k not in ("selective_gating", "dual_gating")}, flush=True)
assert m_r0_A["action_acc"] >= 90.0, f"Expected V3 Round 0 Regime A >= 90%, got {m_r0_A['action_acc']}%"
