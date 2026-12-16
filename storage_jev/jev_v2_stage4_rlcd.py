import gc
import json
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn.functional as F

assert "model" in globals() and "jev_head" in globals() and "r0_lora_snap" in globals() and "jev_v2_results" in globals(), "Run jev_v2_stage2-3 first!"

verified_replay_B_v2 = []
for rk in ["Round 1 (Jev+ RLCD)", "Round 2 (Jev+ RLCD)", "Round 3 (Jev+ RLCD)"]:
    jev_v2_results["runs"].pop(rk, None)
for pk in ["round1_preds_B", "round2_preds_B", "round3_preds_B"]:
    jev_v2_results.pop(pk, None)


def build_soft_target(a_pos: int, losers: list[int], margin: float, device: torch.device) -> torch.Tensor:
    q = torch.zeros(6, device=device, dtype=torch.float32)
    c = min(0.94, max(0.72, 0.72 + 0.04 * float(margin)))
    q[a_pos] = c
    loser_set = set(losers)
    other_good = [a for a in range(6) if a != a_pos and a not in loser_set]
    rem_pool = other_good if len(other_good) > 0 else [a for a in range(6) if a != a_pos]
    mass = (1.0 - c) / float(len(rem_pool))
    for a in rem_pool:
        q[a] = mass
    return q


def run_rlcd_v2_round(round_idx: int):
    assert round_idx in (1, 2, 3)
    gc.collect()
    torch.cuda.empty_cache()

    lrs_lora = {1: 1.0e-4, 2: 7.5e-5, 3: 5.0e-5}
    lrs_head = {1: 5.0e-4, 2: 3.5e-4, 3: 2.0e-4}
    sigmas = {1: 2.5, 2: 1.4, 3: 0.9}

    base_lr_lora = lrs_lora[round_idx]
    base_lr_head = lrs_head[round_idx]
    sigma = sigmas[round_idx]

    round_states = [r["state"] for r in online_B[round_idx - 1]]
    rng = random.Random(900 + round_idx * 41)
    np_rng = np.random.default_rng(900 + round_idx * 41)

    epochs = 1 if total_vram_gb < 35.0 else 2
    print(
        f"\n================ V3 Jev/RLCD+ Round {round_idx} (K=3, sigma={sigma}, ep={epochs}, lr_lora={base_lr_lora:.1e}, lr_head={base_lr_head:.1e}) ================",
        flush=True,
    )
    t_round = time.perf_counter()

    # 1. Single-forward readout + RLCD Gaussian-logit-noise K=3 counterfactual exploration (ZERO Regime B oracle labels!)
    model.eval()
    jev_head.eval()
    explore_prompts = [build_jev_prompt(s) for s in round_states]
    with torch.no_grad():
        _, act_logits_t, _, _, _, _, _ = jev_v2_forward(explore_prompts, round_states, batch_size=JEV_EVAL_BS)
    act_logits = act_logits_t.cpu().numpy()
    del act_logits_t
    torch.cuda.empty_cache()

    round_items = []
    verified_cnt = 0
    a1_rewards, a1_slas, best_rewards = [], [], []

    for i, s in enumerate(round_states):
        a1 = int(np.argmax(act_logits[i]))
        rem = [a for a in range(len(ACTIONS)) if a != a1]
        rem_noisy = np.array([act_logits[i, a] for a in rem], dtype=np.float64) + np_rng.normal(0.0, sigma, size=len(rem))
        top2_idx = np.argsort(rem_noisy)[::-1][:2]
        a2, a3 = int(rem[int(top2_idx[0])]), int(rem[int(top2_idx[1])])

        trials = []
        for ak in (a1, a2, a3):
            sim = env_B.simulate(s, ak)
            trials.append((ak, sim["reward"], sim["p99_after_ms"], sim["sla_violated"]))

        a1_rewards.append(trials[0][1])
        a1_slas.append(1.0 if trials[0][3] else 0.0)

        trials_sorted = sorted(trials, key=lambda t: t[1], reverse=True)
        a_pos, r_pos, p99_pos, sla_pos = trials_sorted[0]
        _, r_mid, _, _ = trials_sorted[1]
        _, r_low, _, _ = trials_sorted[2]
        best_rewards.append(r_pos)
        margin = r_pos - r_low

        clean_win = (not sla_pos) and (margin >= 0.8 or (r_pos - r_mid) >= 0.3)
        rescue_win = (p99_pos <= s["ssd_p99_ms"] - 3.0) and (margin >= 1.5)
        is_verified = clean_win or rescue_win

        losers = [ak for (ak, rk, _, slak) in trials if ak != a_pos and ((r_pos - rk) >= 0.8 or slak)]
        if is_verified and losers:
            verified_cnt += 1
            rec = {
                "state": s,
                "prompt": explore_prompts[i],
                "a1": a1,
                "a_pos": a_pos,
                "losers": losers,
                "trials": trials,
                "r_pos": r_pos,
                "margin": round(float(margin), 3),
                "is_verified": True,
                "is_anchor": False,
                "round": round_idx,
            }
            round_items.append(rec)
            verified_replay_B_v2.append(rec)
        else:
            best_obs_r = trials_sorted[0][1]
            bad_acts = [ak for (ak, rk, _, slak) in trials if slak or rk < best_obs_r - 0.5]
            if not bad_acts:
                bad_acts = [a1]
            round_items.append({
                "state": s,
                "prompt": explore_prompts[i],
                "a1": a1,
                "a_pos": a1,
                "losers": bad_acts,
                "trials": trials,
                "r_pos": trials[0][1],
                "margin": 0.0,
                "is_verified": False,
                "is_anchor": False,
                "round": round_idx,
            })

    print(
        f"[Round {round_idx} Explore K=3] primary_reward={np.mean(a1_rewards):.3f} | primary_sla_viol={np.mean(a1_slas)*100:.1f}% "
        f"| best_of_3_reward={np.mean(best_rewards):.3f} | verified_winners={verified_cnt}/{len(round_states)}",
        flush=True,
    )

    # 2. Action-balanced prior replay (up to 18) + stronger Regime A anchor replay (24)
    prior_winners = [x for x in verified_replay_B_v2[:-verified_cnt]] if verified_cnt < len(verified_replay_B_v2) else []
    by_act = {a: [] for a in range(len(ACTIONS))}
    for x in prior_winners:
        by_act[x["a_pos"]].append(x)
    prior_bal = []
    for a in range(len(ACTIONS)):
        by_act[a].sort(key=lambda x: x["margin"], reverse=True)
        prior_bal.extend(by_act[a][:3])
    prior_bal = prior_bal[:18]

    train_items = list(round_items) + list(prior_bal)
    for r in rng.sample(train_A, k=min(24, len(train_A))):
        sim_orc = env_A.simulate(r["state"], r["oracle_action_idx"])
        train_items.append({
            "state": r["state"],
            "prompt": build_jev_prompt(r["state"]),
            "y_ins": int(r["true_insight_idx"]),
            "y_act": int(r["oracle_action_idx"]),
            "sla_viol_anchor": 1.0 if sim_orc["sla_violated"] else 0.0,
            "p99_anchor": float(sim_orc["p99_after_ms"]),
            "is_verified": True,
            "is_anchor": True,
        })

    print(
        f"[Round {round_idx} RLCD+ Dataset] total={len(train_items)} (cur={len(round_items)}, prior_bal={len(prior_bal)}, anchor_A=24)",
        flush=True,
    )

    # 3. Single-forward Stabilized RLCD+ Update with Proximal Anchor Regularization
    model.enable_adapter_layers()
    named_lora_params = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    lora_params = [p for _, p in named_lora_params]
    head_params = [p for p in jev_head.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": lora_params, "lr": base_lr_lora, "weight_decay": 0.01},
            {"params": head_params, "lr": base_lr_head, "weight_decay": 0.02},
        ]
    )

    BS = 4
    steps_per_ep = math.ceil(len(train_items) / BS)
    total_steps = steps_per_ep * epochs
    WARMUP = 3

    def cos_scale(step: int) -> float:
        if step < WARMUP:
            return float(step + 1) / float(max(1, WARMUP))
        prog = float(step - WARMUP) / float(max(1, total_steps - WARMUP))
        return 0.35 + 0.65 * 0.5 * (1.0 + math.cos(math.pi * prog))

    torch.cuda.reset_peak_memory_stats()
    all_losses = []
    step_idx = 0
    uniform_6 = torch.full((6,), 1.0 / 6.0, device="cuda:0", dtype=torch.float32)

    for ep in range(epochs):
        ep_items = list(train_items)
        rng.shuffle(ep_items)
        for b_start in range(0, len(ep_items), BS):
            batch = ep_items[b_start : b_start + BS]
            sc = cos_scale(step_idx)
            optimizer.param_groups[0]["lr"] = base_lr_lora * sc
            optimizer.param_groups[1]["lr"] = base_lr_head * sc

            model.train()
            jev_head.train()
            optimizer.zero_grad(set_to_none=True)

            batch_loss_val = 0.0
            for sb_start in range(0, len(batch), JEV_MICRO_BS):
                sub = batch[sb_start : sb_start + JEV_MICRO_BS]
                prompts = [x["prompt"] for x in sub]
                states = [x["state"] for x in sub]
                _, _, _, ins_probs, act_probs, risk_probs, pred_p99 = jev_v2_forward(prompts, states)

                sample_losses = []
                for i, item in enumerate(sub):
                    p_ins = ins_probs[i]
                    p_act = act_probs[i]
                    p_risk = risk_probs[i]
                    p_p99 = pred_p99[i]

                    if item["is_anchor"]:
                        y_act = item["y_act"]
                        y_ins = item["y_ins"]
                        q_act = torch.zeros(6, device="cuda:0", dtype=torch.float32)
                        q_act[y_act] = 1.0
                        q_ins = torch.zeros(6, device="cuda:0", dtype=torch.float32)
                        q_ins[y_ins] = 1.0

                        l_act = 1.5 * ((p_act - q_act) ** 2).sum() + 0.25 * (-torch.log(p_act[y_act].clamp(min=1e-6)))
                        l_ins = 1.0 * ((p_ins - q_ins) ** 2).sum() + 0.20 * (-torch.log(p_ins[y_ins].clamp(min=1e-6)))
                        l_risk = (p_risk[y_act] - float(item["sla_viol_anchor"])) ** 2
                        l_p99 = F.smooth_l1_loss(
                            p_p99[y_act] / 20.0,
                            torch.tensor(item["p99_anchor"] / 20.0, device="cuda:0", dtype=torch.float32),
                            beta=0.25,
                        )
                    elif item["is_verified"]:
                        a_p = item["a_pos"]
                        losers = item["losers"]
                        q_cal = build_soft_target(a_p, losers, item["margin"], device=p_act.device)

                        l_act = (
                            1.5 * ((p_act - q_cal) ** 2).sum()
                            + 0.20 * (-(q_cal * torch.log(p_act.clamp(min=1e-6))).sum())
                            + 0.50 * torch.stack([p_act[a_n] ** 2 for a_n in losers]).mean()
                        )
                        l_ins = 1.0 * ((p_ins - q_cal) ** 2).sum() + 0.15 * (-(q_cal * torch.log(p_ins.clamp(min=1e-6))).sum())
                        l_risk = torch.stack([(p_risk[ak] - (1.0 if slak else 0.0)) ** 2 for (ak, _, _, slak) in item["trials"]]).mean()
                        l_p99 = torch.stack([
                            F.smooth_l1_loss(
                                p_p99[ak] / 20.0,
                                torch.tensor(p99k / 20.0, device="cuda:0", dtype=torch.float32),
                                beta=0.25,
                            )
                            for (ak, _, p99k, _) in item["trials"]
                        ]).mean()
                    else:
                        bad_acts = item["losers"]
                        l_act = (
                            0.80 * torch.stack([p_act[ab] ** 2 for ab in bad_acts]).mean()
                            + 0.25 * ((p_act - uniform_6) ** 2).sum()
                        )
                        l_ins = 0.15 * ((p_ins - uniform_6) ** 2).sum()
                        l_risk = torch.stack([(p_risk[ak] - (1.0 if slak else 0.0)) ** 2 for (ak, _, _, slak) in item["trials"]]).mean()
                        l_p99 = torch.stack([
                            F.smooth_l1_loss(
                                p_p99[ak] / 20.0,
                                torch.tensor(p99k / 20.0, device="cuda:0", dtype=torch.float32),
                                beta=0.25,
                            )
                            for (ak, _, p99k, _) in item["trials"]
                        ]).mean()

                    sample_losses.append(l_act + 0.6 * l_ins + 0.7 * l_risk + 0.5 * l_p99)

                loss = torch.stack(sample_losses).mean()
                assert torch.isfinite(loss), f"Non-finite RLCD+ sample loss at round {round_idx} step {step_idx}: {loss}"
                scaled_loss = loss * (float(len(sub)) / float(len(batch)))
                scaled_loss.backward()
                batch_loss_val += float(scaled_loss.detach())
                del ins_probs, act_probs, risk_probs, pred_p99, sample_losses, loss, scaled_loss

            prox_loss = 0.05 * torch.stack([(p - r0_lora_snap[n]).pow(2).mean() for n, p in named_lora_params]).mean()
            prox_loss.backward()
            batch_loss_val += float(prox_loss.detach())
            del prox_loss

            torch.nn.utils.clip_grad_norm_(lora_params + head_params, 0.5)
            optimizer.step()
            all_losses.append(batch_loss_val)
            step_idx += 1

            if step_idx % 5 == 0 or step_idx == total_steps:
                t_ins_v = float(torch.exp(torch.clamp(jev_head.log_temp_ins, -0.5, 1.5)).detach())
                t_act_v = float(torch.exp(torch.clamp(jev_head.log_temp_act, -0.5, 1.5)).detach())
                aq_norm = float(jev_head.attn_query.weight.norm().detach())
                print(
                    f"  [RLCD+ step {step_idx}/{total_steps}] loss={sum(all_losses[-5:])/len(all_losses[-5:]):.4f} "
                    f"| T_ins={t_ins_v:.3f} T_act={t_act_v:.3f} | attn_q={aq_norm:.4f}",
                    flush=True,
                )

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(f"[Round {round_idx} Update Done] peak VRAM={peak_gb:.2f} GB", flush=True)

    ckpt_dir = os.path.join(OUT_DIR, f"round{round_idx}_adapter")
    model.save_pretrained(ckpt_dir)
    torch.save(jev_head.state_dict(), os.path.join(OUT_DIR, f"round{round_idx}_jev_head.pt"))

    m_A, _ = evaluate_jev_v2(test_A, env_A, batch_size=JEV_EVAL_BS)
    m_B, preds_B = evaluate_jev_v2(test_B, env_B, batch_size=JEV_EVAL_BS)
    tag = f"Round {round_idx} (Jev+ RLCD)"
    jev_v2_results["runs"][tag] = {"A": m_A, "B": m_B}
    jev_v2_results[f"round{round_idx}_preds_B"] = preds_B
    with open(RESULTS_PATH, "w") as f:
        json.dump(jev_v2_results, f, indent=2)

    print(f"{tag} | Regime A:", {k: v for k, v in m_A.items() if k not in ("selective_gating", "dual_gating")}, flush=True)
    print(f"{tag} | Regime B:", {k: v for k, v in m_B.items() if k not in ("selective_gating", "dual_gating")}, flush=True)
    print(f"Round {round_idx} total elapsed: {time.perf_counter() - t_round:.1f}s", flush=True)
