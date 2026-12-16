import gc
import json
import math
import os
import random
import time
import numpy as np
import torch
import torch.nn.functional as F

assert "model" in globals() and "online_B" in globals() and "all_results" in globals(), "Run stage2 & stage3 first!"

verified_replay_B = []
for rk in ["Round 1 (Self-Evolve)", "Round 2 (Self-Evolve)", "Round 3 (Self-Evolve)"]:
    all_results["runs"].pop(rk, None)
all_results.pop("round3_preds_B", None)


def encode_sft_pair(state: dict, ins_idx: int, act_idx: int):
    prompt = build_insight_prompt(state, few_shot=False)
    completion = build_sft_completion(ins_idx, act_idx) + tokenizer.eos_token
    p_ids = tokenizer.encode(prompt, add_special_tokens=False)
    c_ids = tokenizer.encode(completion, add_special_tokens=False)
    return p_ids + c_ids, len(p_ids)


def run_self_evolve_round(round_idx: int):
    assert round_idx in (1, 2, 3)
    gc.collect()
    torch.cuda.empty_cache()

    lrs = {1: 1.0e-4, 2: 8.0e-5, 3: 6.0e-5}
    base_lr = lrs[round_idx]
    round_states = [r["state"] for r in online_B[round_idx - 1]]
    rng = random.Random(900 + round_idx * 41)
    np_rng = np.random.default_rng(900 + round_idx * 41)

    print(
        f"\n================ Within-State Self-Evolution Round {round_idx} (K=3, lr={base_lr:.1e}) ================",
        flush=True,
    )
    t_round = time.perf_counter()

    # 1. Within-State Group Counterfactual Rollout (K=3 on 48 fresh Regime B states; ZERO oracle labels!)
    ins_prompts = [build_insight_prompt(s, few_shot=False) for s in round_states]
    ins_probs, _ = score_6class_batched(model, ins_prompts, batch_size=8)
    pred_ins = ins_probs.argmax(axis=1)

    dec_prompts = [
        build_decision_prompt(round_states[i], int(pred_ins[i]), few_shot=False)
        for i in range(len(round_states))
    ]
    _, act_logits = score_6class_batched(model, dec_prompts, batch_size=8)

    round_items = []
    verified_cnt = 0
    a1_rewards, a1_slas, best_rewards = [], [], []

    for i, s in enumerate(round_states):
        a1 = int(np.argmax(act_logits[i]))
        rem = [a for a in range(len(ACTIONS)) if a != a1]
        if round_idx == 1:
            rem_probs = np.ones(len(rem), dtype=np.float64) / len(rem)
        else:
            rem_l = np.array([act_logits[i, a] / 2.0 for a in rem], dtype=np.float64)
            rem_l -= rem_l.max()
            p_soft = np.exp(rem_l)
            p_soft /= p_soft.sum()
            rem_probs = 0.5 * p_soft + 0.5 * (1.0 / len(rem))
        a2, a3 = [int(x) for x in np_rng.choice(rem, size=2, replace=False, p=rem_probs)]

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
                "pred_ins_idx": int(pred_ins[i]),
                "a_pos": a_pos,
                "losers": losers,
                "r_pos": r_pos,
                "margin": round(float(margin), 3),
                "is_verified": True,
                "round": round_idx,
            }
            round_items.append(rec)
            verified_replay_B.append(rec)
        else:
            round_items.append({
                "state": s,
                "pred_ins_idx": int(pred_ins[i]),
                "a_pos": a1,
                "losers": [a1],
                "r_pos": trials[0][1],
                "margin": 0.0,
                "is_verified": False,
                "round": round_idx,
            })

    print(
        f"[Round {round_idx} Explore K=3] primary_reward={np.mean(a1_rewards):.3f} | primary_sla_viol={np.mean(a1_slas)*100:.1f}% "
        f"| best_of_3_reward={np.mean(best_rewards):.3f} | verified_winners={verified_cnt}/{len(round_states)}",
        flush=True,
    )

    # 2. Action-balanced prior replay + 16 Regime A anchors (~76 items -> 19 steps @ bs=4)
    prior_winners = [x for x in verified_replay_B[:-verified_cnt]] if verified_cnt < len(verified_replay_B) else []
    by_act = {a: [] for a in range(len(ACTIONS))}
    for x in prior_winners:
        by_act[x["a_pos"]].append(x)
    prior_bal = []
    for a in range(len(ACTIONS)):
        by_act[a].sort(key=lambda x: x["margin"], reverse=True)
        prior_bal.extend(by_act[a][:2])
    prior_bal = prior_bal[:12]

    train_items = []
    for rec in round_items + prior_bal:
        if rec["is_verified"]:
            cond_ins = rec["a_pos"] if rng.random() < 0.5 else rec["pred_ins_idx"]
        else:
            cond_ins = rec["pred_ins_idx"]
        train_items.append({
            "prompt": build_decision_prompt(rec["state"], cond_ins, few_shot=False),
            "a_pos": rec["a_pos"],
            "losers": rec["losers"],
            "is_verified": rec["is_verified"],
            "is_anchor": False,
        })

    for r in rng.sample(train_A, k=min(16, len(train_A))):
        train_items.append({
            "prompt": build_decision_prompt(r["state"], r["true_insight_idx"], few_shot=False),
            "a_pos": r["oracle_action_idx"],
            "losers": [],
            "is_verified": True,
            "is_anchor": True,
        })

    rng.shuffle(train_items)
    print(
        f"[Round {round_idx} Policy Batch] total={len(train_items)} (cur={len(round_items)}, prior_bal={len(prior_bal)}, anchor_A=16)",
        flush=True,
    )

    # 3. Within-State Pairwise Contrastive Policy Update
    model.enable_adapter_layers()
    model.train()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=base_lr, weight_decay=0.01)

    BS = 4
    n_pol_steps = math.ceil(len(train_items) / BS)
    torch.cuda.reset_peak_memory_stats()
    pol_losses = []

    for step in range(n_pol_steps):
        batch = train_items[step * BS : (step + 1) * BS]
        prompts = [x["prompt"] for x in batch]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to("cuda:0")
        seq_len = int(enc["input_ids"].shape[1])
        last_pos = enc["attention_mask"].sum(dim=1) - 1
        kept_k = int(seq_len - int(last_pos.min().item()))

        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], logits_to_keep=kept_k)
        rel_pos = last_pos - (seq_len - kept_k)
        row_idx = torch.arange(len(batch), device="cuda:0")
        logits_6 = out.logits[row_idx, rel_pos, :].index_select(dim=-1, index=LETTER_IDS_T).float()
        log_probs = F.log_softmax(logits_6, dim=-1)
        probs = torch.exp(log_probs)

        sample_losses = []
        for i, item in enumerate(batch):
            if item["is_anchor"]:
                sample_losses.append(-log_probs[i, item["a_pos"]])
            elif item["is_verified"]:
                a_p = item["a_pos"]
                ce_term = -log_probs[i, a_p]
                pair_terms = [
                    F.softplus(2.0 - (logits_6[i, a_p] - logits_6[i, a_n]))
                    for a_n in item["losers"]
                ]
                pair_loss = torch.stack(pair_terms).mean()
                sample_losses.append(0.7 * ce_term + 0.3 * pair_loss)
            else:
                a1_bad = item["a_pos"]
                ul = -torch.log(torch.clamp(1.0 - probs[i, a1_bad], min=1e-4))
                sample_losses.append(0.25 * ul)

        loss = torch.stack(sample_losses).mean()
        assert torch.isfinite(loss), f"Non-finite loss at round {round_idx} step {step}: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
        optimizer.step()
        pol_losses.append(float(loss.detach()))

        if (step + 1) % 6 == 0 or (step + 1) == n_pol_steps:
            print(f"  [Policy step {step+1}/{n_pol_steps}] loss={sum(pol_losses[-6:])/len(pol_losses[-6:]):.4f}", flush=True)
        del enc, out, logits_6, log_probs, probs, sample_losses, loss

    # 4. Action-Balanced Causal Insight + Decision SFT
    all_by_act = {a: [] for a in range(len(ACTIONS))}
    for rec in verified_replay_B:
        all_by_act[rec["a_pos"]].append(rec)
    bal_B_sft = []
    for a in range(len(ACTIONS)):
        all_by_act[a].sort(key=lambda x: (x["round"] == round_idx, x["margin"]), reverse=True)
        bal_B_sft.extend(all_by_act[a][:3])
    bal_B_sft = bal_B_sft[:18]

    sft_mix = [encode_sft_pair(rec["state"], rec["a_pos"], rec["a_pos"]) for rec in bal_B_sft]
    for r in rng.sample(train_A, k=6):
        sft_mix.append(encode_sft_pair(r["state"], r["true_insight_idx"], r["oracle_action_idx"]))
    rng.shuffle(sft_mix)

    for pg in optimizer.param_groups:
        pg["lr"] = base_lr * 0.7
    sft_losses = []
    for s_step in range(0, len(sft_mix), BS):
        sub = sft_mix[s_step : s_step + BS]
        input_ids, attn_mask, labels, start_pos = collate_sft_batch(sub)
        seq_len = input_ids.shape[1]
        kept_k = seq_len - start_pos
        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, attention_mask=attn_mask, logits_to_keep=kept_k)
        shift_logits = out.logits[:, :-1, :].float().contiguous()
        shift_labels = labels[:, start_pos + 1 :].contiguous()
        loss = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1), ignore_index=-100)
        assert torch.isfinite(loss), f"Non-finite insight-SFT loss: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable_params, 0.5)
        optimizer.step()
        sft_losses.append(float(loss.detach()))
        del input_ids, attn_mask, labels, out, shift_logits, shift_labels, loss

    del optimizer
    gc.collect()
    torch.cuda.empty_cache()
    peak_gb = torch.cuda.max_memory_allocated() / 1024**3
    print(
        f"[Round {round_idx} Update Done] sft_B_bal={len(bal_B_sft)} | insight_sft_loss={sum(sft_losses)/max(len(sft_losses),1):.4f} | peak VRAM={peak_gb:.2f} GB",
        flush=True,
    )

    if round_idx == 2:
        r2_dir = os.path.join(OUT_DIR, "round2_adapter")
        model.save_pretrained(r2_dir)
        print("Saved Round 2 adapter checkpoint to", r2_dir, flush=True)

    # 5. Evaluate on held-out Regime A and Regime B
    m_A, _ = evaluate_model_policy(model, test_A, env_A, few_shot=False, batch_size=8)
    m_B, preds_B = evaluate_model_policy(model, test_B, env_B, few_shot=False, batch_size=8)
    tag = f"Round {round_idx} (Self-Evolve)"
    all_results["runs"][tag] = {"A": m_A, "B": m_B}
    if round_idx == 3:
        all_results["round3_preds_B"] = preds_B
    with open(RESULTS_PATH, "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"{tag} | Regime A: {m_A}", flush=True)
    print(f"{tag} | Regime B: {m_B}", flush=True)
    print(f"Round {round_idx} total elapsed: {time.perf_counter() - t_round:.1f}s", flush=True)
