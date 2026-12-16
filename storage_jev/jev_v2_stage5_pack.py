import json
import os
import subprocess
import torch

assert "jev_v2_results" in globals() and "model" in globals() and "jev_head" in globals(), "Run jev_v2_stage2-4 first!"

runs = jev_v2_results["runs"]
order = [
    "Rule Heuristic",
    "Head-Only (Frozen Base)",
    "Round 0 (Jev+ Warmup)",
    "Round 1 (Jev+ RLCD)",
    "Round 2 (Jev+ RLCD)",
    "Round 3 (Jev+ RLCD)",
]

print("\n=== V3 JEV / RLCD+ FULL TRAJECTORY (Regime A vs Regime B) ===")
header = (
    "| Method | RegA Act% | RegA ECE | RegA Brier | RegB Ins% | RegB Act% | "
    "RegB Reward | RegB Regret | RegB p99 | RegB SLA% | RegB ECE | RegB Brier | Risk AUROC | p99 MAE | ms/state |"
)
sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
print(header)
print(sep)
for name in order:
    if name not in runs:
        continue
    a = runs[name]["A"]
    b = runs[name]["B"]
    ra = f"{b['risk_auroc']:.4f}" if b.get("risk_auroc") is not None else "N/A"
    pmae = f"{b['p99_mae_all_ms']:.2f}" if b.get("p99_mae_all_ms") is not None else "N/A"
    ms = f"{b['latency_ms_per_state']:.1f}" if b.get("latency_ms_per_state") is not None else "N/A"
    print(
        f"| {name} | {a['action_acc']:.2f}% | {a['ece']:.4f} | {a['brier_action']:.4f} | "
        f"{b['insight_acc']:.2f}% | {b['action_acc']:.2f}% | {b['mean_reward']:.3f} | {b['mean_regret']:.3f} | "
        f"{b['mean_p99_ms']:.2f} | {b['sla_viol_rate']:.2f}% | {b['ece']:.4f} | {b['brier_action']:.4f} | {ra} | {pmae} | {ms} |"
    )

print("\n=== SINGLE CONFIDENCE-GATING ON test_B (Round 3 V3 Jev/RLCD+) ===")
print("| Threshold (tau) | Accepted | Coverage% | Gated Act% | Gated SLA% | Mean Conf |")
print("|---:|---:|---:|---:|---:|---:|")
for row in runs["Round 3 (Jev+ RLCD)"]["B"]["selective_gating"]:
    ga = f"{row['gated_action_acc']:.2f}%" if row["gated_action_acc"] is not None else "N/A"
    gs = f"{row['gated_sla_viol']:.2f}%" if row["gated_sla_viol"] is not None else "N/A"
    mc = f"{row['mean_conf']:.4f}" if row["mean_conf"] is not None else "N/A"
    print(f"| {row['tau']:.2f} | {row['n_accepted']}/48 | {row['coverage']:.2f}% | {ga} | {gs} | {mc} |")

print("\n=== DUAL SAFETY-GATING (conf >= tau AND pred_sla_risk <= risk_cap) ON test_B (Round 3 V3) ===")
print("| Tau | RiskCap | Accepted | Coverage% | Gated Act% | Gated SLA% | Mean p99 |")
print("|---:|---:|---:|---:|---:|---:|---:|")
for row in runs["Round 3 (Jev+ RLCD)"]["B"]["dual_gating"]:
    ga = f"{row['gated_action_acc']:.2f}%" if row["gated_action_acc"] is not None else "N/A"
    gs = f"{row['gated_sla_viol']:.2f}%" if row["gated_sla_viol"] is not None else "N/A"
    mp = f"{row['gated_mean_p99_ms']:.2f}" if row["gated_mean_p99_ms"] is not None else "N/A"
    print(f"| {row['tau']:.2f} | {row['risk_cap']:.2f} | {row['n_accepted']}/48 | {row['coverage']:.2f}% | {ga} | {gs} | {mp} |")

r0_preds = jev_v2_results.get("round0_preds_B", [])
r3_preds = jev_v2_results.get("round3_preds_B", [])
p0_map = {p["idx"]: p for p in r0_preds}
p3_map = {p["idx"]: p for p in r3_preds}

selected_indices = [idx for idx in (17, 45) if idx in p0_map and idx in p3_map]
low_conf_candidates = sorted([p for p in r3_preds if p["idx"] not in selected_indices], key=lambda p: p["pred_action_prob"])
if low_conf_candidates:
    selected_indices.append(low_conf_candidates[0]["idx"])

print("\n=== 3 QUALITATIVE REGIME B CASES (test_B[17], test_B[45], + Low-Confidence Deferred Case) ===")
cases_out = []
for rank, idx in enumerate(selected_indices, 1):
    p0 = p0_map[idx]
    p3 = p3_map[idx]
    s = test_B[idx]["state"]
    note = "low_confidence_deferred" if rank == 3 else "policy_flip_recovery"
    rec = {
        "case_rank": rank,
        "case_type": note,
        "test_idx": idx,
        "bucket": p3["bucket"],
        "oracle_action": p3["oracle_action"],
        "round0": p0,
        "round3": p3,
        "reward_delta": round(p3["reward"] - p0["reward"], 3),
    }
    cases_out.append(rec)
    print(f"\n[Case {rank} ({note}) | test_B[{idx}] ({p3['bucket']}) | Oracle={p3['oracle_action']}]")
    print(
        f"  Round 0: ins={p0['pred_insight']} ({p0['pred_insight_prob']:.3f}) -> act={p0['pred_action']} ({p0['pred_action_prob']:.3f}) "
        f"| pred_risk={p0['pred_sla_risk']:.3f} pred_p99={p0['pred_p99_ms']}ms | actual p99={p0['p99_after_ms']}ms | reward={p0['reward']}"
    )
    print(
        f"  Round 3: ins={p3['pred_insight']} ({p3['pred_insight_prob']:.3f}) -> act={p3['pred_action']} ({p3['pred_action_prob']:.3f}) "
        f"| pred_risk={p3['pred_sla_risk']:.3f} pred_p99={p3['pred_p99_ms']}ms | actual p99={p3['p99_after_ms']}ms | reward={p3['reward']} (delta={rec['reward_delta']:+.3f})"
    )

jev_v2_results["qualitative_cases"] = cases_out

adapter_dir = os.path.join(OUT_DIR, "adapter")
model.save_pretrained(adapter_dir)
head_path = os.path.join(OUT_DIR, "jev_head.pt")
torch.save(jev_head.state_dict(), head_path)
with open(RESULTS_PATH, "w") as f:
    json.dump(jev_v2_results, f, indent=2)

tar_path = "/content/storage_jev_v2.tar.gz"
subprocess.check_call(["tar", "-czf", tar_path, "-C", "/content", "storage_jev_v2"])
print(f"\nSaved V3 adapter to {adapter_dir} and V3 head to {head_path}")
print(f"Packed archive at {tar_path}")
print(subprocess.check_output(["ls", "-lh", OUT_DIR, adapter_dir, tar_path]).decode())
torch.cuda.empty_cache()
