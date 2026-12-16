import json
import os
import shutil
import subprocess
import torch

assert "all_results" in globals() and "model" in globals(), "Run stages 2-4 first!"

runs = all_results["runs"]
order = [
    "Rule Heuristic",
    "Base (2-shot)",
    "Round 0 (LoRA SFT)",
    "Round 1 (Self-Evolve)",
    "Round 2 (Self-Evolve)",
    "Round 3 (Self-Evolve)",
]

print("\n=== FULL COMPARISON TABLE (Regime A vs Regime B) ===")
header = "| Method | RegA Ins% | RegA Act% | RegA Reward | RegA SLA% | RegB Ins% | RegB Act% | RegB Reward | RegB Regret | RegB SLA% | RegB ECE |"
sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
print(header)
print(sep)
for name in order:
    if name not in runs:
        continue
    a = runs[name]["A"]
    b = runs[name]["B"]
    print(
        f"| {name} | {a['insight_acc']:.1f}% | {a['action_acc']:.1f}% | {a['mean_reward']:.3f} | {a['sla_viol_rate']:.1f}% | "
        f"{b['insight_acc']:.1f}% | {b['action_acc']:.1f}% | {b['mean_reward']:.3f} | {b['mean_regret']:.3f} | {b['sla_viol_rate']:.1f}% | {b['ece']:.4f} |"
    )

r0_preds = all_results.get("round0_preds_B", [])
r3_preds = all_results.get("round3_preds_B", [])
improved = []
for p0, p3 in zip(r0_preds, r3_preds):
    if p0["pred_action"] != p0["oracle_action"] and p3["pred_action"] == p3["oracle_action"]:
        improved.append((p3["reward"] - p0["reward"], p0, p3))
improved.sort(key=lambda x: x[0], reverse=True)
chosen = improved[:3]
if len(chosen) < 3:
    others = [
        (p3["reward"] - p0["reward"], p0, p3)
        for p0, p3 in zip(r0_preds, r3_preds)
        if all(p0["idx"] != c[1]["idx"] for c in chosen)
    ]
    others.sort(key=lambda x: x[0], reverse=True)
    chosen.extend(others[: 3 - len(chosen)])

print("\n=== 3 QUALITATIVE REGIME B CASES (Round 0 vs Round 3 + Greedy Generation Check) ===")
model.eval()
cases_out = []
for rank, (delta_r, p0, p3) in enumerate(chosen, 1):
    idx = p0["idx"]
    s = test_B[idx]["state"]
    prompt = build_insight_prompt(s, few_shot=False)
    enc = tokenizer(prompt, return_tensors="pt").to("cuda:0")
    with torch.no_grad():
        gen_ids = model.generate(
            **enc,
            max_new_tokens=28,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    gen_txt = tokenizer.decode(gen_ids[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    del enc, gen_ids
    case_rec = {
        "case_rank": rank,
        "test_idx": idx,
        "telemetry": {
            "nvme_util": s["nvme_util_pct"],
            "nvme_hit": s["nvme_hit_rate"],
            "dirty_pct": s["dirty_ratio_pct"],
            "nvme_waf": s["nvme_waf"],
            "comp_gb": s["compaction_backlog_gb"],
            "ssd_qd": s["ssd_qdepth"],
            "cold_pct": s["cold_data_pct"],
            "top_tenant": s["top_tenant_iops_share"],
            "ssd_p99_ms": s["ssd_p99_ms"],
            "sla_ms": s["sla_target_ms"],
        },
        "oracle_action": p0["oracle_action"],
        "round0": {
            "insight": p0["pred_insight"],
            "action": p0["pred_action"],
            "p99_ms": p0["p99_after_ms"],
            "reward": p0["reward"],
            "sla_violated": p0["sla_violated"],
        },
        "round3": {
            "insight": p3["pred_insight"],
            "action": p3["pred_action"],
            "p99_ms": p3["p99_after_ms"],
            "reward": p3["reward"],
            "sla_violated": p3["sla_violated"],
            "greedy_generation": gen_txt,
        },
        "reward_delta": round(delta_r, 3),
    }
    cases_out.append(case_rec)
    print(f"\n[Case {rank} | test_B[{idx}] | Oracle={p0['oracle_action']}]")
    print(f"  Telemetry: {case_rec['telemetry']}")
    print(f"  Round 0: insight={p0['pred_insight']} -> action={p0['pred_action']} | p99={p0['p99_after_ms']}ms | SLA_viol={p0['sla_violated']} | reward={p0['reward']}")
    print(f"  Round 3: insight={p3['pred_insight']} -> action={p3['pred_action']} | p99={p3['p99_after_ms']}ms | SLA_viol={p3['sla_violated']} | reward={p3['reward']} (delta={delta_r:+.3f})")
    print(f"  Round 3 Greedy Gen: {repr(gen_txt)}")

all_results["qualitative_cases"] = cases_out

adapter_dir = os.path.join(OUT_DIR, "adapter")
model.save_pretrained(adapter_dir)
with open(RESULTS_PATH, "w") as f:
    json.dump(all_results, f, indent=2)

tar_path = "/content/storage_decision_lora.tar.gz"
subprocess.check_call(["tar", "-czf", tar_path, "-C", "/content", "storage_decision_lora"])
print(f"\nSaved LoRA adapter to {adapter_dir}")
print(f"Packed archive at {tar_path}")
print(subprocess.check_output(["ls", "-lh", adapter_dir, tar_path]).decode())

drive_root = "/content/drive/MyDrive"
if os.path.isdir(drive_root):
    drive_dst = os.path.join(drive_root, "storage_decision_lora")
    shutil.copytree(OUT_DIR, drive_dst, dirs_exist_ok=True)
    shutil.copy2(tar_path, os.path.join(drive_dst, "storage_decision_lora.tar.gz"))
    print("DRIVE_SYNC_OK:", drive_dst)
    print(subprocess.check_output(["ls", "-lh", drive_dst, os.path.join(drive_dst, "adapter")]).decode())
else:
    print("DRIVE_NOT_MOUNTED: skipping /content/drive copy (will upload via Drive API v3).")

torch.cuda.empty_cache()
