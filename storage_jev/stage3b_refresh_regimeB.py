import gc
import json
import os
import random
import time
import numpy as np
import torch

assert "model" in globals() and "all_results" in globals() and "env_A" in globals(), "Run stages 2 & 3 first!"

r0_backup_dir = os.path.join(OUT_DIR, "round0_adapter")
model.save_pretrained(r0_backup_dir)
print("Saved Round 0 adapter backup to", r0_backup_dir, flush=True)


class StorageClusterEnvB:
    """
    Policy-divergent non-stationary Regime B simulator.
    ~45% of states mimic Regime A scenario signatures (hot_working_set_miss or compaction_storm)
    while shifted cluster physics reverses the optimal action!
    """

    def __init__(self):
        self.regime = "B"
        self.sla_target_ms = 16.5
        self.waf_weight = 2.2

    def sample_state(self, rng: random.Random, bucket: str) -> tuple[dict, int]:
        """Returns (state_dict, true_bottleneck_idx) where bucket controls standard vs shifted cases."""
        s = {
            "regime": "B",
            "nvme_util_pct": rng.uniform(44, 65),
            "nvme_hit_rate": rng.uniform(0.76, 0.91),
            "dirty_ratio_pct": rng.uniform(18, 36),
            "nvme_waf": rng.uniform(1.1, 1.6),
            "nvme_p99_ms": rng.uniform(2.5, 5.2),
            "ssd_iops_k": rng.uniform(24, 46),
            "ssd_qdepth": rng.uniform(8, 17),
            "compaction_backlog_gb": rng.uniform(12, 34),
            "ssd_p99_ms": rng.uniform(8.5, 13.5),
            "cold_data_pct": rng.uniform(12, 26),
            "hdd_bw_mbps": rng.uniform(95, 220),
            "cost_per_tb_usd": rng.uniform(32, 46),
            "rw_ratio": rng.uniform(0.45, 0.72),
            "zipf_skew": rng.uniform(0.66, 0.88),
            "top_tenant_iops_share": rng.uniform(0.18, 0.34),
            "hot_shift_rate": rng.uniform(0.06, 0.18),
            "delta_p99_ms": rng.uniform(-0.5, 3.0),
            "sla_target_ms": self.sla_target_ms,
        }

        if bucket == "std_A":  # Clean hot miss without saturation/noisy tenant -> PROMOTE_HOT_TO_NVME (0)
            s["nvme_util_pct"] = rng.uniform(42, 62)
            s["nvme_hit_rate"] = rng.uniform(0.32, 0.52)
            s["hot_shift_rate"] = rng.uniform(0.48, 0.78)
            s["zipf_skew"] = rng.uniform(0.86, 0.97)
            s["ssd_iops_k"] = rng.uniform(55, 88)
            s["ssd_p99_ms"] = rng.uniform(19.5, 30.0)
            s["delta_p99_ms"] = rng.uniform(6.5, 13.5)
            s["cold_data_pct"] = rng.uniform(10, 22)
            true_ins = 0

        elif bucket == "shift1_B":  # Looks like hot_miss (low hit, high hot_shift), BUT NVMe saturated + high WAF + cold bloat -> DEMOTE_COLD_TO_HDD (1)
            s["nvme_hit_rate"] = rng.uniform(0.36, 0.54)
            s["hot_shift_rate"] = rng.uniform(0.42, 0.72)
            s["zipf_skew"] = rng.uniform(0.82, 0.95)
            s["nvme_util_pct"] = rng.uniform(73, 84)   # Below Regime A's 84-96 cold bloat band, yet above Regime B saturation
            s["nvme_waf"] = rng.uniform(2.3, 3.2)
            s["cold_data_pct"] = rng.uniform(36, 54)
            s["cost_per_tb_usd"] = rng.uniform(52, 74)
            s["ssd_p99_ms"] = rng.uniform(19.0, 27.5)
            s["delta_p99_ms"] = rng.uniform(6.0, 12.0)
            true_ins = 1

        elif bucket == "std_B":  # Standard cold tier bloat -> DEMOTE_COLD_TO_HDD (1)
            s["nvme_util_pct"] = rng.uniform(82, 95)
            s["cold_data_pct"] = rng.uniform(46, 70)
            s["nvme_hit_rate"] = rng.uniform(0.55, 0.70)
            s["nvme_waf"] = rng.uniform(2.2, 3.3)
            s["cost_per_tb_usd"] = rng.uniform(58, 86)
            s["ssd_p99_ms"] = rng.uniform(17.5, 24.5)
            s["delta_p99_ms"] = rng.uniform(4.0, 9.0)
            true_ins = 1

        elif bucket == "std_C":  # Compaction storm with low dirty ratio -> THROTTLE_COMPACTION_BG (2)
            s["compaction_backlog_gb"] = rng.uniform(78, 135)
            s["ssd_qdepth"] = rng.uniform(28, 54)
            s["dirty_ratio_pct"] = rng.uniform(22, 40)
            s["nvme_waf"] = rng.uniform(2.0, 3.0)
            s["ssd_p99_ms"] = rng.uniform(21.0, 34.0)
            s["delta_p99_ms"] = rng.uniform(7.5, 15.0)
            true_ins = 2

        elif bucket == "shift2_D":  # Looks like compaction storm (comp 78-118, qd 28-44), BUT dirty_ratio 52-67% (below RegA 70%) stalls write buffer -> FLUSH_WRITE_BUFFER (3)
            s["compaction_backlog_gb"] = rng.uniform(78, 118)
            s["ssd_qdepth"] = rng.uniform(28, 44)
            s["dirty_ratio_pct"] = rng.uniform(52, 67)
            s["rw_ratio"] = rng.uniform(0.18, 0.36)
            s["nvme_p99_ms"] = rng.uniform(11.5, 19.5)
            s["ssd_p99_ms"] = rng.uniform(20.5, 32.0)
            s["delta_p99_ms"] = rng.uniform(7.5, 14.5)
            true_ins = 3

        elif bucket == "std_D":  # Dirty buffer pressure -> FLUSH_WRITE_BUFFER (3)
            s["dirty_ratio_pct"] = rng.uniform(56, 86)
            s["rw_ratio"] = rng.uniform(0.14, 0.32)
            s["nvme_p99_ms"] = rng.uniform(12.5, 21.0)
            s["ssd_p99_ms"] = rng.uniform(19.0, 31.0)
            s["delta_p99_ms"] = rng.uniform(6.5, 14.0)
            true_ins = 3

        elif bucket == "shift3_E":  # Looks like hot miss (hit 0.40-0.56, hot_shift 0.38-0.60), BUT top_tenant 0.46-0.60 (below RegA 0.63) causes QoS starvation -> ISOLATE_NOISY_TENANT (4)
            s["nvme_hit_rate"] = rng.uniform(0.40, 0.56)
            s["hot_shift_rate"] = rng.uniform(0.38, 0.60)
            s["zipf_skew"] = rng.uniform(0.80, 0.93)
            s["top_tenant_iops_share"] = rng.uniform(0.46, 0.60)
            s["ssd_iops_k"] = rng.uniform(72, 110)
            s["ssd_qdepth"] = rng.uniform(24, 40)
            s["ssd_p99_ms"] = rng.uniform(20.5, 32.5)
            s["delta_p99_ms"] = rng.uniform(8.0, 15.0)
            true_ins = 4

        elif bucket == "std_E":  # Clear noisy tenant -> ISOLATE_NOISY_TENANT (4)
            s["top_tenant_iops_share"] = rng.uniform(0.62, 0.85)
            s["ssd_iops_k"] = rng.uniform(70, 115)
            s["ssd_qdepth"] = rng.uniform(24, 42)
            s["ssd_p99_ms"] = rng.uniform(20.0, 33.0)
            s["delta_p99_ms"] = rng.uniform(8.0, 15.5)
            true_ins = 4

        else:  # std_F: healthy_transient_noise -> HOLD_OBSERVE (5)
            s["nvme_util_pct"] = rng.uniform(46, 68)
            s["nvme_hit_rate"] = rng.uniform(0.78, 0.93)
            s["dirty_ratio_pct"] = rng.uniform(16, 36)
            s["compaction_backlog_gb"] = rng.uniform(10, 32)
            s["top_tenant_iops_share"] = rng.uniform(0.16, 0.34)
            s["ssd_p99_ms"] = rng.uniform(9.0, 14.5)
            s["delta_p99_ms"] = rng.uniform(1.0, 4.0)
            true_ins = 5

        s["_bucket"] = bucket
        for k, v in list(s.items()):
            if isinstance(v, float):
                s[k] = round(v, 2)
        return s, true_ins

    def simulate(self, s: dict, action_idx: int) -> dict:
        action = ACTIONS[action_idx]
        p99 = s["ssd_p99_ms"]
        waf = s["nvme_waf"]
        cost = s["cost_per_tb_usd"]
        migration_gb = 0.0

        saturated_nvme = (s["nvme_util_pct"] >= 71.0 and s["cold_data_pct"] >= 33.0)
        noisy_active = (s["top_tenant_iops_share"] >= 0.44 and s["delta_p99_ms"] >= 7.0)
        dirty_active = (s["dirty_ratio_pct"] >= 48.0)

        # Bottleneck severities under shifted Regime B physics
        miss_sev = max(0.0, (0.72 - s["nvme_hit_rate"]) * 28.0) + max(0.0, (s["hot_shift_rate"] - 0.30) * 18.0)
        if saturated_nvme or noisy_active:
            miss_sev *= 0.15  # Promotion doesn't fix saturated cache or noisy-tenant QoS starvation

        bloat_sev = max(0.0, (s["cold_data_pct"] - 32.0) * 0.45) + max(0.0, (s["nvme_util_pct"] - 68.0) * 0.65)
        if saturated_nvme and s["nvme_hit_rate"] < 0.60:
            bloat_sev += (0.62 - s["nvme_hit_rate"]) * 18.0  # Demoting cold blocks restores hot cache hit rate

        comp_sev = max(0.0, (s["compaction_backlog_gb"] - 60.0) * 0.25) + max(0.0, (s["ssd_qdepth"] - 22.0) * 0.28)
        if dirty_active:
            comp_sev *= 0.35  # Compaction throttling alone cannot clear dirty write stall

        dirty_sev = max(0.0, (s["dirty_ratio_pct"] - 46.0) * 0.58) + max(0.0, (0.40 - s["rw_ratio"]) * 14.0)
        if dirty_active and s["compaction_backlog_gb"] >= 70.0:
            dirty_sev += 6.5  # Coupled dirty-buffer stall dominates compaction queue in Regime B

        noisy_sev = max(0.0, (s["top_tenant_iops_share"] - 0.41) * 38.0) + (4.5 if noisy_active else 0.0)

        if action == "PROMOTE_HOT_TO_NVME":
            migration_gb = 44.0
            waf += 0.40 + max(0.0, (s["nvme_util_pct"] - 68.0) * 0.09)
            if saturated_nvme or noisy_active:
                p99_after = p99 + 5.2 + 0.18 * max(0.0, s["nvme_util_pct"] - 70.0)
            else:
                p99_after = p99 - 0.85 * miss_sev + 1.4
                cost += 2.5
        elif action == "DEMOTE_COLD_TO_HDD":
            migration_gb = 36.0
            waf += 0.10
            p99_after = p99 - 0.85 * bloat_sev + (2.0 if bloat_sev < 2.0 else 0.0)
            cost = max(20.0, cost - 0.35 * s["cold_data_pct"])
        elif action == "THROTTLE_COMPACTION_BG":
            migration_gb = 0.0
            waf = max(1.0, waf - 0.45)
            p99_after = p99 - 0.90 * comp_sev + (2.4 if comp_sev < 2.5 else 0.2)
        elif action == "FLUSH_WRITE_BUFFER":
            migration_gb = 12.0
            waf += 0.16
            p99_after = p99 - 0.92 * dirty_sev + (2.4 if dirty_sev < 2.0 else 0.2)
        elif action == "ISOLATE_NOISY_TENANT":
            migration_gb = 0.0
            p99_after = p99 - 0.92 * noisy_sev + (2.6 if noisy_sev < 2.5 else 0.1)
        else:  # HOLD_OBSERVE
            migration_gb = 0.0
            p99_after = p99

        p99_after = max(3.5, round(p99_after, 2))
        sla_viol = p99_after > self.sla_target_ms

        lat_pen = 0.28 * max(0.0, p99_after - 8.0)
        sla_pen = 5.2 + 0.45 * (p99_after - self.sla_target_ms) if sla_viol else 0.0
        waf_pen = self.waf_weight * max(0.0, waf - 1.5) * 1.15
        cost_pen = 0.03 * max(0.0, cost - 35.0)
        mig_pen = 0.015 * migration_gb
        healthy_bonus = 0.8 if (action == "HOLD_OBSERVE" and not sla_viol and p99_after < self.sla_target_ms - 1.0) else 0.0
        reward = round(4.0 - lat_pen - sla_pen - waf_pen - cost_pen - mig_pen + healthy_bonus, 3)

        return {
            "action": action,
            "action_idx": action_idx,
            "p99_after_ms": p99_after,
            "waf_after": round(waf, 2),
            "cost_after": round(cost, 2),
            "sla_violated": sla_viol,
            "reward": reward,
        }

    def oracle(self, s: dict) -> dict:
        outcomes = [self.simulate(s, a) for a in range(len(ACTIONS))]
        best = max(outcomes, key=lambda o: o["reward"])
        return {
            "oracle_action_idx": best["action_idx"],
            "oracle_reward": best["reward"],
            "oracle_p99_ms": best["p99_after_ms"],
        }

    def generate_dataset(self, seed: int) -> list:
        rng = random.Random(seed)
        # 48 samples total: 21 shifted (~44%) + 27 standard (~56%) balanced across A..F
        buckets = (
            ["std_A"] * 6
            + ["shift1_B"] * 7
            + ["std_B"] * 3
            + ["std_C"] * 7
            + ["shift2_D"] * 7
            + ["std_D"] * 3
            + ["shift3_E"] * 7
            + ["std_E"] * 2
            + ["std_F"] * 6
        )
        assert len(buckets) == 48
        rows = []
        for b in buckets:
            s, true_ins = self.sample_state(rng, b)
            orc = self.oracle(s)
            rows.append({
                "state": s,
                "true_insight_idx": true_ins,
                "oracle_action_idx": orc["oracle_action_idx"],
                "oracle_reward": orc["oracle_reward"],
                "oracle_p99_ms": orc["oracle_p99_ms"],
            })
        rng.shuffle(rows)
        return rows


env_B = StorageClusterEnvB()
online_B = [env_B.generate_dataset(seed=800 + r) for r in range(3)]  # 3 rounds x 48 = 144
test_B = env_B.generate_dataset(seed=999)                            # 48 samples

# Verify oracle alignment & action balance on new Regime B
from collections import Counter
orc_counts = Counter(r["oracle_action_idx"] for r in test_B)
shifted_cnt = sum(1 for r in test_B if r["state"]["_bucket"].startswith("shift"))
match_cnt = sum(1 for r in test_B if r["true_insight_idx"] == r["oracle_action_idx"])
print(f"New test_B: N={len(test_B)} | shifted={shifted_cnt}/{len(test_B)} | oracle==true_ins={match_cnt}/{len(test_B)} | action_counts={dict(sorted(orc_counts.items()))}", flush=True)
assert match_cnt >= 46, f"Expected clean physics consistency, got {match_cnt}/48"

print("\n=== Re-evaluating Baselines + Round 0 on Policy-Divergent Regime B ===", flush=True)
m_rule_B, _ = evaluate_rule_policy(test_B, env_B)
all_results["runs"]["Rule Heuristic"]["B"] = m_rule_B
print("Rule Heuristic | New Regime B:", m_rule_B, flush=True)

with model.disable_adapter():
    m_base_B, _ = evaluate_model_policy(model, test_B, env_B, few_shot=True, batch_size=8)
all_results["runs"]["Base (2-shot)"]["B"] = m_base_B
print("Base (2-shot) | New Regime B:", m_base_B, flush=True)

m_r0_B, round0_preds_B = evaluate_model_policy(model, test_B, env_B, few_shot=False, batch_size=8)
all_results["runs"]["Round 0 (LoRA SFT)"]["B"] = m_r0_B
all_results["round0_preds_B"] = round0_preds_B
print("Round 0 (LoRA SFT) | New Regime B:", m_r0_B, flush=True)

# Clear any prior replay state before Rounds 1-3
replay_B = []
ema_b = None
for rk in ["Round 1 (Self-Evolve)", "Round 2 (Self-Evolve)", "Round 3 (Self-Evolve)"]:
    all_results["runs"].pop(rk, None)

with open(RESULTS_PATH, "w") as f:
    json.dump(all_results, f, indent=2)
gc.collect()
torch.cuda.empty_cache()
print("Saved refreshed Regime B baseline checkpoint to", RESULTS_PATH, flush=True)
