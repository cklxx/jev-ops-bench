from collections import Counter
import gc
import json
import os
import random
import time
import numpy as np
import torch

assert "model" in globals() and "jev_head" in globals() and "jev_forward" in globals(), "Run jev_stage1_model.py first!"

gc.collect()
torch.cuda.empty_cache()

OUT_DIR = "/content/storage_jev_rlcd"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "jev_experiment_results.json")

LETTERS = ["A", "B", "C", "D", "E", "F"]

INSIGHTS = [
    "hot_working_set_miss",
    "cold_tier_bloat",
    "compaction_storm",
    "dirty_buffer_pressure",
    "noisy_tenant_qos",
    "healthy_transient_noise",
]

ACTIONS = [
    "PROMOTE_HOT_TO_NVME",
    "DEMOTE_COLD_TO_HDD",
    "THROTTLE_COMPACTION_BG",
    "FLUSH_WRITE_BUFFER",
    "ISOLATE_NOISY_TENANT",
    "HOLD_OBSERVE",
]


class StorageClusterEnv:
    """Initial Production Regime A multi-tier storage simulator."""

    def __init__(self):
        self.regime = "A"
        self.sla_target_ms = 18.0
        self.waf_weight = 1.0

    def sample_state(self, rng: random.Random, scenario_idx: int) -> dict:
        s = {
            "regime": "A",
            "scenario_idx": scenario_idx,
            "nvme_util_pct": rng.uniform(45, 72),
            "nvme_hit_rate": rng.uniform(0.76, 0.91),
            "dirty_ratio_pct": rng.uniform(18, 40),
            "nvme_waf": rng.uniform(1.1, 1.7),
            "nvme_p99_ms": rng.uniform(2.5, 5.5),
            "ssd_iops_k": rng.uniform(22, 48),
            "ssd_qdepth": rng.uniform(8, 18),
            "compaction_backlog_gb": rng.uniform(12, 36),
            "ssd_p99_ms": rng.uniform(8.0, 13.5),
            "cold_data_pct": rng.uniform(12, 30),
            "hdd_bw_mbps": rng.uniform(90, 220),
            "cost_per_tb_usd": rng.uniform(32, 46),
            "rw_ratio": rng.uniform(0.45, 0.75),
            "zipf_skew": rng.uniform(0.65, 0.90),
            "top_tenant_iops_share": rng.uniform(0.18, 0.36),
            "hot_shift_rate": rng.uniform(0.05, 0.18),
            "delta_p99_ms": rng.uniform(-1.0, 3.0),
            "sla_target_ms": self.sla_target_ms,
        }

        if scenario_idx == 0:
            s["nvme_util_pct"] = rng.uniform(46, 70)
            s["nvme_hit_rate"] = rng.uniform(0.32, 0.58)
            s["hot_shift_rate"] = rng.uniform(0.42, 0.78)
            s["zipf_skew"] = rng.uniform(0.84, 0.97)
            s["ssd_iops_k"] = rng.uniform(55, 92)
            s["ssd_p99_ms"] = rng.uniform(19.5, 31.0)
            s["delta_p99_ms"] = rng.uniform(6.5, 14.0)
            s["cold_data_pct"] = rng.uniform(10, 26)
        elif scenario_idx == 1:
            s["nvme_util_pct"] = rng.uniform(84, 96)
            s["cold_data_pct"] = rng.uniform(44, 72)
            s["nvme_hit_rate"] = rng.uniform(0.48, 0.70)
            s["nvme_waf"] = rng.uniform(1.8, 2.7)
            s["cost_per_tb_usd"] = rng.uniform(58, 86)
            s["ssd_p99_ms"] = rng.uniform(17.0, 24.5)
            s["delta_p99_ms"] = rng.uniform(3.5, 9.5)
        elif scenario_idx == 2:
            s["compaction_backlog_gb"] = rng.uniform(78, 145)
            s["ssd_qdepth"] = rng.uniform(28, 56)
            s["nvme_waf"] = rng.uniform(2.0, 3.1)
            s["ssd_p99_ms"] = rng.uniform(21.0, 35.0)
            s["delta_p99_ms"] = rng.uniform(7.5, 16.0)
        elif scenario_idx == 3:
            s["dirty_ratio_pct"] = rng.uniform(73, 92)
            s["rw_ratio"] = rng.uniform(0.14, 0.34)
            s["nvme_p99_ms"] = rng.uniform(12.5, 22.0)
            s["ssd_p99_ms"] = rng.uniform(18.5, 32.0)
            s["delta_p99_ms"] = rng.uniform(6.0, 15.0)
        elif scenario_idx == 4:
            s["top_tenant_iops_share"] = rng.uniform(0.63, 0.86)
            s["ssd_iops_k"] = rng.uniform(68, 115)
            s["ssd_qdepth"] = rng.uniform(22, 42)
            s["ssd_p99_ms"] = rng.uniform(20.0, 34.0)
            s["delta_p99_ms"] = rng.uniform(8.0, 16.0)
        elif scenario_idx == 5:
            s["nvme_util_pct"] = rng.uniform(48, 72)
            s["nvme_hit_rate"] = rng.uniform(0.78, 0.93)
            s["dirty_ratio_pct"] = rng.uniform(15, 38)
            s["compaction_backlog_gb"] = rng.uniform(10, 34)
            s["top_tenant_iops_share"] = rng.uniform(0.16, 0.36)
            s["ssd_p99_ms"] = rng.uniform(9.0, 14.8)
            s["delta_p99_ms"] = rng.uniform(1.0, 4.2)

        for k, v in list(s.items()):
            if isinstance(v, float):
                s[k] = round(v, 2)
        return s

    def simulate(self, s: dict, action_idx: int) -> dict:
        action = ACTIONS[action_idx]
        p99 = s["ssd_p99_ms"]
        waf = s["nvme_waf"]
        cost = s["cost_per_tb_usd"]
        migration_gb = 0.0

        miss_sev = max(0.0, (0.74 - s["nvme_hit_rate"]) * 28.0) + max(0.0, (s["hot_shift_rate"] - 0.30) * 18.0)
        if s["nvme_util_pct"] > 78:
            miss_sev *= 0.35

        bloat_sev = max(0.0, (s["cold_data_pct"] - 38.0) * 0.42) + max(0.0, (s["nvme_util_pct"] - 80.0) * 0.55)
        comp_sev = max(0.0, (s["compaction_backlog_gb"] - 70.0) * 0.25) + max(0.0, (s["ssd_qdepth"] - 22.0) * 0.30)
        dirty_sev = max(0.0, (s["dirty_ratio_pct"] - 70.0) * 0.48) + max(0.0, (0.38 - s["rw_ratio"]) * 12.0)
        noisy_sev = max(0.0, (s["top_tenant_iops_share"] - 0.58) * 34.0) + (
            3.5 if (s["top_tenant_iops_share"] > 0.58 and s["delta_p99_ms"] > 6.5) else 0.0
        )

        if action == "PROMOTE_HOT_TO_NVME":
            migration_gb = 42.0
            waf += 0.35 + max(0.0, (s["nvme_util_pct"] - 72.0) * 0.06)
            if s["nvme_util_pct"] > 80.0 or s["cold_data_pct"] > 40.0:
                p99_after = p99 + 4.5 + 0.15 * max(0.0, s["nvme_util_pct"] - 74.0)
            else:
                p99_after = p99 - 0.85 * miss_sev + 1.4
                cost += 2.5
        elif action == "DEMOTE_COLD_TO_HDD":
            migration_gb = 38.0
            waf += 0.12
            p99_after = p99 - 0.85 * bloat_sev + (1.8 if bloat_sev < 2.0 else 0.0)
            cost = max(20.0, cost - 0.35 * s["cold_data_pct"])
        elif action == "THROTTLE_COMPACTION_BG":
            migration_gb = 0.0
            waf = max(1.0, waf - 0.45)
            p99_after = p99 - 0.90 * comp_sev + (2.4 if comp_sev < 2.5 else 0.2)
        elif action == "FLUSH_WRITE_BUFFER":
            migration_gb = 14.0
            waf += 0.18
            p99_after = p99 - 0.92 * dirty_sev + (2.5 if dirty_sev < 2.0 else 0.3)
        elif action == "ISOLATE_NOISY_TENANT":
            migration_gb = 0.0
            p99_after = p99 - 0.90 * noisy_sev + (2.6 if noisy_sev < 2.5 else 0.1)
        else:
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

    def generate_dataset(self, n_per_class: int, seed: int) -> list:
        rng = random.Random(seed)
        rows = []
        for cls_idx in range(len(INSIGHTS)):
            for _ in range(n_per_class):
                s = self.sample_state(rng, cls_idx)
                orc = self.oracle(s)
                rows.append({
                    "state": s,
                    "true_insight_idx": cls_idx,
                    "oracle_action_idx": orc["oracle_action_idx"],
                    "oracle_reward": orc["oracle_reward"],
                    "oracle_p99_ms": orc["oracle_p99_ms"],
                })
        rng.shuffle(rows)
        return rows


class StorageClusterEnvB:
    """
    Policy-divergent non-stationary Regime B simulator.
    ~44% of states mimic Regime A scenario signatures while shifted physics reverses the optimal action.
    """

    def __init__(self):
        self.regime = "B"
        self.sla_target_ms = 16.5
        self.waf_weight = 2.2

    def sample_state(self, rng: random.Random, bucket: str) -> tuple[dict, int]:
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

        if bucket == "std_A":
            s["nvme_util_pct"] = rng.uniform(42, 62)
            s["nvme_hit_rate"] = rng.uniform(0.32, 0.52)
            s["hot_shift_rate"] = rng.uniform(0.48, 0.78)
            s["zipf_skew"] = rng.uniform(0.86, 0.97)
            s["ssd_iops_k"] = rng.uniform(55, 88)
            s["ssd_p99_ms"] = rng.uniform(19.5, 30.0)
            s["delta_p99_ms"] = rng.uniform(6.5, 13.5)
            s["cold_data_pct"] = rng.uniform(10, 22)
            true_ins = 0
        elif bucket == "shift1_B":
            s["nvme_hit_rate"] = rng.uniform(0.36, 0.54)
            s["hot_shift_rate"] = rng.uniform(0.42, 0.72)
            s["zipf_skew"] = rng.uniform(0.82, 0.95)
            s["nvme_util_pct"] = rng.uniform(73, 84)
            s["nvme_waf"] = rng.uniform(2.3, 3.2)
            s["cold_data_pct"] = rng.uniform(36, 54)
            s["cost_per_tb_usd"] = rng.uniform(52, 74)
            s["ssd_p99_ms"] = rng.uniform(19.0, 27.5)
            s["delta_p99_ms"] = rng.uniform(6.0, 12.0)
            true_ins = 1
        elif bucket == "std_B":
            s["nvme_util_pct"] = rng.uniform(82, 95)
            s["cold_data_pct"] = rng.uniform(46, 70)
            s["nvme_hit_rate"] = rng.uniform(0.55, 0.70)
            s["nvme_waf"] = rng.uniform(2.2, 3.3)
            s["cost_per_tb_usd"] = rng.uniform(58, 86)
            s["ssd_p99_ms"] = rng.uniform(17.5, 24.5)
            s["delta_p99_ms"] = rng.uniform(4.0, 9.0)
            true_ins = 1
        elif bucket == "std_C":
            s["compaction_backlog_gb"] = rng.uniform(78, 135)
            s["ssd_qdepth"] = rng.uniform(28, 54)
            s["dirty_ratio_pct"] = rng.uniform(22, 40)
            s["nvme_waf"] = rng.uniform(2.0, 3.0)
            s["ssd_p99_ms"] = rng.uniform(21.0, 34.0)
            s["delta_p99_ms"] = rng.uniform(7.5, 15.0)
            true_ins = 2
        elif bucket == "shift2_D":
            s["compaction_backlog_gb"] = rng.uniform(78, 118)
            s["ssd_qdepth"] = rng.uniform(28, 44)
            s["dirty_ratio_pct"] = rng.uniform(52, 67)
            s["rw_ratio"] = rng.uniform(0.18, 0.36)
            s["nvme_p99_ms"] = rng.uniform(11.5, 19.5)
            s["ssd_p99_ms"] = rng.uniform(20.5, 32.0)
            s["delta_p99_ms"] = rng.uniform(7.5, 14.5)
            true_ins = 3
        elif bucket == "std_D":
            s["dirty_ratio_pct"] = rng.uniform(56, 86)
            s["rw_ratio"] = rng.uniform(0.14, 0.32)
            s["nvme_p99_ms"] = rng.uniform(12.5, 21.0)
            s["ssd_p99_ms"] = rng.uniform(19.0, 31.0)
            s["delta_p99_ms"] = rng.uniform(6.5, 14.0)
            true_ins = 3
        elif bucket == "shift3_E":
            s["nvme_hit_rate"] = rng.uniform(0.40, 0.56)
            s["hot_shift_rate"] = rng.uniform(0.38, 0.60)
            s["zipf_skew"] = rng.uniform(0.80, 0.93)
            s["top_tenant_iops_share"] = rng.uniform(0.46, 0.60)
            s["ssd_iops_k"] = rng.uniform(72, 110)
            s["ssd_qdepth"] = rng.uniform(24, 40)
            s["ssd_p99_ms"] = rng.uniform(20.5, 32.5)
            s["delta_p99_ms"] = rng.uniform(8.0, 15.0)
            true_ins = 4
        elif bucket == "std_E":
            s["top_tenant_iops_share"] = rng.uniform(0.62, 0.85)
            s["ssd_iops_k"] = rng.uniform(70, 115)
            s["ssd_qdepth"] = rng.uniform(24, 42)
            s["ssd_p99_ms"] = rng.uniform(20.0, 33.0)
            s["delta_p99_ms"] = rng.uniform(8.0, 15.5)
            true_ins = 4
        else:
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

        miss_sev = max(0.0, (0.72 - s["nvme_hit_rate"]) * 28.0) + max(0.0, (s["hot_shift_rate"] - 0.30) * 18.0)
        if saturated_nvme or noisy_active:
            miss_sev *= 0.15

        bloat_sev = max(0.0, (s["cold_data_pct"] - 32.0) * 0.45) + max(0.0, (s["nvme_util_pct"] - 68.0) * 0.65)
        if saturated_nvme and s["nvme_hit_rate"] < 0.60:
            bloat_sev += (0.62 - s["nvme_hit_rate"]) * 18.0

        comp_sev = max(0.0, (s["compaction_backlog_gb"] - 60.0) * 0.25) + max(0.0, (s["ssd_qdepth"] - 22.0) * 0.28)
        if dirty_active:
            comp_sev *= 0.35

        dirty_sev = max(0.0, (s["dirty_ratio_pct"] - 46.0) * 0.58) + max(0.0, (0.40 - s["rw_ratio"]) * 14.0)
        if dirty_active and s["compaction_backlog_gb"] >= 70.0:
            dirty_sev += 6.5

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
        else:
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


def rule_policy(s: dict) -> tuple[int, int]:
    if s["dirty_ratio_pct"] >= 70.0:
        return 3, 3
    if s["top_tenant_iops_share"] >= 0.58 and s["delta_p99_ms"] >= 5.0:
        return 4, 4
    if s["nvme_util_pct"] >= 82.0 and s["cold_data_pct"] >= 40.0:
        return 1, 1
    if s["nvme_hit_rate"] <= 0.72 and s["hot_shift_rate"] >= 0.25:
        return 0, 0
    if s["compaction_backlog_gb"] >= 72.0 and s["ssd_qdepth"] >= 26.0:
        return 2, 2
    if s["ssd_p99_ms"] <= 16.0:
        return 5, 5
    return 5, 5


env_A = StorageClusterEnv()
env_B = StorageClusterEnvB()

train_A = env_A.generate_dataset(n_per_class=16, seed=101)
test_A = env_A.generate_dataset(n_per_class=8, seed=202)
online_B = [env_B.generate_dataset(seed=800 + r) for r in range(3)]
test_B = env_B.generate_dataset(seed=999)

for name, ds in [("train_A", train_A), ("test_A", test_A), ("test_B", test_B)]:
    match_cnt = sum(1 for r in ds if r["true_insight_idx"] == r["oracle_action_idx"])
    print(f"{name}: N={len(ds)} | oracle==true_ins: {match_cnt}/{len(ds)}")
shifted_cnt = sum(1 for r in test_B if r["state"]["_bucket"].startswith("shift"))
print(f"test_B shifted={shifted_cnt}/{len(test_B)} | actions={dict(sorted(Counter(r['oracle_action_idx'] for r in test_B).items()))}")


LEGEND_BLOCK = (
    "RootCauses: [A] hot_working_set_miss | [B] cold_tier_bloat | [C] compaction_storm | "
    "[D] dirty_buffer_pressure | [E] noisy_tenant_qos | [F] healthy_transient_noise\n"
    "Actions: [A] PROMOTE_HOT_TO_NVME | [B] DEMOTE_COLD_TO_HDD | [C] THROTTLE_COMPACTION_BG | "
    "[D] FLUSH_WRITE_BUFFER | [E] ISOLATE_NOISY_TENANT | [F] HOLD_OBSERVE\n"
)


def format_telemetry(s: dict) -> str:
    return (
        "### Storage Telemetry\n"
        f"NVMe: util={s['nvme_util_pct']:.0f}% hit={s['nvme_hit_rate']:.2f} dirty={s['dirty_ratio_pct']:.0f}% "
        f"waf={s['nvme_waf']:.1f} p99={s['nvme_p99_ms']:.1f}ms | "
        f"SSD: iops={s['ssd_iops_k']:.0f}k qd={s['ssd_qdepth']:.0f} comp={s['compaction_backlog_gb']:.0f}GB "
        f"p99={s['ssd_p99_ms']:.1f}ms | "
        f"HDD: cold={s['cold_data_pct']:.0f}% bw={s['hdd_bw_mbps']:.0f}MB/s cost=${s['cost_per_tb_usd']:.0f}/TB | "
        f"Workload: rw={s['rw_ratio']:.2f} zipf={s['zipf_skew']:.2f} top_tenant={s['top_tenant_iops_share']:.2f} "
        f"hot_shift={s['hot_shift_rate']:.2f} dp99={s['delta_p99_ms']:+.1f}ms sla={s['sla_target_ms']:.1f}ms\n"
    )


def build_jev_prompt(s: dict) -> str:
    return format_telemetry(s) + "### Jev Decision State\n"


def compute_ece(probs: np.ndarray, pred_idx: np.ndarray, oracle_idx: np.ndarray, n_bins: int = 10) -> float:
    confs = probs.max(axis=1)
    correct = (pred_idx == oracle_idx).astype(np.float64)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        mask = (confs >= lo) & (confs <= hi if b == n_bins - 1 else confs < hi)
        if mask.any():
            ece += (mask.sum() / len(confs)) * abs(correct[mask].mean() - confs[mask].mean())
    return round(float(ece), 4)


def compute_multiclass_brier(probs: np.ndarray, targets: np.ndarray) -> float:
    onehot = np.zeros_like(probs, dtype=np.float64)
    onehot[np.arange(len(targets)), targets] = 1.0
    return round(float(((probs.astype(np.float64) - onehot) ** 2).sum(axis=1).mean()), 4)


def compute_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float | None:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_score = np.asarray(y_score, dtype=np.float64)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    n = len(sorted_scores)
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    auc = (ranks[y_true == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def summarize_jev_predictions(
    dataset: list,
    env,
    ins_probs: np.ndarray,
    act_probs: np.ndarray,
    risk_probs: np.ndarray | None,
    latency_ms_per_state: float | None,
):
    pred_insights = ins_probs.argmax(axis=1)
    pred_actions = act_probs.argmax(axis=1)
    oracle_actions = np.array([r["oracle_action_idx"] for r in dataset])
    true_insights = np.array([r["true_insight_idx"] for r in dataset])

    rewards, regrets, sla_viols, p99_list = [], [], [], []
    all_risk_targets, all_risk_preds = [], []
    pred_risk_targets, pred_risk_preds = [], []
    per_sample = []

    for i, r in enumerate(dataset):
        sim = env.simulate(r["state"], int(pred_actions[i]))
        regret = r["oracle_reward"] - sim["reward"]
        rewards.append(sim["reward"])
        regrets.append(regret)
        sla_viols.append(1.0 if sim["sla_violated"] else 0.0)
        p99_list.append(sim["p99_after_ms"])

        p_risk_pred = float(risk_probs[i, int(pred_actions[i])]) if risk_probs is not None else (1.0 if sim["sla_violated"] else 0.0)
        pred_risk_targets.append(1.0 if sim["sla_violated"] else 0.0)
        pred_risk_preds.append(p_risk_pred)

        if risk_probs is not None:
            for ak in range(len(ACTIONS)):
                sim_ak = env.simulate(r["state"], ak)
                all_risk_targets.append(1.0 if sim_ak["sla_violated"] else 0.0)
                all_risk_preds.append(float(risk_probs[i, ak]))

        per_sample.append({
            "idx": i,
            "bucket": r["state"].get("_bucket", f"cls_{r['true_insight_idx']}"),
            "true_insight": INSIGHTS[r["true_insight_idx"]],
            "pred_insight": INSIGHTS[int(pred_insights[i])],
            "pred_insight_prob": round(float(ins_probs[i, int(pred_insights[i])]), 4),
            "oracle_action": ACTIONS[r["oracle_action_idx"]],
            "pred_action": ACTIONS[int(pred_actions[i])],
            "pred_action_prob": round(float(act_probs[i, int(pred_actions[i])]), 4),
            "pred_sla_risk": round(p_risk_pred, 4),
            "reward": sim["reward"],
            "oracle_reward": r["oracle_reward"],
            "regret": round(regret, 3),
            "p99_after_ms": sim["p99_after_ms"],
            "oracle_p99_ms": r["oracle_p99_ms"],
            "sla_violated": sim["sla_violated"],
        })

    sla_arr = np.array(sla_viols, dtype=np.float64)
    max_confs = act_probs.max(axis=1)
    gating_table = []
    for tau in [0.60, 0.70, 0.80, 0.85, 0.90]:
        mask = max_confs >= tau
        cov = round(float(mask.mean() * 100.0), 2)
        if mask.any():
            g_acc = round(float((pred_actions[mask] == oracle_actions[mask]).mean() * 100.0), 2)
            g_sla = round(float(sla_arr[mask].mean() * 100.0), 2)
            g_conf = round(float(max_confs[mask].mean()), 4)
        else:
            g_acc, g_sla, g_conf = None, None, None
        gating_table.append({
            "tau": tau,
            "n_accepted": int(mask.sum()),
            "coverage": cov,
            "gated_action_acc": g_acc,
            "gated_sla_viol": g_sla,
            "mean_conf": g_conf,
        })

    pred_r_t = np.array(pred_risk_targets, dtype=np.float64)
    pred_r_p = np.array(pred_risk_preds, dtype=np.float64)
    risk_brier = round(float(((pred_r_p - pred_r_t) ** 2).mean()), 4)

    if risk_probs is not None:
        all_r_t = np.array(all_risk_targets, dtype=np.float64)
        all_r_p = np.array(all_risk_preds, dtype=np.float64)
        risk_brier_all = round(float(((all_r_p - all_r_t) ** 2).mean()), 4)
        risk_auroc = compute_auroc(all_r_t, all_r_p)
    else:
        risk_brier_all = None
        risk_auroc = None

    metrics = {
        "insight_acc": round(float((pred_insights == true_insights).mean() * 100), 2),
        "action_acc": round(float((pred_actions == oracle_actions).mean() * 100), 2),
        "mean_reward": round(float(np.mean(rewards)), 3),
        "mean_regret": round(float(np.mean(regrets)), 3),
        "mean_p99_ms": round(float(np.mean(p99_list)), 2),
        "sla_viol_rate": round(float(np.mean(sla_viols) * 100), 2),
        "ece": compute_ece(act_probs, pred_actions, oracle_actions),
        "brier_action": compute_multiclass_brier(act_probs, oracle_actions),
        "brier_insight": compute_multiclass_brier(ins_probs, true_insights),
        "risk_brier": risk_brier,
        "risk_brier_all": risk_brier_all,
        "risk_auroc": risk_auroc,
        "latency_ms_per_state": round(float(latency_ms_per_state), 2) if latency_ms_per_state is not None else None,
        "selective_gating": gating_table,
    }
    return metrics, per_sample


def evaluate_rule_policy(dataset: list, env):
    ins_probs = np.zeros((len(dataset), 6), dtype=np.float32)
    act_probs = np.zeros((len(dataset), 6), dtype=np.float32)
    for i, r in enumerate(dataset):
        ins_i, act_i = rule_policy(r["state"])
        ins_probs[i, ins_i] = 1.0
        act_probs[i, act_i] = 1.0
    return summarize_jev_predictions(dataset, env, ins_probs, act_probs, risk_probs=None, latency_ms_per_state=None)


@torch.no_grad()
def evaluate_jev(dataset: list, env, batch_size: int = 8):
    model.eval()
    jev_head.eval()
    prompts = [build_jev_prompt(r["state"]) for r in dataset]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    _, _, _, ins_p_t, act_p_t, risk_p_t = jev_forward(prompts, batch_size=batch_size)
    torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    lat_per_state = elapsed_ms / max(len(dataset), 1)
    ins_probs = ins_p_t.cpu().numpy()
    act_probs = act_p_t.cpu().numpy()
    risk_probs = risk_p_t.cpu().numpy()
    del ins_p_t, act_p_t, risk_p_t
    torch.cuda.empty_cache()
    return summarize_jev_predictions(dataset, env, ins_probs, act_probs, risk_probs=risk_probs, latency_ms_per_state=lat_per_state)


jev_results = {
    "meta": {
        "model": "thinkingmachines/Inkling-2-Mini-Base",
        "method": "Jev Single-Forward Multi-Head + RLCD (Brier Proper Scoring)",
        "lora_r": 16,
        "hidden_dim": int(hidden_dim),
        "gpu": torch.cuda.get_device_name(0),
        "quant_mode": JEV_QUANT_MODE,
        "micro_bs": int(JEV_MICRO_BS),
        "eval_bs": int(JEV_EVAL_BS),
    },
    "runs": {},
}

print("\n=== Evaluating Rule Heuristic ===")
m_rule_A, _ = evaluate_rule_policy(test_A, env_A)
m_rule_B, _ = evaluate_rule_policy(test_B, env_B)
jev_results["runs"]["Rule Heuristic"] = {"A": m_rule_A, "B": m_rule_B}
print("Rule Heuristic | Regime A:", {k: v for k, v in m_rule_A.items() if k != "selective_gating"}, flush=True)
print("Rule Heuristic | Regime B:", {k: v for k, v in m_rule_B.items() if k != "selective_gating"}, flush=True)

print("\n=== Evaluating Untrained Jev Head (Zero-shot Sanity Check) ===")
m_zs_A, _ = evaluate_jev(test_A, env_A, batch_size=JEV_EVAL_BS)
m_zs_B, _ = evaluate_jev(test_B, env_B, batch_size=JEV_EVAL_BS)
jev_results["runs"]["Untrained Jev Head"] = {"A": m_zs_A, "B": m_zs_B}
print("Untrained Jev | Regime A:", {k: v for k, v in m_zs_A.items() if k != "selective_gating"}, flush=True)
print("Untrained Jev | Regime B:", {k: v for k, v in m_zs_B.items() if k != "selective_gating"}, flush=True)

with open(RESULTS_PATH, "w") as f:
    json.dump(jev_results, f, indent=2)
gc.collect()
torch.cuda.empty_cache()
print("Saved Jev Stage 2 checkpoint to", RESULTS_PATH)
