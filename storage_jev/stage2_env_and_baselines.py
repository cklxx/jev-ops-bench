from collections import Counter
import gc
import json
import os
import random
import time
import numpy as np
import torch
import torch.nn.functional as F

assert "model" in globals() and "tokenizer" in globals(), "Run stage1_load_probe.py first!"

gc.collect()
torch.cuda.empty_cache()

tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

OUT_DIR = "/content/storage_decision_lora"
os.makedirs(OUT_DIR, exist_ok=True)
RESULTS_PATH = os.path.join(OUT_DIR, "experiment_results.json")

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

LETTER_IDS = []
for ch in LETTERS:
    ids_ch = tokenizer.encode(ch, add_special_tokens=False)
    ids_pref = tokenizer.encode("RootCause: [", add_special_tokens=False)
    ids_comb = tokenizer.encode("RootCause: [" + ch, add_special_tokens=False)
    assert len(ids_ch) == 1, f"Expected single token for {ch}, got {ids_ch}"
    assert ids_comb == ids_pref + ids_ch, f"BPE merge detected for [{ch}: {ids_comb} vs {ids_pref}+{ids_ch}"
    LETTER_IDS.append(ids_ch[0])
LETTER_IDS_T = torch.tensor(LETTER_IDS, device="cuda:0", dtype=torch.long)
print("Verified single-token action/insight IDs (A..F):", LETTER_IDS)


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

FEWSHOT_PREFIX = (
    "### Storage Telemetry\n"
    "NVMe: util=55% hit=0.41 dirty=26% waf=1.3 p99=3.8ms | SSD: iops=74k qd=14 comp=24GB p99=24.2ms | "
    "HDD: cold=16% bw=150MB/s cost=$38/TB | Workload: rw=0.61 zipf=0.91 top_tenant=0.25 hot_shift=0.60 dp99=+9.8ms sla=18.0ms\n"
    "### Data Insight\n"
    "RootCause: [A] hot_working_set_miss\n"
    "### Decision\n"
    "Action: [A] PROMOTE_HOT_TO_NVME\n\n"
    "### Storage Telemetry\n"
    "NVMe: util=60% hit=0.84 dirty=78% waf=1.4 p99=16.2ms | SSD: iops=39k qd=16 comp=28GB p99=25.6ms | "
    "HDD: cold=19% bw=140MB/s cost=$36/TB | Workload: rw=0.22 zipf=0.76 top_tenant=0.28 hot_shift=0.11 dp99=+10.4ms sla=18.0ms\n"
    "### Data Insight\n"
    "RootCause: [D] dirty_buffer_pressure\n"
    "### Decision\n"
    "Action: [D] FLUSH_WRITE_BUFFER\n\n"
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


def build_insight_prompt(s: dict, few_shot: bool = False) -> str:
    prefix = LEGEND_BLOCK + (FEWSHOT_PREFIX if few_shot else "")
    return prefix + format_telemetry(s) + "### Data Insight\nRootCause: ["


def build_decision_prompt(s: dict, pred_insight_idx: int, few_shot: bool = False) -> str:
    prefix = LEGEND_BLOCK + (FEWSHOT_PREFIX if few_shot else "")
    rc_letter = LETTERS[pred_insight_idx]
    rc_name = INSIGHTS[pred_insight_idx]
    return (
        prefix
        + format_telemetry(s)
        + f"### Data Insight\nRootCause: [{rc_letter}] {rc_name}\n### Decision\nAction: ["
    )


def build_sft_completion(insight_idx: int, action_idx: int) -> str:
    return (
        f"{LETTERS[insight_idx]}] {INSIGHTS[insight_idx]}\n"
        f"### Decision\nAction: [{LETTERS[action_idx]}] {ACTIONS[action_idx]}"
    )


@torch.no_grad()
def score_6class_batched(mdl, prompts: list[str], batch_size: int = 8):
    mdl.eval()
    all_probs, all_logits = [], []
    for i in range(0, len(prompts), batch_size):
        batch = prompts[i : i + batch_size]
        enc = tokenizer(batch, return_tensors="pt", padding=True).to("cuda:0")
        seq_len = int(enc["input_ids"].shape[1])
        last_pos = enc["attention_mask"].sum(dim=1) - 1
        kept_k = int(seq_len - int(last_pos.min().item()))
        out = mdl(**enc, logits_to_keep=kept_k)
        rel_pos = last_pos - (seq_len - kept_k)
        row_idx = torch.arange(len(batch), device="cuda:0")
        next_logits = out.logits[row_idx, rel_pos, :]
        logits_6 = next_logits.index_select(dim=-1, index=LETTER_IDS_T).float()
        probs_6 = torch.softmax(logits_6, dim=-1)
        all_logits.append(logits_6.cpu())
        all_probs.append(probs_6.cpu())
        del enc, out, next_logits, logits_6, probs_6
    torch.cuda.empty_cache()
    return torch.cat(all_probs, dim=0).numpy(), torch.cat(all_logits, dim=0).numpy()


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


def summarize_predictions(dataset: list, env, pred_insights: np.ndarray, pred_actions: np.ndarray, probs_6: np.ndarray):
    oracle_actions = np.array([r["oracle_action_idx"] for r in dataset])
    true_insights = np.array([r["true_insight_idx"] for r in dataset])

    rewards, regrets, sla_viols, p99_list = [], [], [], []
    per_sample = []
    for i, r in enumerate(dataset):
        sim = env.simulate(r["state"], int(pred_actions[i]))
        regret = r["oracle_reward"] - sim["reward"]
        rewards.append(sim["reward"])
        regrets.append(regret)
        sla_viols.append(1.0 if sim["sla_violated"] else 0.0)
        p99_list.append(sim["p99_after_ms"])
        per_sample.append({
            "idx": i,
            "true_insight": INSIGHTS[r["true_insight_idx"]],
            "pred_insight": INSIGHTS[int(pred_insights[i])],
            "oracle_action": ACTIONS[r["oracle_action_idx"]],
            "pred_action": ACTIONS[int(pred_actions[i])],
            "pred_action_prob": round(float(probs_6[i, int(pred_actions[i])]), 4),
            "reward": sim["reward"],
            "oracle_reward": r["oracle_reward"],
            "regret": round(regret, 3),
            "p99_after_ms": sim["p99_after_ms"],
            "oracle_p99_ms": r["oracle_p99_ms"],
            "sla_violated": sim["sla_violated"],
        })

    metrics = {
        "insight_acc": round(float((pred_insights == true_insights).mean() * 100), 2),
        "action_acc": round(float((pred_actions == oracle_actions).mean() * 100), 2),
        "mean_reward": round(float(np.mean(rewards)), 3),
        "mean_regret": round(float(np.mean(regrets)), 3),
        "mean_p99_ms": round(float(np.mean(p99_list)), 2),
        "sla_viol_rate": round(float(np.mean(sla_viols) * 100), 2),
        "ece": compute_ece(probs_6, pred_actions, oracle_actions),
    }
    return metrics, per_sample


def evaluate_rule_policy(dataset: list, env):
    pred_ins, pred_act = [], []
    probs = np.zeros((len(dataset), 6), dtype=np.float32)
    for i, r in enumerate(dataset):
        ins_i, act_i = rule_policy(r["state"])
        pred_ins.append(ins_i)
        pred_act.append(act_i)
        probs[i, act_i] = 1.0
    return summarize_predictions(dataset, env, np.array(pred_ins), np.array(pred_act), probs)


def evaluate_model_policy(mdl, dataset: list, env, few_shot: bool = False, batch_size: int = 8):
    ins_prompts = [build_insight_prompt(r["state"], few_shot=few_shot) for r in dataset]
    ins_probs, _ = score_6class_batched(mdl, ins_prompts, batch_size=batch_size)
    pred_ins = ins_probs.argmax(axis=1)

    dec_prompts = [build_decision_prompt(r["state"], int(pred_ins[i]), few_shot=few_shot) for i, r in enumerate(dataset)]
    act_probs, _ = score_6class_batched(mdl, dec_prompts, batch_size=batch_size)
    pred_act = act_probs.argmax(axis=1)
    return summarize_predictions(dataset, env, pred_ins, pred_act, act_probs)


all_results = {"meta": {"model": "thinkingmachines/Inkling-2-Mini-Base", "lora_r": 16}, "runs": {}}

print("\n=== Evaluating Rule Heuristic ===")
m_rule_A, _ = evaluate_rule_policy(test_A, env_A)
m_rule_B, _ = evaluate_rule_policy(test_B, env_B)
all_results["runs"]["Rule Heuristic"] = {"A": m_rule_A, "B": m_rule_B}
print("Rule Heuristic | Regime A:", m_rule_A, flush=True)
print("Rule Heuristic | Regime B:", m_rule_B, flush=True)

print("\n=== Evaluating Inkling-2-Mini-Base (2-shot, Adapter Disabled) ===")
t0 = time.perf_counter()
with model.disable_adapter():
    m_base_A, _ = evaluate_model_policy(model, test_A, env_A, few_shot=True, batch_size=8)
    m_base_B, _ = evaluate_model_policy(model, test_B, env_B, few_shot=True, batch_size=8)
all_results["runs"]["Base (2-shot)"] = {"A": m_base_A, "B": m_base_B}
print(f"Base (2-shot) evaluated in {time.perf_counter() - t0:.1f}s", flush=True)
print("Base (2-shot) | Regime A:", m_base_A, flush=True)
print("Base (2-shot) | Regime B:", m_base_B, flush=True)

with open(RESULTS_PATH, "w") as f:
    json.dump(all_results, f, indent=2)
gc.collect()
torch.cuda.empty_cache()
print("Saved baseline checkpoint to", RESULTS_PATH)
