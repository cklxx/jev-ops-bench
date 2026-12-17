# jev-ops-bench

Decision models and cross-system self-evolution benchmarks built on **`thinkingmachines/Inkling-2-Mini-Base`** (`LoRA r=16`, Group-128 packed INT4 MoE streaming on 22 GB L4) across two infrastructure domains:

1. **`storage_jev/`**: Multi-tier storage tiering & compaction control under workload regime drift (V1 -> V2 -> V3 RLCD+).
2. **`rcaeval_bench/`**: Real-data microservice & storage-bottleneck alert triage + root-cause analysis on [`phamquiluan/RCAEval`](https://huggingface.co/datasets/phamquiluan/RCAEval) (`RE2`, 3 systems, 270 fault injections + 90 leak-free healthy baselines = 360 multi-modal samples).

---

## Repository Structure

```text
jev-ops-bench/
├── storage_jev/
│   ├── run_exec.py                    # Colab CLI exec wrapper with transient WS retry
│   ├── stage0_verify.py               # Environment & checkpoint verification
│   ├── stage1..stage5*.py             # V1: LLM-as-Jev (generative baseline + text RLCD)
│   ├── jev_stage*.py                  # V2: Single-forward MeanPool Jev head + Brier RLCD
│   ├── jev_v2_stage*.py               # V3: AttnPool + 18d Numeric Bypass + p99 Aux + Conditioned Risk + Proximal Anchor (RLCD+)
│   └── results/
│       ├── v1_experiment_results.json
│       ├── v2_jev_results.json
│       └── v3_jev_v2_results.json
└── rcaeval_bench/
    ├── rcaeval_stage0_build_dataset.py # HF downloader + PyArrow RE2 regex log/metric extractor
    ├── rcaeval_stage1_bench.py         # V1 4-tier benchmark (Tabular ML / Native 0&7-shot / Frozen+Head / LoRA+RLCD+)
    ├── rcaeval_v2_evolve.py            # V2 scale-invariant prior fusion + compact prompt + 3-arm Verifier RLCD+ ablation
    └── results/
        ├── rcaeval_dataset.json        # 360 leak-free multi-modal samples (train_ID=160, test_ID=80, online_OOD=64, test_OOD=56)
        ├── rcaeval_dataset_summary.json
        ├── rcaeval_results.json
        ├── rcaeval_v2_results.json
        └── v2_run.log
```

---

## 1. Storage Tiering Jev Benchmarks (`storage_jev/`)

Trained on **Regime A** (normal workload) and evaluated under **Regime B** (cache thrash + write amplification + hot-tenant shift) with `3` rounds of verifiable RLCD+ self-evolution on L4 (`INT4_G128`):

| Version | Method | Regime A Acc | Regime B Acc | Regime B Regret | Regime B Brier | Selective Gating (`τ=0.80`) |
|---|---|---:|---:|---:|---:|---|
| Baseline | Rule Heuristic | 100.0% | 58.33% | 5.713 | 0.8333 | 58.33% @ 100.0% |
| V1 Base | Base (2-shot) | 89.58% | 56.25% | 4.828 | — | — |
| V1 | LoRA SFT + RLCD (Round 3) | 97.92% | 85.42% | 2.087 | — | — |
| V2 | Frozen Base + MeanPool Head | 91.67% | 70.83% | 4.005 | 0.4317 | 80.00% @ 83.33% |
| V2 | Single-Forward Jev + RLCD (Round 3) | 89.58% | 81.25% | 2.731 | 0.2346 | 94.44% @ 75.00% |
| V3 | Frozen Base + JevV2 Head | **100.0%** | 66.67% | 4.110 | 0.5152 | 71.43% @ 58.33% |
| **V3** | **Jev+ / RLCD+ (Round 3)** | **100.0%** | **93.75%** | **0.835** | **0.1308** | **100.0% @ 66.67%** |

---

## 2. RCAEval RE2 Alert Triage & Root-Cause Benchmark (`rcaeval_bench/`)

- **Classes (7)**: `normal` (false alarm), `cpu`, `mem`, `disk`, `delay`, `loss`, `socket`.
- **Splits**: Trained on **Online Boutique + Sock Shop** (`train_ID=160`, `test_ID=80`), evaluated zero-shot and after Top-2 verifiable runbook feedback (`online_OOD=64`) on completely unseen **Train Ticket** (`test_OOD=56`).
- **Native `lm_head` verification**: `logit_softcap=30.0`, 1-sample full vs 7-letter slice `max_abs_diff = 0.0405`, zero truncation (`max_seq_len=604`).

| Tier / Model | ID Acc7 | ID Fault6 | ID Brier | ID Fold100 | OOD Acc7 | OOD Fault6 | OOD Brier | OOD ECE | OOD Fold100 | OOD FN@0.8 | OOD `τ=0.80` Acc@Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `T0_LogReg` (38d tabular) | 91.2% | 88.3% | 0.131 | 100% | **73.2%** | **69.0%** | **0.371** | **0.101** | 71.4% | 2 | 91.3% @ 41.1% |
| `T0_RF` (38d tabular) | 92.5% | 90.0% | 0.184 | 100% | 69.6% | 64.3% | 0.452 | 0.168 | **92.9%** | 0 | 100% @ 10.7% |
| `T0_HGB` (38d tabular) | **96.3%** | **95.0%** | **0.079** | 100% | 62.5% | 54.8% | 0.621 | 0.322 | 78.6% | 4 | 68.6% @ 91.1% |
| `T1_Native_0Shot` (zero train) | 36.2% | 45.0% | 0.780 | 30.0% | 23.2% | 31.0% | 0.885 | 0.295 | 14.3% | 0 | 25.0% @ 7.1% |
| `T1_Native_7Shot` (zero train) | 20.0% | 26.7% | 0.920 | 0.0% | 21.4% | 28.6% | 0.964 | 0.311 | 7.1% | 0 | 0.0% @ 3.6% |
| `T2_Frozen_LLMOnly` (16.7s fit) | 82.5% | 78.3% | 0.277 | 100% | 57.1% | 54.8% | 0.704 | 0.332 | 85.7% | 0 | 61.5% @ 69.6% |
| `T2_Frozen_JevV2Hybrid` (16.7s) | 91.2% | 88.3% | 0.165 | 100% | 58.9% | 54.8% | 0.724 | 0.344 | 28.6% | 1 | 60.0% @ 71.4% |
| `T3a_LoRA_ID` (`r=16`) | 91.2% | 88.3% | 0.152 | 100% | 53.6% | 54.8% | 0.780 | 0.302 | 57.1% | 0 | 60.0% @ 62.5% |
| **`T3b_RLCD_OOD_SelfEvo`** | **92.5%** | **90.0%** | **0.113** | **100%** | **64.3%** | **66.7%** | **0.465** | **0.107** | 57.1% | **0** | **84.6% @ 46.4%** |

*(At `τ=0.90` on unseen `Train Ticket`, `T3b_RLCD_OOD_SelfEvo` reaches `90.5%` accuracy at `37.5%` coverage with `0` false-negative alert folds; `online_OOD` Top-1 improved `56.2% -> 65.6%` and Top-2 Hit improved `76.6% -> 82.8%` across 2 rounds.)*

---

## 3. RCAEval V2: Scale-Invariant Fusion & 3-Arm Verifier Ablation (`rcaeval_v2_evolve.py`)

Diagnosing V1's cross-system domain shift revealed that `Train Ticket` (`~45` microservices, JVM pre-allocated heaps) shrinks raw cluster-fraction features (`p90_z`, `frac_spike`) 2–4× relative to `Online Boutique` / `Sock Shop` (`~11–14` services). V2 introduces:

1. **Scale- & Cluster-Size-Invariant 38d Features (`build_inv38`)**: Replaces brittle raw cluster averages with peak-intensity log-ratios, max/second-max service contrast ratios, and modality dominance indicators (`T0_LogReg_Inv38` prior trained strictly on `train_ID`).
2. **Compact Prompt (`<=309` BPE tokens vs V1 `588`)**: Enables `MICRO_BS=4` on 22 GB L4 (`18.95 GB` peak VRAM) with residual prior skip (`JevV3AlertHead`).
3. **3-Arm Verifier Ablation (`4` RLCD+ rounds on `online_OOD=64`, zero leakage to `test_OOD=56`)**:
   - **Arm A (`L1_ONLY`)**: ZERO labels of any kind on `online_OOD`; distills solely from a zero-training physical ratio probe (`l1_scale_free_probe`).
   - **Arm B (`L1 + L2`)**: ZERO multi-class root-cause labels; pairs `L1` probe with delayed binary escalation checks (`is_real_fault`, 3× FN penalty).
   - **Arm C (`L1 + L2 + L3`)**: Full hybrid verifier combining Top-2 runbook grounding (`L3`), counterfactual `L1` physical hints on misses, and delayed binary escalation (`L2`).

| Tier / Arm | ID Acc7 | ID Fault6 | ID Brier | ID ECE | OOD Acc7 | OOD Fault6 | OOD DiskRec | OOD Brier ↓ | OOD ECE ↓ | OOD FN@0.8 | OOD `τ=0.80` Acc@Cov |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `T0_LogReg_Inv38` (CPU) | 90.0% | 86.7% | 0.135 | 0.136 | 71.4% | 64.3% | 85.7% | 0.394 | 0.118 | 1 | 92.3% @ 46.4% |
| `T0_RF_Inv38` (CPU) | 92.5% | 90.0% | 0.169 | 0.165 | 67.9% | 64.3% | 57.1% | 0.488 | 0.137 | **0** | 100% @ 7.1% |
| `T0_HGB_Inv38` (CPU) | 91.2% | 88.3% | 0.125 | 0.042 | 57.1% | 61.9% | 42.9% | 0.773 | 0.400 | **0** | 58.7% @ 82.1% |
| `L1_PhysicsProbe_ZeroShot` | 75.0% | 66.7% | 0.367 | 0.060 | 58.9% | 52.4% | **100%** | 0.536 | 0.147 | 1 | 79.2% @ 42.9% |
| `T2_V3_FrozenHybrid` | 92.5% | 90.0% | **0.095** | 0.027 | 64.3% | 54.8% | 57.1% | 0.528 | 0.186 | 1 | 75.7% @ 66.1% |
| `T3a_V3_LoRA_ID` (`r=16`) | 90.0% | 86.7% | 0.113 | 0.068 | 64.3% | 54.8% | 28.6% | 0.473 | 0.170 | 1 | 82.4% @ 60.7% |
| `T3b_ArmA_L1ProbeOnly` (0 labels) | **93.8%** | **91.7%** | 0.131 | 0.056 | 64.3% | 54.8% | 85.7% | 0.546 | 0.210 | **0** | 78.8% @ 58.9% |
| `T3b_ArmB_L1_L2_Esc` (binary only) | 90.0% | 86.7% | 0.156 | 0.054 | 66.1% | 57.1% | 85.7% | 0.488 | 0.174 | 1 | 78.4% @ 66.1% |
| **`T3b_ArmC_L1_L2_L3_Hybrid`** | **92.5%** | **90.0%** | 0.110 | **0.016** | **87.5%** | **85.7%** | **100%** | **0.209** | **0.072** | 1 | **93.3% @ 80.4%** |

*(Across 4 evolution rounds in Arm C, `online_OOD` Top-1 climbed monotonically `71.9% -> 82.8% -> 85.9% -> 90.6% -> 92.2% post` with `93.8%` Top-2 hit; on held-out `test_OOD`, Arm C outperforms V1 `T3b` by **+23.2 pp** (`87.5%` vs `64.3%`), cuts Brier by **55%** (`0.465 -> 0.209`), and reaches **`94.1%` accuracy at `60.7%` coverage** under `τ=0.90`.)*

---

## Quick Start (Reproducing RCAEval Benchmark)

```bash
# 1. Build leak-free 360-sample dataset locally or on GPU VM (~10s extraction)
RCAEVAL_RAW_DIR=./rcaeval_raw \
RCAEVAL_OUT_DATA=./rcaeval_bench/results/rcaeval_dataset.json \
RCAEVAL_OUT_SUMMARY=./rcaeval_bench/results/rcaeval_dataset_summary.json \
python3 rcaeval_bench/rcaeval_stage0_build_dataset.py

# 2. Run V1 4-tier evaluation (Tier 0 CPU -> Tier 1 Native -> Tier 2 Frozen+Head -> Tier 3 LoRA+RLCD+)
python3 rcaeval_bench/rcaeval_stage1_bench.py

# 3. Run V2 compact prior-residual fusion & 3-arm Verifier ablation
RCAEVAL_DATA=./rcaeval_bench/results/rcaeval_dataset.json \
RCAEVAL_V2_RESULTS=./rcaeval_bench/results/rcaeval_v2_results.json \
python3 rcaeval_bench/rcaeval_v2_evolve.py
```
