import concurrent.futures
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

SEED = 42
HF_TREE_API = "https://huggingface.co/api/datasets/phamquiluan/RCAEval/tree/main"
HF_RAW_BASE = "https://huggingface.co/datasets/phamquiluan/RCAEval/resolve/main"
RAW_DIR = os.environ.get("RCAEVAL_RAW_DIR", "/content/rcaeval_raw")
OUT_DATA_PATH = os.environ.get("RCAEVAL_OUT_DATA", "/content/rcaeval_dataset.json")
OUT_SUMMARY_PATH = os.environ.get("RCAEVAL_OUT_SUMMARY", "/content/rcaeval_dataset_summary.json")

LABELS = ["normal", "cpu", "mem", "disk", "delay", "loss", "socket"]
LABEL_TO_ID = {name: idx for idx, name in enumerate(LABELS)}
LETTERS = ["A", "B", "C", "D", "E", "F", "G"]
FAULT_SET = {"cpu", "mem", "disk", "delay", "loss", "socket"}
METRIC_TYPES = ["cpu", "mem", "diskio", "socket", "latency-50", "latency-90", "error", "workload"]
REQ_FILES = ("inject_time.txt", "metrics.parquet", "logs.parquet")

NUMERIC_NAMES = (
    [f"{m}_{agg}" for m in METRIC_TYPES for agg in ("max_z", "p90_z", "max_lr", "frac_spike")]
    + [
        "log_total_ratio",
        "log_err_ratio",
        "log_err_rate_delta",
        "log_new_err_frac",
        "log_disk_kw",
        "log_net_kw",
    ]
)

ERR_PAT = "error|exception|fail|timeout|refused|oom|killed|reset|denied|disk|i/o|warn|unavailable|dropped|broken pipe|socket"
DISK_PAT = "disk|i/o|ioerror|storage|fsync|no space|write failed|read failed"
NET_PAT = "timeout|timed out|reset|refused|socket|connection|packet|dropped|unavailable|unreachable|deadline"
NORM_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
NORM_HEX_RE = re.compile(r"\b[0-9a-f]{8,}\b", re.IGNORECASE)
NORM_TS_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?")

CASE_DIR_RE = re.compile(r"^(re2(?:ob|ss|tt))_(.+)_(cpu|mem|disk|delay|loss|socket)_(\d+)$")


def http_get_json(url: str, retries: int = 4):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rcaeval-bench/1.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"Failed GET JSON {url}: {e}") from e
            time.sleep(1.5 * (attempt + 1))


def download_file(url: str, dst: str, retries: int = 4, allow_404: bool = False):
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return os.path.getsize(dst), True, False
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".tmp"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "rcaeval-bench/1.0"})
            with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as f:
                data = resp.read()
                f.write(data)
            os.replace(tmp, dst)
            return len(data), False, False
        except urllib.error.HTTPError as e:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if allow_404 and e.code == 404:
                return 0, False, True
            if attempt == retries - 1:
                raise RuntimeError(f"Failed downloading {url}: {e}") from e
            time.sleep(1.5 * (attempt + 1))
        except Exception as e:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            if attempt == retries - 1:
                raise RuntimeError(f"Failed downloading {url}: {e}") from e
            time.sleep(1.5 * (attempt + 1))


def discover_re2_cases():
    """Dynamically discover all RE2 case directories on HuggingFace (handles top-level or nested)."""
    cases = {}
    root_items = http_get_json(HF_TREE_API)
    dirs_to_check = [item["path"] for item in root_items if item.get("type") == "directory"]
    sub_dirs = []
    for d in dirs_to_check:
        base = os.path.basename(d)
        m = CASE_DIR_RE.match(base)
        if m:
            cases[base] = {
                "case_id": base,
                "hf_path": d,
                "system": m.group(1),
                "service": m.group(2),
                "fault": m.group(3),
                "trial": int(m.group(4)),
            }
        elif base.upper().startswith("RE2"):
            sub_dirs.append(d)

    for sd in sub_dirs:
        entries = http_get_json(f"{HF_TREE_API}/{sd}")
        for item in entries:
            if item.get("type") != "directory":
                continue
            path = item["path"]
            base = os.path.basename(path)
            m = CASE_DIR_RE.match(base)
            if m:
                cases[base] = {
                    "case_id": base,
                    "hf_path": path,
                    "system": m.group(1),
                    "service": m.group(2),
                    "fault": m.group(3),
                    "trial": int(m.group(4)),
                }

    # Verify nested subfolder structure if metrics.parquet lives under a subdir like `1/` or directly under case dir
    if not cases:
        raise RuntimeError("No RE2 cases discovered via HF tree API!")
    return sorted(cases.values(), key=lambda x: x["case_id"])


def normalize_time_array(arr: np.ndarray, t_inj: float) -> np.ndarray:
    arr = arr.astype(np.float64, copy=False)
    med = float(np.nanmedian(arr))
    if med > 1e14 and t_inj < 1e11:
        arr = arr / 1e6
    elif med > 1e11 and t_inj < 1e11:
        arr = arr / 1e3
    return arr


def normalize_log_msg(msg: str) -> str:
    s = NORM_TS_RE.sub("<TS>", msg)
    s = NORM_HEX_RE.sub("<HEX>", s)
    s = NORM_NUM_RE.sub("#", s)
    return s[:120]


def format_val(v: float) -> str:
    av = abs(v)
    if av >= 1000:
        return f"{v:.0f}"
    if av >= 10:
        return f"{v:.1f}"
    if av >= 0.1:
        return f"{v:.2f}"
    return f"{v:.4f}"


def extract_window_sample(case: dict, sample_type: str, metrics_df: pd.DataFrame, logs_df: pd.DataFrame, t_inj: float):
    """Extract 38-dim numeric vector + compact system-agnostic prompt for an equal-length 180s window."""
    if sample_type == "fault":
        b0, b1 = t_inj - 240.0, t_inj - 60.0
        a0, a1 = t_inj, t_inj + 180.0
        label_name = case["fault"]
    else:
        b0, b1 = t_inj - 480.0, t_inj - 300.0
        a0, a1 = t_inj - 240.0, t_inj - 60.0
        label_name = "normal"

    m_times = normalize_time_array(metrics_df["time"].to_numpy(), t_inj)
    t_min, t_max = float(np.nanmin(m_times)), float(np.nanmax(m_times))
    adjusted = False
    if sample_type == "normal" and t_min > b0 + 20.0:
        # Fallback if a case had slightly shorter pre-history, still preserving equal-length windows where possible
        avail = (t_inj - 60.0) - t_min
        half = min(180.0, max(60.0, avail / 2.2))
        b0, b1 = t_min, t_min + half
        a0, a1 = t_inj - 60.0 - half, t_inj - 60.0
        adjusted = True

    pre_mask = (m_times >= b0) & (m_times < b1)
    post_mask = (m_times >= a0) & (m_times < a1)
    n_pre_m = int(pre_mask.sum())
    n_post_m = int(post_mask.sum())
    if n_pre_m < 5 or n_post_m < 5:
        raise RuntimeError(f"Insufficient metric rows for {case['case_id']} ({sample_type}): pre={n_pre_m}, post={n_post_m}, range=[{t_min},{t_max}], t_inj={t_inj}")

    # Extract metric features per mtype
    by_mtype_z = {m: [] for m in METRIC_TYPES}
    by_mtype_lr = {m: [] for m in METRIC_TYPES}
    anomalies = []

    pre_df = metrics_df.loc[pre_mask]
    post_df = metrics_df.loc[post_mask]

    for col in metrics_df.columns:
        if col == "time":
            continue
        matched_m = None
        for m in METRIC_TYPES:
            if col.endswith("_" + m):
                matched_m = m
                svc = col[: -(len(m) + 1)]
                break
        if matched_m is None:
            continue

        pre_vals = pre_df[col].to_numpy(dtype=np.float64, copy=False)
        post_vals = post_df[col].to_numpy(dtype=np.float64, copy=False)
        pre_vals = pre_vals[np.isfinite(pre_vals)]
        post_vals = post_vals[np.isfinite(post_vals)]
        if pre_vals.size < 3 or post_vals.size < 3:
            continue

        pre_mean = float(np.mean(pre_vals))
        pre_std = float(np.std(pre_vals))
        post_mean = float(np.mean(post_vals))
        denom = max(pre_std, 0.05 * abs(pre_mean), 1e-4)
        z = float(np.clip((post_mean - pre_mean) / denom, -20.0, 50.0))
        lr = float(np.clip(math.log1p(max(post_mean, 0.0) / (max(pre_mean, 0.0) + 1e-4)) - math.log1p(1.0), -5.0, 8.0))

        by_mtype_z[matched_m].append(z)
        by_mtype_lr[matched_m].append(lr)
        if abs(z) >= 1.5:
            anomalies.append((abs(z), z, svc, matched_m, pre_mean, post_mean))

    x_num = []
    peaks_summary = []
    for m in METRIC_TYPES:
        zs = by_mtype_z[m]
        lrs = by_mtype_lr[m]
        if zs:
            arr_z = np.asarray(zs, dtype=np.float64)
            arr_lr = np.asarray(lrs, dtype=np.float64)
            max_z = float(np.max(arr_z))
            p90_z = float(np.percentile(arr_z, 90))
            max_lr = float(np.max(arr_lr))
            frac_spike = float(np.mean(arr_z > 3.0))
        else:
            max_z = p90_z = max_lr = frac_spike = 0.0
        x_num.extend([max_z, p90_z, max_lr, frac_spike])
        peaks_summary.append(f"{m}={max_z:+.1f}")

    # Extract log features
    if logs_df is not None and len(logs_df) > 0:
        l_times = normalize_time_array(logs_df["timestamp"].to_numpy(), t_inj)
        l_pre_mask = (l_times >= b0) & (l_times < b1)
        l_post_mask = (l_times >= a0) & (l_times < a1)
        pre_logs = logs_df.loc[l_pre_mask]
        post_logs = logs_df.loc[l_post_mask]
    else:
        pre_logs = pd.DataFrame(columns=["container_name", "message"])
        post_logs = pd.DataFrame(columns=["container_name", "message"])

    n_pre_l = len(pre_logs)
    n_post_l = len(post_logs)

    def _pa_regex_mask(series: pd.Series, pattern: str) -> np.ndarray:
        arr = pa.array(series.fillna("").astype(str), type=pa.string(), from_pandas=True)
        return pc.fill_null(pc.match_substring_regex(arr, pattern, ignore_case=True), False).to_numpy(zero_copy_only=False)

    if n_pre_l > 0:
        pre_msgs = pre_logs["message"]
        pre_err_mask = _pa_regex_mask(pre_msgs, ERR_PAT)
        pre_disk_cnt = int(_pa_regex_mask(pre_msgs, DISK_PAT).sum())
        pre_net_cnt = int(_pa_regex_mask(pre_msgs, NET_PAT).sum())
        n_err_pre = int(pre_err_mask.sum())
        if n_err_pre > 0:
            uniq_pre_err = pre_msgs.iloc[pre_err_mask].fillna("").astype(str).unique()
            pre_err_templates = {normalize_log_msg(m) for m in uniq_pre_err}
        else:
            pre_err_templates = set()
    else:
        pre_disk_cnt = pre_net_cnt = n_err_pre = 0
        pre_err_templates = set()

    top_log_lines = []
    if n_post_l > 0:
        post_msgs = post_logs["message"]
        post_err_mask = _pa_regex_mask(post_msgs, ERR_PAT)
        post_disk_cnt = int(_pa_regex_mask(post_msgs, DISK_PAT).sum())
        post_net_cnt = int(_pa_regex_mask(post_msgs, NET_PAT).sum())
        n_err_post = int(post_err_mask.sum())

        if n_err_post > 0:
            err_df = pd.DataFrame(
                {
                    "ctr": post_logs["container_name"].iloc[post_err_mask].fillna("unknown").astype(str).to_numpy(),
                    "msg": post_msgs.iloc[post_err_mask].fillna("").astype(str).to_numpy(),
                }
            )
            grouped = err_df.groupby(["ctr", "msg"], sort=False).size()
            tmpl_cache = {}
            new_err_rows = 0
            cand_logs = []
            for (ctr, msg), cnt in grouped.items():
                cnt_i = int(cnt)
                tmpl = tmpl_cache.get(msg)
                if tmpl is None:
                    tmpl = normalize_log_msg(msg)
                    tmpl_cache[msg] = tmpl
                is_new = tmpl not in pre_err_templates
                if is_new:
                    new_err_rows += cnt_i
                cand_logs.append((1 if is_new else 0, cnt_i, ctr, msg))

            log_new_err_frac = float(new_err_rows / max(n_err_post, 1))
            cand_logs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            seen_tmpls = set()
            for is_new, cnt_i, ctr, msg in cand_logs:
                short = re.sub(r"\s+", " ", msg).strip()[:110]
                tkey = (ctr, tmpl_cache[msg][:60])
                if tkey in seen_tmpls:
                    continue
                seen_tmpls.add(tkey)
                tag = "NEW " if is_new else ""
                top_log_lines.append(f"- [{ctr}] {tag}{short} (x{cnt_i})")
                if len(top_log_lines) >= 3:
                    break
        else:
            log_new_err_frac = 0.0
    else:
        post_disk_cnt = post_net_cnt = n_err_post = 0
        log_new_err_frac = 0.0

    log_total_ratio = float(math.log1p(n_post_l / (n_pre_l + 1.0)))
    log_err_ratio = float(math.log1p(n_err_post / (n_err_pre + 1.0)))
    log_err_rate_delta = float((n_err_post / max(n_post_l, 1)) - (n_err_pre / max(n_pre_l, 1)))
    log_disk_kw = float(math.log1p(post_disk_cnt) - math.log1p(pre_disk_cnt))
    log_net_kw = float(math.log1p(post_net_cnt) - math.log1p(pre_net_cnt))

    x_num.extend([log_total_ratio, log_err_ratio, log_err_rate_delta, log_new_err_frac, log_disk_kw, log_net_kw])
    x_num = [float(0.0 if not math.isfinite(v) else v) for v in x_num]

    # Build compact system-agnostic alert prompt
    anomalies.sort(key=lambda x: x[0], reverse=True)
    if anomalies:
        anom_lines = [
            f"- {svc}.{mtype}: z={z:+.1f} ({format_val(p0)} -> {format_val(p1)})"
            for _, z, svc, mtype, p0, p1 in anomalies[:6]
        ]
    else:
        anom_lines = ["- None above 1.5 sigma"]

    if not top_log_lines:
        top_log_lines = ["- None"]

    prompt = (
        "Microservice Alert Triage & Root Cause Classification\n"
        "Compare the 180s Alert Window against the 180s Baseline Window:\n"
        f"Metric Peaks (max_z): {', '.join(peaks_summary)}\n"
        "Top Metric Anomalies:\n"
        + "\n".join(anom_lines)
        + "\nLog Signals: "
        + f"total_ratio={log_total_ratio:.2f}, err_ratio={log_err_ratio:.2f}, "
        + f"err_rate_delta={log_err_rate_delta:+.3f}, new_err_frac={log_new_err_frac:.2f}, "
        + f"disk_kw={log_disk_kw:+.2f}, net_kw={log_net_kw:+.2f}\n"
        + "Top Error/Warning Logs:\n"
        + "\n".join(top_log_lines)
        + "\n"
        + "Diagnose the root cause category:\n"
        + "A=normal (false alarm / healthy baseline), B=cpu, C=mem, D=disk, E=delay, F=loss, G=socket\n"
        + "Answer (single letter A-G):"
    )

    label_id = LABEL_TO_ID[label_name]
    return {
        "sample_id": f"{case['case_id']}__{sample_type}",
        "case_id": case["case_id"],
        "system": case["system"],
        "window_type": sample_type,
        "label": label_id,
        "label_name": label_name,
        "letter": LETTERS[label_id],
        "is_real_fault": 1 if label_id > 0 else 0,
        "x_num": x_num,
        "prompt": prompt,
        "meta": {
            "n_pre_metrics": n_pre_m,
            "n_post_metrics": n_post_m,
            "n_pre_logs": n_pre_l,
            "n_post_logs": n_post_l,
            "n_err_pre": n_err_pre,
            "n_err_post": n_err_post,
            "adjusted_window": adjusted,
        },
    }


def process_case_bundle(args):
    split_name, c, include_normal = args
    cdir = os.path.join(RAW_DIR, c["case_id"])
    with open(os.path.join(cdir, "inject_time.txt"), "r", encoding="utf-8") as f:
        t_inj = float(f.read().strip())
    metrics_df = pd.read_parquet(os.path.join(cdir, "metrics.parquet"))
    logs_path = os.path.join(cdir, "logs.parquet")
    logs_df = pd.read_parquet(logs_path) if os.path.exists(logs_path) else None
    out = [extract_window_sample(c, "fault", metrics_df, logs_df, t_inj)]
    if include_normal:
        out.append(extract_window_sample(c, "normal", metrics_df, logs_df, t_inj))
    return split_name, out


def main():
    t_start = time.perf_counter()
    print("=== Step 1: Discovering RCAEval RE2 Cases on HuggingFace ===")
    cases = discover_re2_cases()
    sys_counts = Counter(c["system"] for c in cases)
    fault_counts = Counter(c["fault"] for c in cases)
    print(f"Discovered {len(cases)} RE2 cases | systems={dict(sys_counts)} | faults={dict(fault_counts)}")
    assert len(cases) == 270, f"Expected 270 RE2 cases, found {len(cases)}"

    print("\n=== Step 2: Downloading inject_time.txt, metrics.parquet, logs.parquet (~135 MB) ===")
    t0 = time.perf_counter()
    tasks = []
    for c in cases:
        cdir = os.path.join(RAW_DIR, c["case_id"])
        for fname in REQ_FILES:
            url = f"{HF_RAW_BASE}/{c['hf_path']}/{fname}"
            dst = os.path.join(cdir, fname)
            tasks.append((c["case_id"], fname, url, dst))

    new_bytes = 0
    cached_cnt = 0
    missing_optional = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        futs = {
            pool.submit(download_file, url, dst, 4, fname == "logs.parquet"): (cid, fname)
            for cid, fname, url, dst in tasks
        }
        for idx, fut in enumerate(concurrent.futures.as_completed(futs), 1):
            cid, fname = futs[fut]
            nbytes, was_cached, is_404 = fut.result()
            if is_404:
                missing_optional.append(f"{cid}/{fname}")
            elif was_cached:
                cached_cnt += 1
            else:
                new_bytes += nbytes
            if idx % 200 == 0 or idx == len(futs):
                print(
                    f"  Checked {idx}/{len(futs)} files ({new_bytes/1024**2:.1f} MB new, cached={cached_cnt}, missing_optional={len(missing_optional)})",
                    flush=True,
                )
    if missing_optional:
        print(f"  Optional files absent on HF (gracefully handled): {missing_optional}")
    print(f"Download step done in {time.perf_counter() - t0:.1f}s")

    print("\n=== Step 3: Splitting by case_id (Zero Leakage) ===")
    rng = np.random.default_rng(SEED)
    by_stratum = defaultdict(list)
    for c in cases:
        by_stratum[(c["system"], c["fault"])].append(c)

    train_id_cases, test_id_cases = [], []
    for sys_name in ("re2ob", "re2ss"):
        for fault in sorted(FAULT_SET):
            arr = list(by_stratum[(sys_name, fault)])
            arr.sort(key=lambda x: x["case_id"])
            perm = rng.permutation(len(arr))
            arr = [arr[i] for i in perm]
            train_id_cases.extend(arr[:10])
            test_id_cases.extend(arr[10:15])

    online_ood_cases, test_ood_cases = [], []
    for fault in sorted(FAULT_SET):
        arr = list(by_stratum[("re2tt", fault)])
        arr.sort(key=lambda x: x["case_id"])
        perm = rng.permutation(len(arr))
        arr = [arr[i] for i in perm]
        online_ood_cases.extend(arr[:8])
        test_ood_cases.extend(arr[8:15])

    # Verify disjoint case_ids
    s_sets = [
        {c["case_id"] for c in train_id_cases},
        {c["case_id"] for c in test_id_cases},
        {c["case_id"] for c in online_ood_cases},
        {c["case_id"] for c in test_ood_cases},
    ]
    for i in range(len(s_sets)):
        for j in range(i + 1, len(s_sets)):
            assert len(s_sets[i] & s_sets[j]) == 0, f"Overlap between splits {i} and {j}"

    def pick_normal_cases(case_list: list[dict], target_n: int) -> set[str]:
        # Sample stratified across (system, fault) so pre-injection normal baselines span diverse cases cleanly
        grp = defaultdict(list)
        for c in case_list:
            grp[(c["system"], c["fault"])].append(c["case_id"])
        keys = sorted(grp.keys())
        for k in keys:
            grp[k] = list(np.array(sorted(grp[k]))[rng.permutation(len(grp[k]))])
        picked = []
        idx = 0
        while len(picked) < target_n:
            k = keys[idx % len(keys)]
            if grp[k]:
                picked.append(grp[k].pop())
            idx += 1
        assert len(picked) == target_n
        return set(picked)

    normal_picks = {
        "train_ID": pick_normal_cases(train_id_cases, 40),
        "test_ID": pick_normal_cases(test_id_cases, 20),
        "online_OOD": pick_normal_cases(online_ood_cases, 16),
        "test_OOD": pick_normal_cases(test_ood_cases, 14),
    }

    split_specs = [
        ("train_ID", train_id_cases),
        ("test_ID", test_id_cases),
        ("online_OOD", online_ood_cases),
        ("test_OOD", test_ood_cases),
    ]

    print("\n=== Step 4: Extracting 38-dim Numeric + Log/Metric Alert Prompts ===")
    t0 = time.perf_counter()
    splits = {name: [] for name, _ in split_specs}
    adjusted_count = 0

    job_list = []
    for sname, clist in split_specs:
        npick = normal_picks[sname]
        for c in clist:
            job_list.append((sname, c, c["case_id"] in npick))

    n_workers = min(8, os.cpu_count() or 4)
    with concurrent.futures.ThreadPoolExecutor(max_workers=n_workers) as pool:
        for idx, (sname, items) in enumerate(pool.map(process_case_bundle, job_list), 1):
            for it in items:
                if it["meta"]["adjusted_window"]:
                    adjusted_count += 1
                splits[sname].append(it)
            if idx % 90 == 0 or idx == len(job_list):
                print(f"  Processed {idx}/{len(job_list)} cases in {time.perf_counter() - t0:.1f}s", flush=True)

    # Sort deterministically within each split and shuffle reproducibly
    for sname in splits:
        splits[sname].sort(key=lambda x: x["sample_id"])
        perm = rng.permutation(len(splits[sname]))
        splits[sname] = [splits[sname][i] for i in perm]

    # Integrity checks
    for sname, arr in splits.items():
        x_mat = np.asarray([s["x_num"] for s in arr], dtype=np.float64)
        assert x_mat.shape[1] == 38, f"Expected 38 dims, got {x_mat.shape}"
        assert np.isfinite(x_mat).all(), f"Non-finite feature in {sname}"

    print(f"Extraction finished in {time.perf_counter() - t0:.1f}s | adjusted_normal_windows={adjusted_count}")

    summary = {
        "numeric_names": NUMERIC_NAMES,
        "labels": LABELS,
        "letters": LETTERS,
        "adjusted_normal_windows": adjusted_count,
        "missing_optional_files": missing_optional,
        "splits": {},
        "sample_prompts": {},
    }
    for sname, arr in splits.items():
        cls_cnt = dict(sorted(Counter(s["label_name"] for s in arr).items()))
        sys_cnt = dict(sorted(Counter(s["system"] for s in arr).items()))
        tok_lens = [len(s["prompt"].split()) for s in arr]
        summary["splits"][sname] = {
            "n_samples": len(arr),
            "class_counts": cls_cnt,
            "system_counts": sys_cnt,
            "word_len_min_med_max": [int(min(tok_lens)), int(np.median(tok_lens)), int(max(tok_lens))],
        }
        print(f"  {sname}: N={len(arr)} | classes={cls_cnt} | systems={sys_cnt} | words={summary['splits'][sname]['word_len_min_med_max']}")

    # Save representative prompts for inspection
    all_samples = [s for arr in splits.values() for s in arr]
    for target_sys in ("re2ob", "re2ss", "re2tt"):
        for target_lbl in ("normal", "disk", "delay"):
            match = next((s for s in all_samples if s["system"] == target_sys and s["label_name"] == target_lbl), None)
            if match:
                summary["sample_prompts"][f"{target_sys}__{target_lbl}"] = {
                    "sample_id": match["sample_id"],
                    "label": match["label_name"],
                    "letter": match["letter"],
                    "prompt": match["prompt"],
                }

    payload = {
        "labels": LABELS,
        "letters": LETTERS,
        "numeric_names": NUMERIC_NAMES,
        "splits": splits,
    }
    with open(OUT_DATA_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f)
    with open(OUT_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved dataset -> {OUT_DATA_PATH} ({os.path.getsize(OUT_DATA_PATH)/1024**2:.2f} MB)")
    print(f"Saved summary -> {OUT_SUMMARY_PATH} | Total elapsed: {time.perf_counter() - t_start:.1f}s")


if __name__ == "__main__":
    main()
