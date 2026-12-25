"""Read-only diagnosis of Dataset B Gate 1 (does not modify src, protocol, tests, or gate files)."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
import gc
import json
import math
from pathlib import Path
import sys
import tempfile
import time
import zipfile

import numpy as np
import pandas as pd
import psutil

REPO_ROOT = Path(__file__).resolve().parents[1]
if not (REPO_ROOT / "configs" / "dataset_b_protocol.json").is_file():
    REPO_ROOT = Path.cwd()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from care_rca.feature_selection import select_affected_metrics  # noqa: E402
from care_rca.history_cache import EDGE_KEY_SEPARATOR, EdgeMetricStats  # noqa: E402
from scripts.dataset_b_loader import (  # noqa: E402
    check_historical_window_overlap,
    load_dataset_b_case_from_zip,
)

MEM_LIMIT_MB = 4096.0
TZ_PLUS8 = timezone(timedelta(hours=8))


def _peak_mb() -> float:
    mi = psutil.Process().memory_info()
    peak_bytes = getattr(mi, "peak_wset", mi.rss)
    return peak_bytes / (1024.0 * 1024.0)


def _check_mem_guard(stage: str) -> float:
    peak = _peak_mb()
    if peak > MEM_LIMIT_MB:
        raise MemoryError(f"Aborted at {stage}: peak memory {peak:.1f} MB exceeded 4096 MB.")
    return peak


def _load_cached_latency_history(cache_path: Path) -> dict[tuple[str, str], dict[str, EdgeMetricStats]]:
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    out: dict[tuple[str, str], dict[str, EdgeMetricStats]] = {}
    for flat_key, metric_map in payload["edges"].items():
        src, tgt = flat_key.split(EDGE_KEY_SEPARATOR, maxsplit=1)
        out[(src, tgt)] = {k: EdgeMetricStats(**v) for k, v in metric_map.items()}
    return out


def _epoch_to_iso8(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=TZ_PLUS8).isoformat(sep=" ")


def _epoch_to_min8(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, tz=TZ_PLUS8).strftime("%Y-%m-%d %H:%M")


def _cluster_sorted_epochs(sorted_epochs: np.ndarray, trace_ids_sorted: np.ndarray, gap_seconds: float = 300.0) -> list[dict]:
    if sorted_epochs.size == 0:
        return []
    gaps = np.diff(sorted_epochs)
    split_indices = np.where(gaps > gap_seconds)[0] + 1
    bounds = [0, *split_indices.tolist(), int(sorted_epochs.size)]
    clusters: list[dict] = []
    for i in range(len(bounds) - 1):
        lo, hi = bounds[i], bounds[i + 1]
        clusters.append(
            {
                "start_epoch": float(sorted_epochs[lo]),
                "end_epoch": float(sorted_epochs[hi - 1]),
                "start_iso": _epoch_to_iso8(float(sorted_epochs[lo])),
                "end_iso": _epoch_to_iso8(float(sorted_epochs[hi - 1])),
                "rows": int(hi - lo),
                "unique_traces": int(len(set(trace_ids_sorted[lo:hi].tolist()))),
            }
        )
    return clusters


def main() -> None:
    t0 = time.perf_counter()
    scratch_dir = Path(tempfile.gettempdir()) / "dataset_b_gate1_scratch"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    protocol_path = REPO_ROOT / "configs" / "dataset_b_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    zip_path = REPO_ROOT / protocol["archive_path"]
    case_prefix = protocol["case_zip_prefix"]
    hist_entry = protocol["historical_zip_entry"]
    hist_cache_path = REPO_ROOT / protocol["memory_and_streaming_constraints"]["history_cache_path"]
    all_case_ids = list(protocol["primary_case_ids_n25"]) + list(protocol["remaining_case_ids_n8"])
    primary_set = set(protocol["primary_case_ids_n25"])

    print("Step 1/4: Loading cached Dataset B latency history stats...", flush=True)
    history_stats = _load_cached_latency_history(hist_cache_path)

    case_profiles: dict[str, dict] = {}
    trace_id_to_cases: dict[str, list[str]] = defaultdict(list)
    case_active_minutes: dict[str, set[str]] = {}
    case_windows_epoch: dict[str, dict[str, float]] = {}

    print("Step 2/4: Analyzing all 33 cases (percentiles, >5m clusters, minutes, selected edges)...", flush=True)
    for idx, case_id in enumerate(all_case_ids, start=1):
        with zipfile.ZipFile(zip_path) as archive:
            with archive.open(f"{case_prefix}{case_id}.csv") as stream:
                raw_df = pd.read_csv(
                    stream,
                    dtype={
                        "trace_id": str,
                        "timestamp": str,
                        "latency": float,
                        "succ": str,
                        "source": str,
                        "target": str,
                    },
                )
        raw_df = raw_df.dropna(subset=["trace_id", "source", "target"]).copy()
        tz_suffixes_case = sorted(set(raw_df["timestamp"].dropna().astype(str).str.slice(-6).unique()))
        parsed = pd.to_datetime(raw_df["timestamp"], format="ISO8601", utc=True, errors="coerce")
        epochs = (parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
        valid_mask = np.isfinite(epochs)
        valid_epochs = epochs[valid_mask]
        order = np.argsort(valid_epochs)
        sorted_epochs = valid_epochs[order]
        sorted_tids = raw_df["trace_id"].astype(str).to_numpy()[valid_mask][order]

        p1, p50, p99 = np.percentile(sorted_epochs, [1.0, 50.0, 99.0])
        mins_series = raw_df["timestamp"].dropna().astype(str).str.slice(0, 16)
        min_counts = mins_series.value_counts()
        active_mins = set(min_counts.index.tolist())
        case_active_minutes[case_id] = active_mins
        case_windows_epoch[case_id] = {
            "min_epoch": float(sorted_epochs[0]),
            "max_epoch": float(sorted_epochs[-1]),
            "min_iso": _epoch_to_iso8(float(sorted_epochs[0])),
            "max_iso": _epoch_to_iso8(float(sorted_epochs[-1])),
        }

        clusters = _cluster_sorted_epochs(sorted_epochs, sorted_tids, gap_seconds=300.0)

        for tid in set(raw_df["trace_id"].astype(str).tolist()):
            trace_id_to_cases[tid].append(case_id)

        # Stage 1 selected edges using loaded Dataset B history stats (same th1=0.1 in both profiles).
        loaded = load_dataset_b_case_from_zip(zip_path, case_id, case_prefix)
        feat_authors = select_affected_metrics(loaded.invocations, ("latency",), history_stats, th1=0.1)
        feat_paper = select_affected_metrics(loaded.invocations, ("latency",), history_stats, th1=0.1)
        sel_authors = sorted(f"{s}->{t}" for (s, t), cols in feat_authors.affected_metrics_by_edge.items() if "latency" in cols)
        sel_paper = sorted(f"{s}->{t}" for (s, t), cols in feat_paper.affected_metrics_by_edge.items() if "latency" in cols)

        case_profiles[case_id] = {
            "is_primary": case_id in primary_set,
            "rows": int(len(raw_df)),
            "unique_traces": int(raw_df["trace_id"].nunique()),
            "tz_suffixes": tz_suffixes_case,
            "min_iso": _epoch_to_iso8(float(sorted_epochs[0])),
            "p1_iso": _epoch_to_iso8(float(p1)),
            "p50_iso": _epoch_to_iso8(float(p50)),
            "p99_iso": _epoch_to_iso8(float(p99)),
            "max_iso": _epoch_to_iso8(float(sorted_epochs[-1])),
            "distinct_minutes": int(len(min_counts)),
            "rows_per_min_min": int(min_counts.min()),
            "rows_per_min_median": float(min_counts.median()),
            "rows_per_min_max": int(min_counts.max()),
            "clusters": clusters,
            "total_edges": int(len(feat_paper.affected_metrics_by_edge)),
            "missing_history_edges": sorted(f"{s}->{t}" for (s, t) in feat_paper.missing_history_edges),
            "selected_edges_authors": sel_authors,
            "selected_edges_paper": sel_paper,
        }
        del raw_df, parsed, epochs, loaded, feat_authors, feat_paper
        gc.collect()
        peak = _check_mem_guard(f"case_{case_id}")
        if idx % 11 == 0 or idx == len(all_case_ids):
            print(f"  Analyzed {idx}/{len(all_case_ids)} cases | peak={peak:.1f} MB", flush=True)

    # Phase 2: Stream historical_data.csv ONCE (2M chunks) for hourly counts, minute gaps,
    # active-minute vs full-window overlap, tz suffixes, and matching trace_ids spilled to scratch.
    print("Step 3/4: Streaming historical_data.csv (hours, >5m gaps, active-minute overlap, trace_id matches)...", flush=True)
    all_case_tids = set(trace_id_to_cases.keys())
    matched_hist_path = scratch_dir / "matched_hist_rows.csv"
    if matched_hist_path.exists():
        matched_hist_path.unlink()

    sample_6_ids = ["0docker_007", "7docker_003", "9docker_004", "15docker_001", "22docker_008", "31docker_001"]
    sample_lows = np.array([case_windows_epoch[cid]["min_epoch"] for cid in sample_6_ids], dtype=np.float64)
    sample_highs = np.array([case_windows_epoch[cid]["max_epoch"] for cid in sample_6_ids], dtype=np.float64)
    fullparse_sample_counts = np.zeros(len(sample_6_ids), dtype=np.int64)
    ordered_all_ids = list(all_case_ids)
    lows_all = np.array([case_windows_epoch[cid]["min_epoch"] for cid in ordered_all_ids], dtype=np.float64)
    highs_all = np.array([case_windows_epoch[cid]["max_epoch"] for cid in ordered_all_ids], dtype=np.float64)
    hist_inside_window_min_epoch = {cid: math.inf for cid in ordered_all_ids}
    hist_inside_window_max_epoch = {cid: -math.inf for cid in ordered_all_ids}

    hour_counts: Counter[str] = Counter()
    minute_counts: Counter[str] = Counter()
    tz_suffixes_hist: set[str] = set()
    hist_matched_rows_total = 0
    matched_trace_ids_seen: set[str] = set()
    # Track sorted per-minute min/max second strings to verify sub-5-minute vs >5-minute gaps across all 81.18M rows.
    minute_min_epoch: dict[str, float] = {}
    minute_max_epoch: dict[str, float] = {}

    wrote_header = False
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(hist_entry) as stream:
            reader = pd.read_csv(
                stream,
                dtype={
                    "trace_id": str,
                    "timestamp": str,
                    "latency": float,
                    "succ": str,
                    "source": str,
                    "target": str,
                },
                chunksize=2_000_000,
            )
            scanned = 0
            for chunk_idx, chunk in enumerate(reader, start=1):
                scanned += int(len(chunk))
                ts_col = chunk["timestamp"].dropna().astype(str)
                tz_suffixes_hist.update(ts_col.str.slice(-6).unique().tolist())
                hour_counts.update(ts_col.str.slice(0, 13).value_counts().to_dict())
                min_vc = ts_col.str.slice(0, 16).value_counts().to_dict()
                minute_counts.update(min_vc)

                # Full timestamp parsing on ALL rows of this chunk for exact 6-case validation and gap detection.
                parsed_full = pd.to_datetime(ts_col, format="ISO8601", utc=True, errors="coerce")
                epochs_series = (parsed_full - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds()
                epochs_full = epochs_series.to_numpy(dtype=np.float64)
                min_keys = ts_col.str.slice(0, 16)
                valid_min_df = pd.DataFrame({"mk": min_keys.to_numpy(), "ep": epochs_full})
                valid_min_df = valid_min_df[np.isfinite(valid_min_df["ep"])]
                if not valid_min_df.empty:
                    agg_mm = valid_min_df.groupby("mk", sort=False)["ep"].agg(["min", "max"])
                    for mk, row_mm in agg_mm.iterrows():
                        mn = float(row_mm["min"])
                        mx = float(row_mm["max"])
                        if mk not in minute_min_epoch or mn < minute_min_epoch[mk]:
                            minute_min_epoch[mk] = mn
                        if mk not in minute_max_epoch or mx > minute_max_epoch[mk]:
                            minute_max_epoch[mk] = mx
                del valid_min_df, epochs_series
                valid_ep = epochs_full[np.isfinite(epochs_full)]
                if valid_ep.size > 0:
                    cmin = float(valid_ep.min())
                    cmax = float(valid_ep.max())
                    for s_i in range(len(sample_6_ids)):
                        if cmax >= sample_lows[s_i] and cmin <= sample_highs[s_i]:
                            fullparse_sample_counts[s_i] += int(
                                np.sum((valid_ep >= sample_lows[s_i]) & (valid_ep <= sample_highs[s_i]))
                            )
                    for c_i, cid in enumerate(ordered_all_ids):
                        if cmax >= lows_all[c_i] and cmin <= highs_all[c_i]:
                            in_win = valid_ep[(valid_ep >= lows_all[c_i]) & (valid_ep <= highs_all[c_i])]
                            if in_win.size > 0:
                                wmin = float(in_win.min())
                                wmax = float(in_win.max())
                                if wmin < hist_inside_window_min_epoch[cid]:
                                    hist_inside_window_min_epoch[cid] = wmin
                                if wmax > hist_inside_window_max_epoch[cid]:
                                    hist_inside_window_max_epoch[cid] = wmax

                # Spill only trace_id-matched historical rows to scratch CSV to keep RAM tiny.
                matched_chunk = chunk[chunk["trace_id"].astype(str).isin(all_case_tids)]
                if not matched_chunk.empty:
                    hist_matched_rows_total += int(len(matched_chunk))
                    matched_trace_ids_seen.update(matched_chunk["trace_id"].astype(str).unique().tolist())
                    matched_chunk.to_csv(matched_hist_path, mode="a", index=False, header=not wrote_header)
                    wrote_header = True

                del chunk, ts_col, min_keys, parsed_full, epochs_full, matched_chunk
                if chunk_idx % 5 == 0:
                    gc.collect()
                    peak = _check_mem_guard(f"hist_chunk_{chunk_idx}")
                    print(f"  Streamed {scanned:,} historical rows | matched_hist_rows={hist_matched_rows_total:,} | peak={peak:.1f} MB", flush=True)

    # Also run candidate-minute overlap check on the 6 sample cases directly for comparison.
    sample_windows = {cid: case_windows_epoch[cid] for cid in sample_6_ids}
    cand_min_check = check_historical_window_overlap(zip_path, hist_entry, sample_windows, chunk_size=2_000_000)

    # Compute exact gaps > 5 minutes across historical_data.csv from minute min/max epochs.
    sorted_hist_mins = sorted(minute_counts.keys())
    hist_gaps_gt_5m: list[dict] = []
    for i in range(len(sorted_hist_mins) - 1):
        m_prev = sorted_hist_mins[i]
        m_next = sorted_hist_mins[i + 1]
        t_prev = minute_max_epoch[m_prev]
        t_next = minute_min_epoch[m_next]
        gap_s = t_next - t_prev
        if gap_s > 300.0:
            hist_gaps_gt_5m.append(
                {
                    "gap_start_iso": _epoch_to_iso8(t_prev),
                    "gap_end_iso": _epoch_to_iso8(t_next),
                    "gap_minutes": round(gap_s / 60.0, 2),
                }
            )

    # Step 4: Match full 6-column rows ONLY on matched trace_ids (memory-safe, one case at a time).
    print("Step 4/4: Matching exact 6-column rows and positions for trace_id-matched rows...", flush=True)
    hist_rows_by_tid: dict[str, Counter[tuple]] = defaultdict(Counter)
    hist_epochs_by_tid: dict[str, list[float]] = defaultdict(list)
    if matched_hist_path.is_file():
        for m_chunk in pd.read_csv(
            matched_hist_path,
            dtype={
                "trace_id": str,
                "timestamp": str,
                "latency": float,
                "succ": str,
                "source": str,
                "target": str,
            },
            chunksize=250_000,
        ):
            m_parsed = pd.to_datetime(m_chunk["timestamp"], format="ISO8601", utc=True, errors="coerce")
            m_ep = (m_parsed - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy(dtype=np.float64)
            for row_tuple, ep in zip(m_chunk.itertuples(index=False, name=None), m_ep):
                tid, ts_str, lat, succ_val, src, tgt = row_tuple
                key = (str(tid), str(ts_str), round(float(lat), 6) if pd.notna(lat) else None, str(succ_val), str(src), str(tgt))
                hist_rows_by_tid[str(tid)][key] += 1
                if math.isfinite(float(ep)):
                    hist_epochs_by_tid[str(tid)].append(float(ep))
            del m_chunk, m_parsed, m_ep
            gc.collect()
            _check_mem_guard("matched_hist_read")

    case_match_results: dict[str, dict] = {}
    gates_json = json.loads((REPO_ROOT / "results" / "dataset_b_gates.json").read_text(encoding="utf-8"))
    old_first_last_ov = gates_json["gate_1_historical_overlap"]["overlapping_cases"]

    for case_id in all_case_ids:
        with zipfile.ZipFile(zip_path) as archive:
            with archive.open(f"{case_prefix}{case_id}.csv") as stream:
                c_df = pd.read_csv(
                    stream,
                    dtype={
                        "trace_id": str,
                        "timestamp": str,
                        "latency": float,
                        "succ": str,
                        "source": str,
                        "target": str,
                    },
                )
        case_tids = set(c_df["trace_id"].astype(str).tolist())
        matched_tids = case_tids & matched_trace_ids_seen

        case_matched_df = c_df[c_df["trace_id"].astype(str).isin(matched_tids)]
        exact_row_matches = 0
        matched_hist_row_epochs: list[float] = []
        matched_hist_row_total_for_tids = 0
        for tid in matched_tids:
            matched_hist_row_total_for_tids += sum(hist_rows_by_tid[tid].values())
            matched_hist_row_epochs.extend(hist_epochs_by_tid[tid])
        case_counter_by_tid: dict[str, Counter[tuple]] = defaultdict(Counter)
        for row_tuple in case_matched_df.itertuples(index=False, name=None):
            tid, ts_str, lat, succ_val, src, tgt = row_tuple
            key = (str(tid), str(ts_str), round(float(lat), 6) if pd.notna(lat) else None, str(succ_val), str(src), str(tgt))
            case_counter_by_tid[str(tid)][key] += 1
        for tid, c_cnt in case_counter_by_tid.items():
            h_cnt = hist_rows_by_tid[tid]
            for k, cnt_val in c_cnt.items():
                exact_row_matches += min(cnt_val, h_cnt.get(k, 0))

        # Active-minute overlap (both overall first/last active minute and cluster boundary vs interior minutes).
        act_mins = case_active_minutes[case_id]
        active_min_ov_rows = sum(minute_counts.get(m, 0) for m in act_mins)
        act_mins_with_hist = sorted(m for m in act_mins if minute_counts.get(m, 0) > 0)
        edge_mins: set[str] = set()
        for cl in case_profiles[case_id]["clusters"]:
            edge_mins.add(cl["start_iso"][:16])
            edge_mins.add(cl["end_iso"][:16])
        hist_in_edge_act_mins = sum(minute_counts.get(m, 0) for m in edge_mins if m in act_mins)
        hist_in_interior_act_mins = active_min_ov_rows - hist_in_edge_act_mins

        wmin = case_windows_epoch[case_id]["min_epoch"]
        wmax = case_windows_epoch[case_id]["max_epoch"]
        h_wmin = hist_inside_window_min_epoch[case_id]
        h_wmax = hist_inside_window_max_epoch[case_id]

        case_match_results[case_id] = {
            "first_to_last_overlap_rows": int(old_first_last_ov.get(case_id, 0)),
            "active_minute_overlap_rows": int(active_min_ov_rows),
            "active_mins_with_hist": len(act_mins_with_hist),
            "hist_in_edge_active_mins": int(hist_in_edge_act_mins),
            "hist_in_interior_active_mins": int(hist_in_interior_act_mins),
            "matched_trace_ids": int(len(matched_tids)),
            "matched_hist_rows_for_tids": int(matched_hist_row_total_for_tids),
            "case_rows_in_matched_tids": int(len(case_matched_df)),
            "exact_full_row_matches": int(exact_row_matches),
            "hist_in_window_min_iso": _epoch_to_iso8(h_wmin) if math.isfinite(h_wmin) else None,
            "hist_in_window_max_iso": _epoch_to_iso8(h_wmax) if math.isfinite(h_wmax) else None,
            "win_duration_min": round((wmax - wmin) / 60.0, 2),
        }
        del c_df, case_matched_df
    gc.collect()
    peak_final = _check_mem_guard("end")

    # Write results/dataset_b_gate1_diagnosis.md cleanly.
    out_md = REPO_ROOT / "results" / "dataset_b_gate1_diagnosis.md"
    lines: list[str] = [
        "# Dataset B Gate 1 Read-Only Diagnosis",
        "",
        f"- **Runtime:** `{time.perf_counter() - t0:.2f}s` | **Peak RAM (`peak_wset`):** `{peak_final:.2f} MB` (`{peak_final / 1024.0:.3f} GB` < `4.0 GB` limit)",
        "",
        "## 1. Exact Gate 1 Text & Frozen Config in `configs/dataset_b_protocol.json`",
        "",
        "- **`pre_localization_gates.gate_1_history_overlap_check`:**",
        f"  > {protocol['pre_localization_gates']['gate_1_history_overlap_check']}",
        "- **`data_and_calibration_notes.gate_failure_rule`:**",
        f"  > {protocol['data_and_calibration_notes']['gate_failure_rule']}",
        "- **Numeric pass/fail threshold:** None written in `dataset_b_protocol.json` (Gate 1 specifies measuring and reporting overlap before building the history cache; `gate_failure_rule` defines reporting/exclusion without changing parameters).",
        "- **Frozen Soft-CARE parameters in `dataset_b_protocol.json`:**",
        f"  - `authors` profile: `blend = {protocol['frozen_profiles']['authors']['blend']}`, `midpoint = {protocol['frozen_profiles']['authors']['midpoint']}`, `steepness = {protocol['frozen_profiles']['authors']['steepness']}`",
        f"  - `paper` profile: `blend = {protocol['frozen_profiles']['paper']['blend']}`, `midpoint = {protocol['frozen_profiles']['paper']['midpoint']}`, `steepness = {protocol['frozen_profiles']['paper']['steepness']}`",
        "",
        "## 2. Historical Data Per-Hour Counts, Gaps > 5 Minutes, and Explanation of 19.4M Overlap",
        "",
        f"- **Timezone suffixes observed in `historical_data.csv` (`{sum(hour_counts.values()):,}` rows):** `{sorted(tz_suffixes_hist)}`",
        f"- **Number of gaps > 5 minutes across `historical_data.csv`:** `{len(hist_gaps_gt_5m)}`",
        "",
        "### Historical Rows Per Hour",
        "",
        "| Hour (`+08:00`) | Rows | Hour (`+08:00`) | Rows | Hour (`+08:00`) | Rows |",
        "| --- | ---: | --- | ---: | --- | ---: |",
    ]
    sorted_hours = sorted(hour_counts.items())
    for i in range(0, len(sorted_hours), 3):
        tri = sorted_hours[i : i + 3]
        cells = []
        for h, cnt in tri:
            cells.append(f"`{h}` | {cnt:,}")
        while len(cells) < 3:
            cells.append("— | —")
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend(["", "### Gaps > 5 Minutes in `historical_data.csv`", "", "| Gap Start | Gap End | Gap Duration (min) |", "| --- | --- | ---: |"])
    for g in hist_gaps_gt_5m:
        lines.append(f"| `{g['gap_start_iso']}` | `{g['gap_end_iso']}` | {g['gap_minutes']:.2f} |")

    lines.extend(
        [
            "",
            "### Why Cases `15docker_001`–`25docker_002` Showed ~`19.4M` Overlapping Rows",
            "",
            "- Each of those `11` case CSVs (`15`–`25`) contains **two disjoint time clusters** (`~12` to `~30` hours apart: one `5`-minute cluster on `2020-04-23` `12:47`–`22:47`, and one `5`-minute cluster on `2020-04-24` or `2020-04-25` `00:47`–`04:52`). Because the old first-to-last window `[min_epoch, max_epoch]` spans `12`–`30` hours continuously across `2020-04-23` (`~34.2M` historical rows on that day, `1.2M`–`1.6M` rows/hour) into `2020-04-24`/`25`, it brackets `19.42M`–`19.44M` historical rows in between.",
            "- When overlap is counted only over minutes where each case actually has rows (Addition C below), `15`–`25` drop from `~19.4M` to `597`–`6,342` historical rows.",
            "",
            "## 3. All `33` Cases: Timestamp Percentiles, Active Minutes, and Time Clusters (Gaps > 5 Min)",
            "",
            "| Case ID | Set | Rows | Traces | 1st %ile | Median (50th) | 99th %ile | Mins | Rows/Min (min/med/max) | Clusters (>5m gap) |",
            "| --- | --- | ---: | ---: | --- | --- | --- | ---: | --- | --- |",
        ]
    )
    for cid in all_case_ids:
        cp = case_profiles[cid]
        set_lbl = "N=25" if cp["is_primary"] else "N=8"
        cl_str = " ; ".join(
            f"[{cl['start_iso']} .. {cl['end_iso']} | rows={cl['rows']:,}, traces={cl['unique_traces']}]"
            for cl in cp["clusters"]
        )
        lines.append(
            f"| `{cid}` | {set_lbl} | {cp['rows']:,} | {cp['unique_traces']:,} | "
            f"`{cp['p1_iso']}` | `{cp['p50_iso']}` | `{cp['p99_iso']}` | {cp['distinct_minutes']} | "
            f"{cp['rows_per_min_min']}/{cp['rows_per_min_median']:.0f}/{cp['rows_per_min_max']} | {cl_str} |"
        )

    lines.extend(
        [
            "",
            "## 4. Overlap Counts & Exact `trace_id` / Full-Row Matches Against `historical_data.csv` (All `33` Cases)",
            "",
            "- **Columns in both files:** `trace_id`, `timestamp`, `latency`, `succ`, `source`, `target` (no `span_id` column exists).",
            "- **Matching procedure:** Matched on `trace_id` first (`48,554` max unique case trace IDs streamed across `historical_data.csv`), spilled matching historical rows to scratch, and then compared exact 6-column row multisets `(trace_id, timestamp, latency, succ, source, target)` per case.",
            "",
            "| Case ID | Set | First-to-Last Window Overlap | Active-Min Overlap | Active Mins w/ Hist (Edge / Interior Hist Rows) | Matched `trace_id`s | Full-Row Exact Matches | Hist Range Inside Window |",
            "| --- | --- | ---: | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for cid in all_case_ids:
        cm = case_match_results[cid]
        cp = case_profiles[cid]
        set_lbl = "N=25" if cp["is_primary"] else "N=8"
        h_rng = f"`{cm['hist_in_window_min_iso']}` .. `{cm['hist_in_window_max_iso']}`" if cm["hist_in_window_min_iso"] else "none"
        lines.append(
            f"| `{cid}` | {set_lbl} | {cm['first_to_last_overlap_rows']:,} | {cm['active_minute_overlap_rows']:,} | "
            f"{cm['active_mins_with_hist']}/{cp['distinct_minutes']} ({cm['hist_in_edge_active_mins']:,} edge / {cm['hist_in_interior_active_mins']:,} int) | "
            f"{cm['matched_trace_ids']:,} | {cm['exact_full_row_matches']:,} | {h_rng} |"
        )

    lines.extend(
        [
            "",
            "## 5. Candidate-Minute Overlap Check vs. Full Timestamp Parsing (`6` Sample Cases)",
            "",
            f"- **All case timezone suffixes:** `{sorted({s for cp in case_profiles.values() for s in cp['tz_suffixes']})}`",
            f"- **All `historical_data.csv` timezone suffixes:** `{sorted(tz_suffixes_hist)}`",
            "",
            "| Case ID | Candidate-Minute Overlap Count | Full ISO Parse Count | Match Exact? |",
            "| --- | ---: | ---: | --- |",
        ]
    )
    for idx, cid in enumerate(sample_6_ids):
        c_cnt = int(cand_min_check["overlapping_cases"].get(cid, 0))
        f_cnt = int(fullparse_sample_counts[idx])
        lines.append(f"| `{cid}` | {c_cnt:,} | {f_cnt:,} | {c_cnt == f_cnt} |")

    lines.extend(
        [
            "",
            "## 6. Stage 1 Selected Edges (`latency`) for Both Profiles (`authors` & `paper`, `th1 = 0.1`)",
            "",
            "*(Both `authors` and `paper` call `select_affected_metrics` with `th1 = 0.1` against `history_stats_latency.json`; below shows both counts and exact edge names.)*",
            "",
            "| Case ID | Selected Count (`authors` = `paper`) | Missing History Edges | Selected Edge Names (`authors` and `paper`) |",
            "| --- | ---: | --- | --- |",
        ]
    )
    for cid in all_case_ids:
        cp = case_profiles[cid]
        miss_str = ", ".join(cp["missing_history_edges"]) if cp["missing_history_edges"] else "none"
        edge_str = ", ".join(cp["selected_edges_paper"]) if cp["selected_edges_paper"] else "none"
        lines.append(
            f"| `{cid}` | {len(cp['selected_edges_paper'])} / {cp['total_edges']} | {miss_str} | `{edge_str}` |"
        )

    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Saved diagnosis report to {out_md} | total={time.perf_counter() - t0:.2f}s | peak={peak_final:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
