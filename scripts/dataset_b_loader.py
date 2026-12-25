"""Zip-streaming loader and history cache builder for Dataset B (CSV traces)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import gc
import json
import math
from pathlib import Path
import re
from typing import Any
import zipfile

import numpy as np
import pandas as pd

from care_rca.data_loader import FaultCaseSummary, LoadedFaultCase
from care_rca.history_cache import EDGE_KEY_SEPARATOR, EdgeMetricStats, compute_std_floor

DATASET_B_METRICS: tuple[str, ...] = ("latency",)
DEFAULT_CHUNK_SIZE = 2_000_000


def parse_dataset_b_root_causes(case_id: str) -> tuple[str, ...]:
    """Extract the ground-truth docker name from a Dataset B case identifier."""
    match = re.match(r"^\d+(.*)$", case_id)
    if match is None or not match.group(1):
        raise ValueError(f"Could not parse ground-truth root cause from case_id: {case_id}")
    return (match.group(1),)


def _parse_iso_timestamps_epoch(raw_timestamps: pd.Series) -> pd.Series:
    """Parse ISO-8601 datetime strings with timezone into float Unix epoch seconds."""
    parsed = pd.to_datetime(raw_timestamps, format="ISO8601", utc=True, errors="coerce")
    epoch_origin = pd.Timestamp("1970-01-01", tz="UTC")
    return (parsed - epoch_origin).dt.total_seconds().astype(float)


def load_dataset_b_case_from_zip(
    zip_path: Path,
    case_id: str,
    case_zip_prefix: str = "B/PreparedData/",
) -> LoadedFaultCase:
    """Load one Dataset B fault-case CSV directly from B.zip into LoadedFaultCase."""
    entry_name = f"{case_zip_prefix}{case_id}.csv"
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(entry_name) as csv_stream:
            raw_df = pd.read_csv(
                csv_stream,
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
    invocations_df = pd.DataFrame(
        {
            "trace_id": raw_df["trace_id"].astype(str),
            # Dataset B has no trace-level ground-truth anomaly label; keep neutral 0 placeholder.
            "dataset_label": np.zeros(len(raw_df), dtype=int),
            "source": raw_df["source"].astype(str),
            "target": raw_df["target"].astype(str),
            "timestamp": _parse_iso_timestamps_epoch(raw_df["timestamp"]),
            "latency": pd.to_numeric(raw_df["latency"], errors="coerce"),
            "succ": raw_df["succ"].astype(str),
        }
    )

    services = tuple(
        sorted(set(invocations_df["source"].tolist()) | set(invocations_df["target"].tolist()))
    )
    trace_count = int(invocations_df["trace_id"].nunique())
    summary = FaultCaseSummary(
        case_id=case_id,
        category="dataset_b",
        trace_count=trace_count,
        abnormal_trace_count=0,
        services=services,
        metrics=DATASET_B_METRICS,
        true_root_causes=parse_dataset_b_root_causes(case_id),
    )
    return LoadedFaultCase(summary=summary, invocations=invocations_df)


def collect_case_time_windows_from_zip(
    zip_path: Path,
    case_ids: list[str],
    case_zip_prefix: str = "B/PreparedData/",
) -> dict[str, dict[str, Any]]:
    """Compute min/max Unix epoch and ISO timestamps for each Dataset B fault window."""
    windows: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(zip_path) as archive:
        for case_id in case_ids:
            entry_name = f"{case_zip_prefix}{case_id}.csv"
            with archive.open(entry_name) as csv_stream:
                ts_df = pd.read_csv(csv_stream, usecols=["timestamp"], dtype={"timestamp": str})
            epochs = _parse_iso_timestamps_epoch(ts_df["timestamp"])
            min_idx = int(epochs.idxmin())
            max_idx = int(epochs.idxmax())
            windows[case_id] = {
                "min_epoch": float(epochs.iloc[min_idx]),
                "max_epoch": float(epochs.iloc[max_idx]),
                "min_iso": str(ts_df["timestamp"].iloc[min_idx]),
                "max_iso": str(ts_df["timestamp"].iloc[max_idx]),
                "rows": int(len(ts_df)),
            }
            del ts_df, epochs
            gc.collect()
    return windows


def _candidate_plus8_minutes(case_windows: dict[str, dict[str, Any]]) -> set[str]:
    """Build exact +08:00 YYYY-MM-DD HH:MM minute prefixes covering all fault windows."""
    tz_plus8 = timezone(timedelta(hours=8))
    minutes: set[str] = set()
    for win in case_windows.values():
        start_sec = int(math.floor(float(win["min_epoch"]))) - 60
        end_sec = int(math.ceil(float(win["max_epoch"]))) + 60
        for sec in range(start_sec - (start_sec % 60), end_sec + 60, 60):
            minutes.add(datetime.fromtimestamp(sec, tz=tz_plus8).strftime("%Y-%m-%d %H:%M"))
    return minutes


def check_historical_window_overlap(
    zip_path: Path,
    historical_entry: str,
    case_windows: dict[str, dict[str, Any]],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, Any]:
    """Stream historical timestamps from zip and test overlap with every fault window."""
    ordered_ids = sorted(case_windows)
    lows = np.array([case_windows[cid]["min_epoch"] for cid in ordered_ids], dtype=np.float64)
    highs = np.array([case_windows[cid]["max_epoch"] for cid in ordered_ids], dtype=np.float64)
    overlap_counts = np.zeros(len(ordered_ids), dtype=np.int64)
    candidate_minutes = _candidate_plus8_minutes(case_windows)

    hist_min_epoch = math.inf
    hist_max_epoch = -math.inf
    hist_min_iso = ""
    hist_max_iso = ""
    total_rows = 0

    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(historical_entry) as csv_stream:
            reader = pd.read_csv(
                csv_stream,
                usecols=["timestamp"],
                dtype={"timestamp": str},
                chunksize=chunk_size,
            )
            for chunk_idx, chunk in enumerate(reader, start=1):
                ts_series = chunk["timestamp"].dropna()
                total_rows += int(len(chunk))
                if ts_series.empty:
                    continue

                is_plus8 = ts_series.str.endswith("+08:00")
                if bool(is_plus8.all()):
                    sec_col = ts_series.str.slice(0, 19)
                    min_sec = sec_col.min()
                    max_sec = sec_col.max()
                    min_col = ts_series.str.slice(0, 16)
                    need_parse = (
                        (sec_col == min_sec)
                        | (sec_col == max_sec)
                        | min_col.isin(candidate_minutes)
                    )
                    subset_ts = ts_series.loc[need_parse]
                else:
                    subset_ts = ts_series

                epochs = _parse_iso_timestamps_epoch(subset_ts).to_numpy(dtype=np.float64)
                valid_mask = np.isfinite(epochs)
                valid_epochs = epochs[valid_mask]

                if valid_epochs.size > 0:
                    cmin_pos = int(np.argmin(valid_epochs))
                    cmax_pos = int(np.argmax(valid_epochs))
                    valid_isos = subset_ts.iloc[valid_mask]
                    cmin_val = float(valid_epochs[cmin_pos])
                    cmax_val = float(valid_epochs[cmax_pos])
                    if cmin_val < hist_min_epoch:
                        hist_min_epoch = cmin_val
                        hist_min_iso = str(valid_isos.iloc[cmin_pos])
                    if cmax_val > hist_max_epoch:
                        hist_max_epoch = cmax_val
                        hist_max_iso = str(valid_isos.iloc[cmax_pos])

                    # Check only candidate-window rows against exact microsecond window bounds.
                    for idx in range(len(ordered_ids)):
                        if cmax_val < lows[idx] or cmin_val > highs[idx]:
                            continue
                        overlap_counts[idx] += int(
                            np.sum((valid_epochs >= lows[idx]) & (valid_epochs <= highs[idx]))
                        )

                if chunk_idx % 5 == 0:
                    print(f"  Gate 1 overlap scan: {total_rows:,} historical rows...", flush=True)
                    gc.collect()

    overlapping_cases = {
        ordered_ids[idx]: int(overlap_counts[idx])
        for idx in range(len(ordered_ids))
        if overlap_counts[idx] > 0
    }
    return {
        "total_historical_rows": total_rows,
        "historical_min_epoch": hist_min_epoch if math.isfinite(hist_min_epoch) else None,
        "historical_max_epoch": hist_max_epoch if math.isfinite(hist_max_epoch) else None,
        "historical_min_iso": hist_min_iso,
        "historical_max_iso": hist_max_iso,
        "overlapping_case_count": len(overlapping_cases),
        "overlapping_cases": overlapping_cases,
    }


def _accumulate_welford_pass(
    zip_path: Path,
    historical_entry: str,
    chunk_size: int,
) -> dict[tuple[str, str], list[float]]:
    """Pass 1: compute online (count, mean, m2) per (source, target) for latency."""
    state: dict[tuple[str, str], list[float]] = {}
    scanned_rows = 0
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(historical_entry) as csv_stream:
            reader = pd.read_csv(
                csv_stream,
                usecols=["source", "target", "latency"],
                dtype={"source": "category", "target": "category", "latency": "float64"},
                chunksize=chunk_size,
            )
            for chunk_idx, chunk in enumerate(reader, start=1):
                scanned_rows += int(len(chunk))
                chunk = chunk.dropna(subset=["source", "target", "latency"])
                if not chunk.empty:
                    grouped = chunk.groupby(["source", "target"], sort=False, observed=True)["latency"]
                    for (src, tgt), grp in grouped:
                        vals = grp.to_numpy(dtype=np.float64)
                        vals = vals[np.isfinite(vals)]
                        n_b = float(vals.size)
                        if n_b == 0.0:
                            continue
                        mean_b = float(np.mean(vals))
                        m2_b = float(np.sum((vals - mean_b) ** 2))
                        edge_key = (str(src), str(tgt))
                        acc = state.get(edge_key)
                        if acc is None:
                            state[edge_key] = [n_b, mean_b, m2_b]
                        else:
                            # Parallel Chan-Golub-LeVeque merge avoids per-row Python loops across 81M rows.
                            n_a, mean_a, m2_a = acc
                            n_ab = n_a + n_b
                            delta = mean_b - mean_a
                            acc[0] = n_ab
                            acc[1] = mean_a + delta * (n_b / n_ab)
                            acc[2] = m2_a + m2_b + (delta * delta) * (n_a * n_b / n_ab)
                if chunk_idx % 5 == 0:
                    print(f"  History Pass 1 (Welford): {scanned_rows:,} rows...", flush=True)
                    gc.collect()
    return state


def _accumulate_mad_pass(
    zip_path: Path,
    historical_entry: str,
    mean_by_edge: dict[tuple[str, str], float],
    chunk_size: int,
) -> dict[tuple[str, str], float]:
    """Pass 2: compute sum(|latency - historical_mean|) per (source, target)."""
    abs_sums: dict[tuple[str, str], float] = {}
    scanned_rows = 0
    with zipfile.ZipFile(zip_path) as archive:
        with archive.open(historical_entry) as csv_stream:
            reader = pd.read_csv(
                csv_stream,
                usecols=["source", "target", "latency"],
                dtype={"source": "category", "target": "category", "latency": "float64"},
                chunksize=chunk_size,
            )
            for chunk_idx, chunk in enumerate(reader, start=1):
                scanned_rows += int(len(chunk))
                chunk = chunk.dropna(subset=["source", "target", "latency"])
                if not chunk.empty:
                    for (src, tgt), grp in chunk.groupby(["source", "target"], sort=False, observed=True)["latency"]:
                        edge_key = (str(src), str(tgt))
                        mean_val = mean_by_edge.get(edge_key)
                        if mean_val is None:
                            continue
                        vals = grp.to_numpy(dtype=np.float64)
                        vals = vals[np.isfinite(vals)]
                        if vals.size == 0:
                            continue
                        abs_sums[edge_key] = abs_sums.get(edge_key, 0.0) + float(
                            np.sum(np.abs(vals - mean_val))
                        )
                if chunk_idx % 5 == 0:
                    print(f"  History Pass 2 (MAD): {scanned_rows:,} rows...", flush=True)
                    gc.collect()
    return abs_sums


def build_dataset_b_history_stats_from_zip(
    zip_path: Path,
    historical_entry: str = "B/PreparedData/historical_data.csv",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[tuple[str, str], dict[str, EdgeMetricStats]]:
    """Compute latency EdgeMetricStats per edge in two streaming passes from B.zip."""
    welford_state = _accumulate_welford_pass(zip_path, historical_entry, chunk_size)
    mean_by_edge = {edge_key: acc[1] for edge_key, acc in welford_state.items()}
    abs_sums = _accumulate_mad_pass(zip_path, historical_entry, mean_by_edge, chunk_size)

    history_stats: dict[tuple[str, str], dict[str, EdgeMetricStats]] = {}
    for edge_key, (count_f, mean_val, m2_val) in welford_state.items():
        count = int(count_f)
        if count <= 0:
            continue
        std_val = math.sqrt(max(0.0, m2_val) / count)
        floored_std = compute_std_floor(mean_val, std_val)
        mad_val = abs_sums.get(edge_key, 0.0) / count
        alpha_ref = mad_val / floored_std
        history_stats[edge_key] = {
            "latency": EdgeMetricStats(
                count=count,
                mean=mean_val,
                std=std_val,
                floored_std=floored_std,
                alpha_reference=alpha_ref,
            )
        }
    return history_stats


def load_or_build_dataset_b_history_cache(
    zip_path: Path,
    cache_path: Path,
    historical_entry: str = "B/PreparedData/historical_data.csv",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[tuple[str, str], dict[str, EdgeMetricStats]]:
    """Load cached Dataset B latency history stats JSON or build them streaming from B.zip."""
    if cache_path.is_file():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        loaded: dict[tuple[str, str], dict[str, EdgeMetricStats]] = {}
        for flat_key, metric_map in payload["edges"].items():
            src, tgt = flat_key.split(EDGE_KEY_SEPARATOR, maxsplit=1)
            loaded[(src, tgt)] = {
                m_name: EdgeMetricStats(**vals) for m_name, vals in metric_map.items()
            }
        return loaded

    stats = build_dataset_b_history_stats_from_zip(zip_path, historical_entry, chunk_size)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = {
        "metrics": ["latency"],
        "edge_count": len(stats),
        "edges": {
            f"{src}{EDGE_KEY_SEPARATOR}{tgt}": {
                m_name: {
                    "count": st.count,
                    "mean": st.mean,
                    "std": st.std,
                    "floored_std": st.floored_std,
                    "alpha_reference": st.alpha_reference,
                }
                for m_name, st in metric_map.items()
            }
            for (src, tgt), metric_map in sorted(stats.items())
        },
    }
    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")
    tmp_path.replace(cache_path)
    return stats
