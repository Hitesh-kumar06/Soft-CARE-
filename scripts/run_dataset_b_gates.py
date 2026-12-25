"""Run Dataset B pre-localization Gates 1-3 strictly without any localization ranking."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import psutil

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.config import get_profile
from care_rca.feature_selection import select_affected_metrics

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.dataset_b_loader import (
    check_historical_window_overlap,
    collect_case_time_windows_from_zip,
    load_dataset_b_case_from_zip,
    load_or_build_dataset_b_history_cache,
)


def _get_peak_memory_mb() -> float:
    """Return peak working set memory of this process in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _verify_archive_md5(zip_path: Path, expected_md5: str) -> str:
    """Compute streaming MD5 of zip archive and assert it matches expected digest."""
    digest = hashlib.md5()
    with zip_path.open("rb") as archive_stream:
        for chunk in iter(lambda: archive_stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected_md5:
        raise ValueError(f"MD5 mismatch for {zip_path}: got {actual}, expected {expected_md5}")
    return actual


def run_gates_2_and_3_for_cases(
    zip_path: Path,
    case_ids: list[str],
    primary_set: set[str],
    case_zip_prefix: str,
    history_stats: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Run Gate 2 (root-cause presence) and Gate 3 (Stage 1 normal/abnormal splits only)."""
    authors_profile = get_profile("authors")
    paper_profile = get_profile("paper")

    gate2_rows: list[dict[str, Any]] = []
    gate3_rows: list[dict[str, Any]] = []

    for index, case_id in enumerate(case_ids, start=1):
        loaded = load_dataset_b_case_from_zip(zip_path, case_id, case_zip_prefix)
        expected_root = loaded.summary.true_root_causes[0]
        is_present = expected_root in loaded.summary.services
        gate2_rows.append(
            {
                "case_id": case_id,
                "is_primary_n25": case_id in primary_set,
                "expected_root": expected_root,
                "present_in_services": is_present,
                "service_count": len(loaded.summary.services),
                "trace_count": loaded.summary.trace_count,
                "invocation_count": int(len(loaded.invocations)),
            }
        )

        # Gate 3 runs Stage 1 only (feature selection + detection) with zero ranking calls.
        feature_res = select_affected_metrics(
            loaded.invocations,
            loaded.summary.metrics,
            history_stats,
            th1=0.1,
        )

        profile_splits: dict[str, Any] = {}
        for prof_name, prof in (("authors", authors_profile), ("paper", paper_profile)):
            det_res = detect_and_score_invocations(
                loaded.invocations,
                feature_res.affected_metrics_by_edge,
                history_stats=history_stats,
                baseline_mode=prof.baseline_mode,
                th2=1.0,
                std_floor_mode=prof.std_floor_mode,
            )
            abnormal_count = len(det_res.abnormal_trace_ids)
            total_traces = loaded.summary.trace_count
            normal_count = total_traces - abnormal_count
            profile_splits[prof_name] = {
                "normal_traces": normal_count,
                "abnormal_traces": abnormal_count,
                "abnormal_fraction": abnormal_count / total_traces if total_traces > 0 else 0.0,
                "all_flagged": bool(total_traces > 0 and abnormal_count == total_traces),
                "zero_flagged": bool(abnormal_count == 0),
                "fallback_invocations": det_res.fallback_invocation_count,
                "total_invocations": det_res.total_invocation_count,
                "missing_history_edges_count": len(det_res.missing_history_edges),
                "max_alpha": det_res.max_alpha,
                "median_alpha": det_res.median_alpha,
            }
            del det_res

        gate3_rows.append(
            {
                "case_id": case_id,
                "is_primary_n25": case_id in primary_set,
                "trace_count": loaded.summary.trace_count,
                "selected_edges_with_latency": sum(
                    1 for cols in feature_res.affected_metrics_by_edge.values() if "latency" in cols
                ),
                "total_edges": len(feature_res.affected_metrics_by_edge),
                **profile_splits,
            }
        )
        print(
            f"[{index}/{len(case_ids)}] {case_id}: traces={loaded.summary.trace_count}, "
            f"root_ok={is_present}, authors(norm={profile_splits['authors']['normal_traces']}, "
            f"abn={profile_splits['authors']['abnormal_traces']}), "
            f"paper(norm={profile_splits['paper']['normal_traces']}, "
            f"abn={profile_splits['paper']['abnormal_traces']}), "
            f"peak={_get_peak_memory_mb():.1f}MB",
            flush=True,
        )
        del loaded, feature_res
        gc.collect()

    return gate2_rows, gate3_rows


def format_gates_markdown(report: dict[str, Any]) -> str:
    """Format readable summary tables for Dataset B Gates 1-3."""
    g1 = report["gate_1_historical_overlap"]
    g2 = report["gate_2_root_cause_presence"]
    g3 = report["gate_3_stage1_splits"]

    lines = [
        "# Dataset B Pre-Localization Gates Report (No Ranking Performed)",
        "",
        f"- **Archive:** `{report['archive_path']}` (MD5 verified `{report['archive_md5']}`)",
        f"- **Runtime & Peak RAM:** `{report['runtime_seconds']:.2f}s`, peak `peak_wset = {report['peak_memory_mb']:.2f} MB` (`{report['peak_memory_mb']/1024:.3f} GB`)",
        "",
        "## Gate 1: Historical Data Timestamp Overlap Check",
        "",
        f"- **Historical rows streamed:** `{g1['total_historical_rows']:,}`",
        f"- **Historical range:** `{g1['historical_min_iso']}` to `{g1['historical_max_iso']}`",
        f"- **Overlapping fault windows:** `{g1['overlapping_case_count']} / {len(g2['cases'])}`",
        "",
        "## Gate 2: Ground-Truth Root-Cause Presence (`33` Cases)",
        "",
        f"- **Present (`N=25` primary):** `{g2['present_n25']} / 25`",
        f"- **Present (`N=8` remaining):** `{g2['present_n8']} / 8`",
        f"- **Missing root causes:** `{g2['missing_cases']}`",
        "",
        "## Gate 3: Stage 1 Normal vs. Abnormal Trace Split (No Ranking)",
        "",
        "| Case ID | Set | Traces | Root OK | `authors` Norm / Abn (% Abn) | `paper` Norm / Abn (% Abn) | Selected Edges |",
        "| --- | --- | ---: | --- | ---: | ---: | ---: |",
    ]
    g2_by_id = {row["case_id"]: row for row in g2["cases"]}
    for row in g3["cases"]:
        cid = row["case_id"]
        set_lbl = "N=25" if row["is_primary_n25"] else "N=8"
        a = row["authors"]
        p = row["paper"]
        lines.append(
            f"| `{cid}` | {set_lbl} | {row['trace_count']} | {g2_by_id[cid]['present_in_services']} | "
            f"{a['normal_traces']} / {a['abnormal_traces']} ({a['abnormal_fraction']*100:.1f}%) | "
            f"{p['normal_traces']} / {p['abnormal_traces']} ({p['abnormal_fraction']*100:.1f}%) | "
            f"{row['selected_edges_with_latency']} / {row['total_edges']} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    """Parse CLI flags for Dataset B pre-localization gate verification."""
    parser = argparse.ArgumentParser(description="Run Dataset B pre-localization Gates 1-3.")
    parser.add_argument("--protocol", type=Path, default=Path("configs/dataset_b_protocol.json"))
    parser.add_argument("--output-json", type=Path, default=Path("results/dataset_b_gates.json"))
    parser.add_argument("--output-md", type=Path, default=Path("results/dataset_b_gates.md"))
    return parser.parse_args()


def main() -> None:
    """Execute Gates 1-3 strictly in order without running any ranking."""
    t0 = time.perf_counter()
    args = parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    zip_path = Path(protocol["archive_path"])
    case_prefix = str(protocol["case_zip_prefix"])
    hist_entry = str(protocol["historical_zip_entry"])
    cache_path = Path(protocol["memory_and_streaming_constraints"]["history_cache_path"])

    actual_md5 = _verify_archive_md5(zip_path, str(protocol["archive_md5"]))
    primary_ids = list(protocol["primary_case_ids_n25"])
    remaining_ids = list(protocol["remaining_case_ids_n8"])
    all_case_ids = primary_ids + remaining_ids
    primary_set = set(primary_ids)

    print("Gate 1: collecting 33 fault-case time windows...", flush=True)
    case_windows = collect_case_time_windows_from_zip(zip_path, all_case_ids, case_prefix)
    print(f"Gate 1: checking historical_data.csv overlap across {len(case_windows)} windows...", flush=True)
    overlap_report = check_historical_window_overlap(zip_path, hist_entry, case_windows)
    print(
        f"Gate 1 done: hist=[{overlap_report['historical_min_iso']} .. {overlap_report['historical_max_iso']}], "
        f"overlapping_cases={overlap_report['overlapping_case_count']}/{len(all_case_ids)}, "
        f"peak={_get_peak_memory_mb():.1f}MB",
        flush=True,
    )

    print("Streaming historical_data.csv to load/build latency history cache...", flush=True)
    history_stats = load_or_build_dataset_b_history_cache(zip_path, cache_path, hist_entry)
    print(f"History cache ready: {len(history_stats)} edges, peak={_get_peak_memory_mb():.1f}MB", flush=True)

    print("Gates 2 & 3: checking root-cause presence and Stage 1 splits across 33 cases...", flush=True)
    gate2_rows, gate3_rows = run_gates_2_and_3_for_cases(
        zip_path, all_case_ids, primary_set, case_prefix, history_stats
    )

    missing_cases = [row["case_id"] for row in gate2_rows if not row["present_in_services"]]
    peak_mb = _get_peak_memory_mb()
    report = {
        "archive_path": str(zip_path),
        "archive_md5": actual_md5,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_memory_mb": round(peak_mb, 2),
        "gate_1_historical_overlap": {**overlap_report, "case_windows": case_windows},
        "gate_2_root_cause_presence": {
            "present_n25": sum(1 for r in gate2_rows if r["is_primary_n25"] and r["present_in_services"]),
            "present_n8": sum(1 for r in gate2_rows if not r["is_primary_n25"] and r["present_in_services"]),
            "missing_cases": missing_cases,
            "cases": gate2_rows,
        },
        "gate_3_stage1_splits": {
            "authors_all_flagged": sum(1 for r in gate3_rows if r["authors"]["all_flagged"]),
            "authors_zero_flagged": sum(1 for r in gate3_rows if r["authors"]["zero_flagged"]),
            "paper_all_flagged": sum(1 for r in gate3_rows if r["paper"]["all_flagged"]),
            "paper_zero_flagged": sum(1 for r in gate3_rows if r["paper"]["zero_flagged"]),
            "cases": gate3_rows,
        },
    }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_json = args.output_json.with_suffix(".json.tmp")
    tmp_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp_json.replace(args.output_json)
    args.output_md.write_text(format_gates_markdown(report), encoding="utf-8")
    print(f"Saved gates report to {args.output_json} and {args.output_md} in {report['runtime_seconds']}s (peak={peak_mb:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
