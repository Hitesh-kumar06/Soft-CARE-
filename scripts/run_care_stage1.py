"""Run CARE Stage 1 (feature selection, detection, severity, SCGs) under both baseline flags."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from care_rca.anomaly_detection import BaselineMode, StdFloorMode, detect_and_score_invocations
from care_rca.call_graph import NormalEdgeWeightMode, build_service_call_graphs
from care_rca.config import CareStage1Profile, get_profile
from care_rca.data_loader import discover_fault_cases, iter_fault_cases
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches


def _get_peak_memory_mb() -> float:
    """Return Windows peak working set size in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute precision, recall, and F1 with zero-division protection."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _run_mode(
    dataset_root: Path,
    history_caches: dict[str, Any],
    profile: CareStage1Profile,
) -> dict[str, Any]:
    """Execute CARE Stage 1 across all fault cases for one named profile."""
    baseline_mode: BaselineMode = profile.baseline_mode
    std_floor_mode: StdFloorMode = profile.std_floor_mode
    normal_edge_weight_mode: NormalEdgeWeightMode = profile.normal_edge_weight_mode
    fault_cases = discover_fault_cases(dataset_root)

    set_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "cases": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "tn": 0,
            "total_traces": 0,
            "flagged_traces": 0,
            "true_abnormal_traces": 0,
            "fallback_invocations": 0,
            "total_invocations": 0,
            "missing_history_edges": set(),
            "alpha_values_max": [],
            "alpha_values_median": [],
        }
    )
    case_records: list[dict[str, Any]] = []

    for loaded_case in iter_fault_cases(fault_cases):
        summary = loaded_case.summary
        invocations = loaded_case.invocations
        layout_name = infer_layout_for_metrics(summary.metrics)
        layout_history = history_caches[layout_name]

        feature_res = select_affected_metrics(
            invocations, summary.metrics, layout_history, th1=profile.th1
        )
        det_res = detect_and_score_invocations(
            invocations=invocations,
            affected_metrics_by_edge=feature_res.affected_metrics_by_edge,
            history_stats=layout_history,
            baseline_mode=baseline_mode,
            th2=profile.th2,
            std_floor_mode=std_floor_mode,
        )
        graphs = build_service_call_graphs(
            det_res.annotated_invocations,
            normal_edge_weight_mode=normal_edge_weight_mode,
        )

        # Evaluate trace_detector_label against dataset_label without feeding dataset_label into detection.
        trace_df = (
            det_res.annotated_invocations.groupby("trace_id", sort=False)[
                ["trace_detector_label", "dataset_label"]
            ]
            .max()
        )
        pred = trace_df["trace_detector_label"].to_numpy(dtype=int)
        truth = trace_df["dataset_label"].to_numpy(dtype=int)

        tp = int(np.sum((pred == 1) & (truth == 1)))
        fp = int(np.sum((pred == 1) & (truth == 0)))
        fn = int(np.sum((pred == 0) & (truth == 1)))
        tn = int(np.sum((pred == 0) & (truth == 0)))

        for bucket_name in (summary.category, "overall"):
            bucket = set_stats[bucket_name]
            bucket["cases"] += 1
            bucket["tp"] += tp
            bucket["fp"] += fp
            bucket["fn"] += fn
            bucket["tn"] += tn
            bucket["total_traces"] += int(len(trace_df))
            bucket["flagged_traces"] += int(np.sum(pred == 1))
            bucket["true_abnormal_traces"] += int(np.sum(truth == 1))
            bucket["fallback_invocations"] += det_res.fallback_invocation_count
            bucket["total_invocations"] += det_res.total_invocation_count
            bucket["missing_history_edges"].update(
                f"{src}->{dst}" for src, dst in det_res.missing_history_edges
            )
            bucket["alpha_values_max"].append(det_res.max_alpha)
            bucket["alpha_values_median"].append(det_res.median_alpha)

        case_records.append(
            {
                "case_id": summary.case_id,
                "category": summary.category,
                "layout": layout_name,
                "trace_count": int(len(trace_df)),
                "flagged_abnormal_traces": int(np.sum(pred == 1)),
                "true_abnormal_traces": int(np.sum(truth == 1)),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "fallback_invocations": det_res.fallback_invocation_count,
                "total_invocations": det_res.total_invocation_count,
                "missing_history_edges": [
                    f"{src}->{dst}" for src, dst in det_res.missing_history_edges
                ],
                "max_alpha": det_res.max_alpha,
                "median_alpha": det_res.median_alpha,
                "abnormal_scg_nodes": graphs.abnormal_scg.number_of_nodes(),
                "abnormal_scg_edges": graphs.abnormal_scg.number_of_edges(),
                "normal_scg_nodes": graphs.normal_scg.number_of_nodes(),
                "normal_scg_edges": graphs.normal_scg.number_of_edges(),
            }
        )

    formatted_sets: dict[str, Any] = {}
    fallback_alerts: list[str] = []
    for bucket_name, bucket in set_stats.items():
        prf = _compute_prf(bucket["tp"], bucket["fp"], bucket["fn"])
        total_traces = bucket["total_traces"]
        total_invos = bucket["total_invocations"]
        flagged_frac = bucket["flagged_traces"] / total_traces if total_traces > 0 else 0.0
        true_abn_frac = bucket["true_abnormal_traces"] / total_traces if total_traces > 0 else 0.0
        fallback_frac = bucket["fallback_invocations"] / total_invos if total_invos > 0 else 0.0
        if bucket_name != "overall" and fallback_frac > 0.10:
            fallback_alerts.append(f"{bucket_name}: {fallback_frac:.4%}")

        formatted_sets[bucket_name] = {
            "cases": bucket["cases"],
            "tp": bucket["tp"],
            "fp": bucket["fp"],
            "fn": bucket["fn"],
            "tn": bucket["tn"],
            **prf,
            "total_traces": total_traces,
            "flagged_trace_fraction": flagged_frac,
            "true_abnormal_trace_fraction": true_abn_frac,
            "fallback_invocations": bucket["fallback_invocations"],
            "total_invocations": total_invos,
            "fallback_invocation_fraction": fallback_frac,
            "missing_history_edges": sorted(bucket["missing_history_edges"]),
            "largest_alpha": max(bucket["alpha_values_max"]) if bucket["alpha_values_max"] else 1.0,
            "median_of_case_median_alpha": (
                float(np.median(bucket["alpha_values_median"]))
                if bucket["alpha_values_median"]
                else 1.0
            ),
        }

    return {
        "profile": profile.name,
        "baseline_mode": baseline_mode,
        "std_floor_mode": std_floor_mode,
        "normal_edge_weight_mode": normal_edge_weight_mode,
        "fallback_over_10pct_sets": fallback_alerts,
        "by_set": formatted_sets,
        "cases": case_records,
    }


def _print_mode_summary(mode_result: dict[str, Any]) -> None:
    """Print per-set detector precision, recall, fractions, fallback, and alpha stats."""
    print(
        f"\n=== CARE Stage 1 (profile={mode_result['profile']}, "
        f"baseline={mode_result['baseline_mode']}, "
        f"std_floor={mode_result['std_floor_mode']}, "
        f"normal_weight={mode_result['normal_edge_weight_mode']}) ==="
    )
    for set_name in ("microservice", "double_roots", "api", "container", "overall"):
        stats = mode_result["by_set"].get(set_name)
        if not stats:
            continue
        print(
            f"[{set_name}] cases={stats['cases']} | P={stats['precision']:.4f} "
            f"R={stats['recall']:.4f} F1={stats['f1']:.4f} | "
            f"flagged={stats['flagged_trace_fraction']:.4f} "
            f"true_abn={stats['true_abnormal_trace_fraction']:.4f} | "
            f"fallback={stats['fallback_invocation_fraction']:.4%} "
            f"({stats['fallback_invocations']}/{stats['total_invocations']}) | "
            f"missing_edges={len(stats['missing_history_edges'])} | "
            f"max_alpha={stats['largest_alpha']:.4f} "
            f"median_alpha={stats['median_of_case_median_alpha']:.4f}"
        )
    if mode_result["fallback_over_10pct_sets"]:
        print("ALERT - FALLBACK OVER 10%:", mode_result["fallback_over_10pct_sets"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CARE Stage 1 under historical and empirical modes.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/A"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/care_stage1_summary.json"),
    )
    args = parser.parse_args()

    history_caches = load_or_build_all_history_caches(
        args.dataset_root / "uninjection",
        args.cache_dir,
    )

    authors_profile = get_profile("authors")
    paper_profile = get_profile("paper")

    authors_res = _run_mode(args.dataset_root, history_caches, authors_profile)
    paper_res = _run_mode(args.dataset_root, history_caches, paper_profile)
    peak_memory_mb = _get_peak_memory_mb()

    _print_mode_summary(authors_res)
    _print_mode_summary(paper_res)
    print(f"\nPeak process memory (peak_wset): {peak_memory_mb:.2f} MB")

    payload = {
        "metadata": {
            "stage": "CARE Stage 1 (feature selection, detection, Algorithm 1 severity, weighted SCGs)",
            "main_reproduction_profile": "authors",
            "profiles": {
                "authors": {
                    "baseline_mode": authors_profile.baseline_mode,
                    "std_floor_mode": authors_profile.std_floor_mode,
                    "normal_edge_weight_mode": authors_profile.normal_edge_weight_mode,
                },
                "paper": {
                    "baseline_mode": paper_profile.baseline_mode,
                    "std_floor_mode": paper_profile.std_floor_mode,
                    "normal_edge_weight_mode": paper_profile.normal_edge_weight_mode,
                },
            },
            "th1": 0.1,
            "th2": 1.0,
            "trace_detector_label_rule": (
                "trace_detector_label = 1 if any invocation in the trace has "
                "abs(value - mean) / detection_std > th2 on at least one affected metric"
            ),
            "peak_memory_mb": round(peak_memory_mb, 2),
        },
        "authors": authors_res,
        "paper": paper_res,
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Saved Stage 1 summary to: {args.output_path}")


if __name__ == "__main__":
    main()
