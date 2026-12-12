"""Diagnose CARE Stage 1 metric selection, normal-trace false positives, drift, and std floors."""

from __future__ import annotations

from collections import defaultdict
import gc
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np
import psutil

from care_rca.anomaly_detection import (
    BaselineMode,
    StdFloorMode,
    detect_and_score_invocations,
)
from care_rca.call_graph import build_service_call_graphs
from care_rca.data_loader import KNOWN_METRIC_COLUMNS, discover_fault_cases, iter_fault_cases
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import (
    NINE_METRIC_LAYOUT,
    infer_layout_for_metrics,
    load_or_build_all_history_caches,
)


def _get_peak_memory_mb() -> float:
    """Return Windows peak working set size in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Compute precision, recall, and F1 safely."""
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _diagnose_per_metric_microservice(
    dataset_root: Path,
    history_9metric: dict[tuple[str, str], dict[str, Any]],
    baseline_mode: BaselineMode,
) -> dict[str, dict[str, Any]]:
    """Measure per-metric selection rate and normal-trace false-positive rate on microservice cases."""
    ms_cases = discover_fault_cases(dataset_root, categories=("microservice",))
    total_case_edges = 0
    total_normal_traces = 0

    selected_edge_counts: dict[str, int] = defaultdict(int)
    cases_with_selected: dict[str, int] = defaultdict(int)
    flagged_normal_trace_counts: dict[str, int] = defaultdict(int)

    for loaded_case in iter_fault_cases(ms_cases):
        invocations = loaded_case.invocations
        feature_res = select_affected_metrics(invocations, KNOWN_METRIC_COLUMNS, history_9metric)
        total_case_edges += len(feature_res.affected_metrics_by_edge)

        case_selected_metrics: set[str] = set()
        for selected_tuple in feature_res.affected_metrics_by_edge.values():
            for metric_name in selected_tuple:
                selected_edge_counts[metric_name] += 1
                case_selected_metrics.add(metric_name)
        for metric_name in case_selected_metrics:
            cases_with_selected[metric_name] += 1

        normal_trace_ids = set(
            invocations.loc[invocations["dataset_label"] == 0, "trace_id"].astype(str).unique()
        )
        total_normal_traces += len(normal_trace_ids)

        for metric_name in KNOWN_METRIC_COLUMNS:
            # Test each metric in isolation while preserving its edge selection status.
            single_metric_map = {
                edge_key: (metric_name,) if metric_name in selected else ()
                for edge_key, selected in feature_res.affected_metrics_by_edge.items()
            }
            det_res = detect_and_score_invocations(
                invocations=invocations,
                affected_metrics_by_edge=single_metric_map,
                history_stats=history_9metric,
                baseline_mode=baseline_mode,
                std_floor_mode="project_unified",
            )
            flagged_normal_trace_counts[metric_name] += len(
                det_res.abnormal_trace_ids & normal_trace_ids
            )

    return {
        metric_name: {
            "selected_edges": selected_edge_counts[metric_name],
            "total_case_edges": total_case_edges,
            "selected_edge_fraction": (
                selected_edge_counts[metric_name] / total_case_edges if total_case_edges else 0.0
            ),
            "cases_selected": cases_with_selected[metric_name],
            "total_cases": len(ms_cases),
            "flagged_normal_traces": flagged_normal_trace_counts[metric_name],
            "total_normal_traces": total_normal_traces,
            "normal_trace_flag_fraction": (
                flagged_normal_trace_counts[metric_name] / total_normal_traces
                if total_normal_traces
                else 0.0
            ),
        }
        for metric_name in KNOWN_METRIC_COLUMNS
    }


def _evaluate_stage1_configuration(
    dataset_root: Path,
    history_caches: dict[str, Any],
    baseline_mode: BaselineMode,
    std_floor_mode: StdFloorMode,
    allowed_metrics: tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Run Stage 1 across all 200 cases for a given mode and optional metric subset."""
    fault_cases = discover_fault_cases(dataset_root)
    buckets: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "cases": 0,
            "tp": 0,
            "fp": 0,
            "fn": 0,
            "total_traces": 0,
            "flagged_traces": 0,
            "true_abnormal_traces": 0,
            "empty_normal_graph_cases": 0,
            "empty_normal_case_ids": [],
            "max_alphas": [],
            "median_alphas": [],
        }
    )

    for loaded_case in iter_fault_cases(fault_cases):
        summary = loaded_case.summary
        invocations = loaded_case.invocations
        layout_name = infer_layout_for_metrics(summary.metrics)
        layout_history = history_caches[layout_name]

        active_metrics = (
            tuple(m for m in summary.metrics if m in allowed_metrics)
            if allowed_metrics is not None
            else summary.metrics
        )
        feature_res = select_affected_metrics(invocations, active_metrics, layout_history)
        det_res = detect_and_score_invocations(
            invocations=invocations,
            affected_metrics_by_edge=feature_res.affected_metrics_by_edge,
            history_stats=layout_history,
            baseline_mode=baseline_mode,
            std_floor_mode=std_floor_mode,
        )
        graphs = build_service_call_graphs(
            det_res.annotated_invocations, normal_edge_weight_mode="frequency"
        )

        trace_df = det_res.annotated_invocations.groupby("trace_id", sort=False)[
            ["trace_detector_label", "dataset_label"]
        ].max()
        pred = trace_df["trace_detector_label"].to_numpy(dtype=int)
        truth = trace_df["dataset_label"].to_numpy(dtype=int)

        tp = int(np.sum((pred == 1) & (truth == 1)))
        fp = int(np.sum((pred == 1) & (truth == 0)))
        fn = int(np.sum((pred == 0) & (truth == 1)))
        is_empty_normal = graphs.normal_scg.number_of_edges() == 0

        for bucket_name in (summary.category, "overall"):
            bucket = buckets[bucket_name]
            bucket["cases"] += 1
            bucket["tp"] += tp
            bucket["fp"] += fp
            bucket["fn"] += fn
            bucket["total_traces"] += int(len(trace_df))
            bucket["flagged_traces"] += int(np.sum(pred == 1))
            bucket["true_abnormal_traces"] += int(np.sum(truth == 1))
            if is_empty_normal:
                bucket["empty_normal_graph_cases"] += 1
                bucket["empty_normal_case_ids"].append(summary.case_id)
            bucket["max_alphas"].append(det_res.max_alpha)
            bucket["median_alphas"].append(det_res.median_alpha)

    formatted: dict[str, Any] = {}
    for bucket_name, bucket in buckets.items():
        prf = _compute_prf(bucket["tp"], bucket["fp"], bucket["fn"])
        total_traces = bucket["total_traces"]
        formatted[bucket_name] = {
            "cases": bucket["cases"],
            **prf,
            "flagged_trace_fraction": bucket["flagged_traces"] / total_traces if total_traces else 0.0,
            "true_abnormal_trace_fraction": (
                bucket["true_abnormal_traces"] / total_traces if total_traces else 0.0
            ),
            "empty_normal_graph_cases": bucket["empty_normal_graph_cases"],
            "largest_alpha": max(bucket["max_alphas"]) if bucket["max_alphas"] else 1.0,
            "median_of_case_median_alpha": (
                float(np.median(bucket["median_alphas"])) if bucket["median_alphas"] else 1.0
            ),
        }
    return formatted


def _streaming_pickle_metric_means(pickle_path: Path) -> dict[str, float]:
    """Compute exact global invocation mean for each of the 9 metrics in one uninjection pickle."""
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    with pickle_path.open("rb") as handle:
        trace_records = pickle.load(handle)

    for trace_record in trace_records:
        for metric_name in KNOWN_METRIC_COLUMNS:
            for raw_value in trace_record.get(metric_name, ()):
                if raw_value is None:
                    continue
                numeric_value = float(raw_value)
                if np.isfinite(numeric_value):
                    sums[metric_name] += numeric_value
                    counts[metric_name] += 1

    del trace_records
    gc.collect()
    return {
        metric_name: (sums[metric_name] / counts[metric_name] if counts[metric_name] else 0.0)
        for metric_name in KNOWN_METRIC_COLUMNS
    }


def _compute_fault_normal_means(dataset_root: Path) -> dict[str, float]:
    """Compute invocation means across dataset_label==0 traces in microservice cases."""
    ms_cases = discover_fault_cases(dataset_root, categories=("microservice",))
    sums: dict[str, float] = defaultdict(float)
    counts: dict[str, int] = defaultdict(int)

    for loaded_case in iter_fault_cases(ms_cases):
        normal_df = loaded_case.invocations.loc[loaded_case.invocations["dataset_label"] == 0]
        if normal_df.empty:
            continue
        for metric_name in KNOWN_METRIC_COLUMNS:
            values = normal_df[metric_name].dropna().to_numpy(dtype=float)
            finite_values = values[np.isfinite(values)]
            if finite_values.size:
                sums[metric_name] += float(np.sum(finite_values))
                counts[metric_name] += int(finite_values.size)

    return {
        metric_name: (sums[metric_name] / counts[metric_name] if counts[metric_name] else 0.0)
        for metric_name in KNOWN_METRIC_COLUMNS
    }


def main() -> None:
    dataset_root = Path("data/raw/A")
    cache_dir = Path("data/processed")
    history_caches = load_or_build_all_history_caches(dataset_root / "uninjection", cache_dir)

    per_metric_hist = _diagnose_per_metric_microservice(
        dataset_root, history_caches[NINE_METRIC_LAYOUT], "historical"
    )
    per_metric_emp = _diagnose_per_metric_microservice(
        dataset_root, history_caches[NINE_METRIC_LAYOUT], "empirical"
    )

    full_hist = _evaluate_stage1_configuration(
        dataset_root, history_caches, "historical", "project_unified", allowed_metrics=None
    )
    full_emp = _evaluate_stage1_configuration(
        dataset_root, history_caches, "empirical", "project_unified", allowed_metrics=None
    )
    authors_code_res = _evaluate_stage1_configuration(
        dataset_root, history_caches, "empirical", "authors_code", allowed_metrics=None
    )
    lat_http_hist = _evaluate_stage1_configuration(
        dataset_root,
        history_caches,
        "historical",
        "project_unified",
        allowed_metrics=("latency", "http_status"),
    )
    lat_http_emp = _evaluate_stage1_configuration(
        dataset_root,
        history_caches,
        "empirical",
        "project_unified",
        allowed_metrics=("latency", "http_status"),
    )

    means_3pkl = _streaming_pickle_metric_means(dataset_root / "uninjection" / "3.pkl")
    means_4pkl = _streaming_pickle_metric_means(dataset_root / "uninjection" / "4.pkl")
    means_fault_normal = _compute_fault_normal_means(dataset_root)

    peak_memory_mb = _get_peak_memory_mb()

    print("=== 1. Microservice Per-Metric Selection & Normal-Trace Flag Share (n=165) ===")
    for metric_name in KNOWN_METRIC_COLUMNS:
        h = per_metric_hist[metric_name]
        e = per_metric_emp[metric_name]
        print(
            f"{metric_name:18s} | sel_edges={h['selected_edge_fraction']:.4f} "
            f"({h['selected_edges']}/{h['total_case_edges']}, cases={h['cases_selected']}/165) | "
            f"hist_norm_flag={h['normal_trace_flag_fraction']:.4f} | "
            f"emp_norm_flag={e['normal_trace_flag_fraction']:.4f}"
        )

    print("\n=== 2 & 3 & 5. Stage 1 Comparison Across Configurations (overall + microservice) ===")
    configs = [
        ("hist_9metric (default)", full_hist),
        ("emp_9metric (unified)", full_emp),
        ("authors_code (emp + 0.1/1e-10)", authors_code_res),
        ("hist_lat_http_only", lat_http_hist),
        ("emp_lat_http_only", lat_http_emp),
    ]
    for label, res in configs:
        ov = res["overall"]
        ms = res["microservice"]
        print(
            f"{label:30s} | OVERALL: P={ov['precision']:.4f} R={ov['recall']:.4f} "
            f"F1={ov['f1']:.4f} flagged={ov['flagged_trace_fraction']:.4f} "
            f"empty_norm={ov['empty_normal_graph_cases']}/200 max_a={ov['largest_alpha']:.4g} | "
            f"MS: P={ms['precision']:.4f} R={ms['recall']:.4f} "
            f"flagged={ms['flagged_trace_fraction']:.4f} empty_norm={ms['empty_normal_graph_cases']}/165"
        )

    print("\n=== 4. Drift Test: Global Metric Means (3.pkl vs 4.pkl vs Fault Normal Traces) ===")
    for metric_name in KNOWN_METRIC_COLUMNS:
        print(
            f"{metric_name:18s} | 3.pkl={means_3pkl[metric_name]:.4g} | "
            f"4.pkl={means_4pkl[metric_name]:.4g} | "
            f"fault_normal={means_fault_normal[metric_name]:.4g}"
        )

    print(f"\nPeak process memory (peak_wset): {peak_memory_mb:.2f} MB")

    output_path = Path("results/care_stage1_diagnostics.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "peak_memory_mb": round(peak_memory_mb, 2),
                "per_metric_microservice": {
                    "historical": per_metric_hist,
                    "empirical": per_metric_emp,
                },
                "configurations": {
                    "hist_9metric_default": full_hist,
                    "emp_9metric_unified": full_emp,
                    "authors_code": authors_code_res,
                    "hist_latency_http_only": lat_http_hist,
                    "emp_latency_http_only": lat_http_emp,
                },
                "drift_metric_means": {
                    "uninjection_3_pkl": means_3pkl,
                    "uninjection_4_pkl": means_4pkl,
                    "microservice_fault_normal_traces": means_fault_normal,
                },
            },
            handle,
            indent=2,
        )
    print(f"Saved diagnostics to: {output_path}")


if __name__ == "__main__":
    main()
