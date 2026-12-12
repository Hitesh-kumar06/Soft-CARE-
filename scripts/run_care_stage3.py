"""Run CARE Stage 3 trace prioritization and report term scales and runtime."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import psutil

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.call_graph import build_service_call_graphs
from care_rca.community_detection import detect_communities_heuristic
from care_rca.config import CareProfile, get_profile
from care_rca.data_loader import discover_fault_cases, iter_fault_cases, load_fault_case
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.node_ranking import rank_nodes_with_communities
from care_rca.trace_prioritization import TracePrioritizationResult, prioritize_traces


def _get_peak_memory_mb() -> float:
    """Return Windows peak working set size in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _summarize_values(values: list[float]) -> dict[str, float | int | None]:
    """Compute min, median, max, and count for a list of floats."""
    if not values:
        return {"count": 0, "min": None, "median": None, "max": None}
    arr = np.asarray(values, dtype=float)
    return {
        "count": int(arr.size),
        "min": float(np.min(arr)),
        "median": float(np.median(arr)),
        "max": float(np.max(arr)),
    }


def _run_case_stage3(
    case_path: Path,
    category: str,
    layout_history: dict[tuple[str, str], dict[str, Any]],
    profile: CareProfile,
) -> tuple[TracePrioritizationResult, TracePrioritizationResult, float]:
    """Execute Stages 1-3 for one fault case and return (abn_res, norm_res, stage3_seconds)."""
    loaded_case = load_fault_case(case_path, category)
    summary = loaded_case.summary
    feature_res = select_affected_metrics(
        loaded_case.invocations, summary.metrics, layout_history, th1=profile.th1
    )
    det_res = detect_and_score_invocations(
        invocations=loaded_case.invocations,
        affected_metrics_by_edge=feature_res.affected_metrics_by_edge,
        history_stats=layout_history,
        baseline_mode=profile.baseline_mode,
        th2=profile.th2,
        std_floor_mode=profile.std_floor_mode,
    )
    graphs = build_service_call_graphs(
        det_res.annotated_invocations,
        normal_edge_weight_mode=profile.normal_edge_weight_mode,
    )

    abn_comm = detect_communities_heuristic(
        graphs.abnormal_scg,
        weight_threshold=profile.community_weight_threshold,
        traversal=profile.community_heuristic_traversal,
        sort_order=profile.community_heuristic_sort,
    )
    norm_comm = detect_communities_heuristic(
        graphs.normal_scg,
        weight_threshold=profile.community_weight_threshold,
        traversal=profile.community_heuristic_traversal,
        sort_order=profile.community_heuristic_sort,
    )
    abn_rank = rank_nodes_with_communities(
        graphs.abnormal_scg,
        abn_comm,
        alpha=profile.pagerank_alpha,
        node_score_weight=profile.node_score_weight,
        community_score_weight=profile.community_score_weight,
    )
    norm_rank = rank_nodes_with_communities(
        graphs.normal_scg,
        norm_comm,
        alpha=profile.pagerank_alpha,
        node_score_weight=profile.node_score_weight,
        community_score_weight=profile.community_score_weight,
    )

    annotated = det_res.annotated_invocations
    abn_df = annotated.loc[annotated["trace_detector_label"] == 1]
    norm_df = annotated.loc[annotated["trace_detector_label"] == 0]

    tic = time.perf_counter()
    abn_stage3 = prioritize_traces(abn_df, graphs.abnormal_scg, abn_rank.node_scores)
    norm_stage3 = prioritize_traces(norm_df, graphs.normal_scg, norm_rank.node_scores)
    stage3_seconds = time.perf_counter() - tic

    return abn_stage3, norm_stage3, stage3_seconds


def _run_stage3_profile(
    dataset_root: Path,
    history_caches: dict[str, Any],
    profile: CareProfile,
) -> dict[str, Any]:
    """Run Stages 1-3 across all 200 cases for one profile and collect term scales."""
    fault_cases = discover_fault_cases(dataset_root)

    order_vals_all: list[float] = []
    score_traces_all: list[float] = []
    abn_alphas: list[float] = []
    norm_alphas: list[float] = []
    abn_order_vals: list[float] = []
    norm_order_vals: list[float] = []
    abn_score_traces: list[float] = []
    norm_score_traces: list[float] = []

    negative_order_count = 0
    zero_or_neg_score_trace_count = 0
    norm_alpha_gt_1_count = 0
    abs_order_lt_1pct_all = 0
    abs_order_lt_1pct_abn = 0
    abs_order_lt_1pct_norm = 0
    signed_order_lt_1pct_all = 0
    empty_abn_count = 0
    empty_norm_count = 0
    total_stage3_seconds = 0.0

    case_records: list[dict[str, Any]] = []

    for category, case_path in fault_cases:
        layout_history = history_caches[
            infer_layout_for_metrics(
                load_fault_case(case_path, category).summary.metrics
            )
        ]
        abn_res, norm_res, stage3_sec = _run_case_stage3(
            case_path, category, layout_history, profile
        )
        total_stage3_seconds += stage3_sec

        if abn_res.is_empty:
            empty_abn_count += 1
        if norm_res.is_empty:
            empty_norm_count += 1

        for trace_id, order_val in abn_res.order_values.items():
            alpha_val = abn_res.average_alphas[trace_id]
            score_val = abn_res.trace_scores[trace_id]
            abn_order_vals.append(order_val)
            abn_alphas.append(alpha_val)
            abn_score_traces.append(score_val)
            order_vals_all.append(order_val)
            score_traces_all.append(score_val)
            if order_val < 0.0:
                negative_order_count += 1
            if score_val <= 0.0:
                zero_or_neg_score_trace_count += 1
            if score_val > 0.0 and abs(order_val) < 0.01 * score_val:
                abs_order_lt_1pct_abn += 1
                abs_order_lt_1pct_all += 1
            if score_val > 0.0 and order_val < 0.01 * score_val:
                signed_order_lt_1pct_all += 1

        for trace_id, order_val in norm_res.order_values.items():
            alpha_val = norm_res.average_alphas[trace_id]
            score_val = norm_res.trace_scores[trace_id]
            norm_order_vals.append(order_val)
            norm_alphas.append(alpha_val)
            norm_score_traces.append(score_val)
            order_vals_all.append(order_val)
            score_traces_all.append(score_val)
            if alpha_val > 1.0:
                norm_alpha_gt_1_count += 1
            if order_val < 0.0:
                negative_order_count += 1
            if score_val <= 0.0:
                zero_or_neg_score_trace_count += 1
            if score_val > 0.0 and abs(order_val) < 0.01 * score_val:
                abs_order_lt_1pct_norm += 1
                abs_order_lt_1pct_all += 1
            if score_val > 0.0 and order_val < 0.01 * score_val:
                signed_order_lt_1pct_all += 1

        case_records.append(
            {
                "case_id": case_path.stem,
                "category": category,
                "stage3_seconds": round(stage3_sec, 4),
                "abnormal_empty": abn_res.is_empty,
                "normal_empty": norm_res.is_empty,
                "abnormal_clusters": abn_res.cluster_count,
                "normal_clusters": norm_res.cluster_count,
            }
        )

    total_traces = len(score_traces_all)
    total_abn = len(abn_score_traces)
    total_norm = len(norm_score_traces)

    return {
        "profile": profile.name,
        "cases": len(fault_cases),
        "total_stage3_seconds": round(total_stage3_seconds, 3),
        "empty_abnormal_cases": empty_abn_count,
        "empty_normal_cases": empty_norm_count,
        "order_value_stats": {
            "all": _summarize_values(order_vals_all),
            "abnormal": _summarize_values(abn_order_vals),
            "normal": _summarize_values(norm_order_vals),
            "negative_count": negative_order_count,
            "negative_fraction": negative_order_count / total_traces if total_traces else 0.0,
        },
        "average_alpha_stats": {
            "abnormal": _summarize_values(abn_alphas),
            "normal": _summarize_values(norm_alphas),
            "normal_gt_1_count": norm_alpha_gt_1_count,
            "normal_gt_1_fraction": norm_alpha_gt_1_count / total_norm if total_norm else 0.0,
        },
        "score_trace_stats": {
            "all": _summarize_values(score_traces_all),
            "abnormal": _summarize_values(abn_score_traces),
            "normal": _summarize_values(norm_score_traces),
            "le_zero_count": zero_or_neg_score_trace_count,
        },
        "swamping_stats": {
            "abs_order_lt_1pct_all_count": abs_order_lt_1pct_all,
            "abs_order_lt_1pct_all_fraction": (
                abs_order_lt_1pct_all / total_traces if total_traces else 0.0
            ),
            "abs_order_lt_1pct_abn_count": abs_order_lt_1pct_abn,
            "abs_order_lt_1pct_abn_fraction": (
                abs_order_lt_1pct_abn / total_abn if total_abn else 0.0
            ),
            "abs_order_lt_1pct_norm_count": abs_order_lt_1pct_norm,
            "abs_order_lt_1pct_norm_fraction": (
                abs_order_lt_1pct_norm / total_norm if total_norm else 0.0
            ),
            "signed_order_lt_1pct_all_count": signed_order_lt_1pct_all,
            "signed_order_lt_1pct_all_fraction": (
                signed_order_lt_1pct_all / total_traces if total_traces else 0.0
            ),
        },
        "cases_detail": case_records,
    }


def _print_profile_summary(res: dict[str, Any]) -> None:
    """Print clear Stage 3 scale and swamping summary."""
    print(f"\n=== CARE Stage 3 (profile={res['profile']}, runtime={res['total_stage3_seconds']:.3f}s) ===")
    print(
        f"Empty graphs: abnormal={res['empty_abnormal_cases']}/200, "
        f"normal={res['empty_normal_cases']}/200"
    )
    ov = res["order_value_stats"]["all"]
    print(
        f"order_value (all): min={ov['min']:.4f}, median={ov['median']:.4f}, max={ov['max']:.4f}, "
        f"neg={res['order_value_stats']['negative_count']}/{ov['count']} "
        f"({res['order_value_stats']['negative_fraction']:.2%})"
    )
    aa_abn = res["average_alpha_stats"]["abnormal"]
    aa_norm = res["average_alpha_stats"]["normal"]
    print(
        f"average_alpha (abnormal, n={aa_abn['count']}): "
        f"min={aa_abn['min']:.4f}, median={aa_abn['median']:.4f}, max={aa_abn['max']:.4f}"
    )
    print(
        f"average_alpha (normal, n={aa_norm['count']}): "
        f"min={aa_norm['min']:.4f}, median={aa_norm['median']:.4f}, max={aa_norm['max']:.4f}, "
        f">1.0={res['average_alpha_stats']['normal_gt_1_count']}/{aa_norm['count']} "
        f"({res['average_alpha_stats']['normal_gt_1_fraction']:.2%})"
    )
    st = res["score_trace_stats"]["all"]
    print(
        f"score_trace (all): min={st['min']:.4f}, median={st['median']:.4f}, max={st['max']:.4f}, "
        f"<=0={res['score_trace_stats']['le_zero_count']}"
    )
    sw = res["swamping_stats"]
    print(
        f"|order_value| < 1% of score_trace: "
        f"all={sw['abs_order_lt_1pct_all_count']}/{st['count']} ({sw['abs_order_lt_1pct_all_fraction']:.2%}), "
        f"abnormal={sw['abs_order_lt_1pct_abn_count']}/{aa_abn['count']} ({sw['abs_order_lt_1pct_abn_fraction']:.2%}), "
        f"normal={sw['abs_order_lt_1pct_norm_count']}/{aa_norm['count']} ({sw['abs_order_lt_1pct_norm_fraction']:.2%})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CARE Stage 3 trace prioritization.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/A"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--largest-only",
        action="store_true",
        help="Time only the largest fault case (security_delay_1025.pkl) first.",
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/care_stage3_summary.json"),
    )
    args = parser.parse_args()

    history_caches = load_or_build_all_history_caches(
        args.dataset_root / "uninjection",
        args.cache_dir,
    )

    if args.largest_only:
        largest_path = args.dataset_root / "microservice" / "test" / "security_delay_1025.pkl"
        authors = get_profile("authors")
        abn_res, norm_res, sec = _run_case_stage3(
            largest_path, "microservice", history_caches["9metric"], authors
        )
        print(
            f"Largest case benchmark (security_delay_1025, authors): "
            f"stage3_seconds={sec:.4f}s, abn_clusters={abn_res.cluster_count}, "
            f"norm_clusters={norm_res.cluster_count}, peak_wset={_get_peak_memory_mb():.2f} MB"
        )
        return

    authors_res = _run_stage3_profile(args.dataset_root, history_caches, get_profile("authors"))
    paper_res = _run_stage3_profile(args.dataset_root, history_caches, get_profile("paper"))
    peak_memory_mb = _get_peak_memory_mb()

    _print_profile_summary(authors_res)
    _print_profile_summary(paper_res)
    print(f"\nPeak process memory (peak_wset): {peak_memory_mb:.2f} MB")

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "metadata": {
                    "stage": "CARE Stage 3 (Eq. 9, Jaccard diversity, average alpha)",
                    "main_reproduction_profile": "authors",
                    "rescaled": False,
                    "peak_memory_mb": round(peak_memory_mb, 2),
                },
                "authors": authors_res,
                "paper": paper_res,
            },
            handle,
            indent=2,
        )
    print(f"Saved Stage 3 summary to: {args.output_path}")


if __name__ == "__main__":
    main()
