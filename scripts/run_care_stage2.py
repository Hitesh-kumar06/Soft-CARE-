"""Run CARE Stage 1 + Stage 2 (communities + Eq. 4 PageRank) under authors and paper profiles."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.call_graph import build_service_call_graphs
from care_rca.community_detection import detect_communities_heuristic
from care_rca.config import CareProfile, get_profile
from care_rca.data_loader import discover_fault_cases, iter_fault_cases
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.node_ranking import rank_nodes_with_communities


def _get_peak_memory_mb() -> float:
    """Return Windows peak working set size in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _run_stage2_profile(
    dataset_root: Path,
    history_caches: dict[str, Any],
    profile: CareProfile,
) -> dict[str, Any]:
    """Execute Stages 1 and 2 across all 200 fault cases for one profile."""
    fault_cases = discover_fault_cases(dataset_root)
    set_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "cases": 0,
            "empty_abnormal_scg_cases": 0,
            "empty_normal_scg_cases": 0,
            "abn_comm_counts": [],
            "norm_comm_counts": [],
        }
    )
    case_records: list[dict[str, Any]] = []

    for loaded_case in iter_fault_cases(fault_cases):
        summary = loaded_case.summary
        layout_history = history_caches[infer_layout_for_metrics(summary.metrics)]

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

        for bucket_name in (summary.category, "overall"):
            bucket = set_stats[bucket_name]
            bucket["cases"] += 1
            if abn_rank.is_empty:
                bucket["empty_abnormal_scg_cases"] += 1
            else:
                bucket["abn_comm_counts"].append(len(abn_comm.communities))
            if norm_rank.is_empty:
                bucket["empty_normal_scg_cases"] += 1
            else:
                bucket["norm_comm_counts"].append(len(norm_comm.communities))

        top_abn_node = (
            max(abn_rank.node_scores.items(), key=lambda item: item[1])[0]
            if not abn_rank.is_empty
            else None
        )
        case_records.append(
            {
                "case_id": summary.case_id,
                "category": summary.category,
                "abnormal_scg_empty": abn_rank.is_empty,
                "normal_scg_empty": norm_rank.is_empty,
                "abnormal_communities": len(abn_comm.communities),
                "normal_communities": len(norm_comm.communities),
                "top_abnormal_node": top_abn_node,
            }
        )

    formatted_sets = {
        name: {
            "cases": bucket["cases"],
            "empty_abnormal_scg_cases": bucket["empty_abnormal_scg_cases"],
            "empty_normal_scg_cases": bucket["empty_normal_scg_cases"],
            "mean_abnormal_communities": (
                float(np.mean(bucket["abn_comm_counts"])) if bucket["abn_comm_counts"] else 0.0
            ),
            "mean_normal_communities": (
                float(np.mean(bucket["norm_comm_counts"])) if bucket["norm_comm_counts"] else 0.0
            ),
        }
        for name, bucket in set_stats.items()
    }
    return {
        "profile": profile.name,
        "traversal": profile.community_heuristic_traversal,
        "sort_order": profile.community_heuristic_sort,
        "community_graph_directed": False,
        "by_set": formatted_sets,
        "cases": case_records,
    }


def _print_summary(result: dict[str, Any]) -> None:
    """Print per-set Stage 2 community counts and empty-graph statistics."""
    print(
        f"\n=== CARE Stage 2 (profile={result['profile']}, "
        f"traversal={result['traversal']}, sort={result['sort_order']}, "
        f"community_graph_directed={result['community_graph_directed']}) ==="
    )
    for set_name in ("microservice", "double_roots", "api", "container", "overall"):
        stats = result["by_set"].get(set_name)
        if not stats:
            continue
        print(
            f"[{set_name}] cases={stats['cases']} | "
            f"empty_abn={stats['empty_abnormal_scg_cases']} "
            f"empty_norm={stats['empty_normal_scg_cases']} | "
            f"mean_abn_comm={stats['mean_abnormal_communities']:.2f} "
            f"mean_norm_comm={stats['mean_normal_communities']:.2f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CARE Stage 2 under authors and paper profiles.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/A"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/care_stage2_summary.json"),
    )
    args = parser.parse_args()

    history_caches = load_or_build_all_history_caches(
        args.dataset_root / "uninjection",
        args.cache_dir,
    )

    authors_res = _run_stage2_profile(args.dataset_root, history_caches, get_profile("authors"))
    paper_res = _run_stage2_profile(args.dataset_root, history_caches, get_profile("paper"))
    peak_memory_mb = _get_peak_memory_mb()

    _print_summary(authors_res)
    _print_summary(paper_res)
    print(f"\nPeak process memory (peak_wset): {peak_memory_mb:.2f} MB")

    payload = {
        "metadata": {
            "stage": "CARE Stage 2 (Algorithm 2 heuristic communities + Eq. 4 PageRank)",
            "main_reproduction_profile": "authors",
            "community_graph_directed": False,
            "empty_graph_policy": (
                "Empty SCGs return is_empty=True with empty communities/scores and "
                "explicit empty_abnormal_scg / empty_normal_scg counts (no crashes, no silent skips)."
            ),
            "peak_memory_mb": round(peak_memory_mb, 2),
        },
        "authors": authors_res,
        "paper": paper_res,
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Saved Stage 2 summary to: {args.output_path}")


if __name__ == "__main__":
    main()
