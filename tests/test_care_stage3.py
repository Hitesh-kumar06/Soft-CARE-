"""Unit and upstream-comparison tests for CARE Stage 3 (Eq. 9, Jaccard diversity, severity)."""

from __future__ import annotations

import ast
from collections import defaultdict
from itertools import groupby
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import pandas as pd
import pytest

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.call_graph import build_service_call_graphs
from care_rca.community_detection import detect_communities_heuristic
from care_rca.config import get_profile
from care_rca.data_loader import load_fault_case
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.node_ranking import rank_nodes_with_communities
from care_rca.trace_prioritization import (
    cluster_traces_by_sequence,
    compute_cluster_rank_scores,
    prioritize_traces,
)

REFERENCE_WEIGHTED_SPECTRUM_PATH = Path("reference_care/CARE/weightedSpectrumAnalysis.py")
DATASET_ROOT = Path("data/raw/A")
CACHE_DIR = Path("data/processed")


def _extract_reference_stage3_function() -> Callable[..., dict[str, float]]:
    """Extract heuristic_trace_priorization and its helpers via AST without running script imports."""
    if not REFERENCE_WEIGHTED_SPECTRUM_PATH.is_file():
        pytest.skip(
            "reference_care/CARE/weightedSpectrumAnalysis.py is absent (excluded from Git); "
            "skipping upstream Stage 3 comparison."
        )

    source_text = REFERENCE_WEIGHTED_SPECTRUM_PATH.read_text(encoding="utf-8")
    parsed_ast = ast.parse(source_text)
    target_names = {
        "traces_score_based_node",
        "heuristic_trace_priorization",
        "normalize_scores",
        "calculate_jaccard_distance",
        "calculate_jaccard_distance_for_clusters",
        "traces_score_based_alpha",
    }
    extracted_sources: list[str] = []

    for node in parsed_ast.body:
        if isinstance(node, ast.FunctionDef) and node.name in target_names:
            segment = ast.get_source_segment(source_text, node)
            if segment is None:
                raise RuntimeError(f"Could not extract source for {node.name}")
            extracted_sources.append(segment)

    if len(extracted_sources) != len(target_names):
        raise RuntimeError("Missing expected Stage 3 functions in reference_care script.")

    isolated_namespace: dict[str, Any] = {
        "defaultdict": defaultdict,
        "groupby": groupby,
    }
    exec("\n\n".join(extracted_sources), isolated_namespace)
    return isolated_namespace["heuristic_trace_priorization"]


def _build_hand_worked_stage3_inputs() -> tuple[pd.DataFrame, nx.DiGraph, dict[str, float]]:
    """Construct a hand-worked 3-trace, 4-node example with negative order_value steps."""
    graph = nx.DiGraph()
    graph.add_edge("A", "B", weight=1.0)
    graph.add_edge("B", "C", weight=1.5)
    graph.add_edge("C", "D", weight=2.0)

    node_scores = {"A": 0.1, "B": 0.2, "C": 0.3, "D": 0.4}
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "C", "target": "D", "anomaly_severity": 2.0},
            {"trace_id": "T2", "source": "B", "target": "C", "anomaly_severity": 1.5},
            {"trace_id": "T3", "source": "A", "target": "B", "anomaly_severity": 1.0},
        ]
    )
    return invocations, graph, node_scores


def test_hand_worked_stage3_eq9_jaccard_and_negative_order_value() -> None:
    """Verify Eq. 9, min-max normalization, Jaccard penalty, negative order_value, and score_trace."""
    invocations, graph, node_scores = _build_hand_worked_stage3_inputs()
    result = prioritize_traces(invocations, graph, node_scores)

    assert not result.is_empty
    assert result.cluster_count == 3
    assert result.order_values["T1"] == pytest.approx(1.0)
    assert result.order_values["T2"] == pytest.approx(0.5 - (2.0 / 3.0))  # -1/6
    assert result.order_values["T3"] == pytest.approx(0.0 - (2.0 / 3.0))  # -2/3

    assert result.average_alphas["T1"] == pytest.approx(2.0)
    assert result.average_alphas["T2"] == pytest.approx(1.5)
    assert result.average_alphas["T3"] == pytest.approx(1.0)

    assert result.trace_scores["T1"] == pytest.approx(3.0)
    assert result.trace_scores["T2"] == pytest.approx(4.0 / 3.0)
    assert result.trace_scores["T3"] == pytest.approx(1.0 / 3.0)


def test_invocation_row_order_preserved_in_request_sequences() -> None:
    """Different invocation orders form distinct clusters even when covering identical edges."""
    invocations = pd.DataFrame(
        [
            {"trace_id": "T_ab_bc", "source": "A", "target": "B", "anomaly_severity": 1.0},
            {"trace_id": "T_ab_bc", "source": "B", "target": "C", "anomaly_severity": 1.0},
            {"trace_id": "T_bc_ab", "source": "B", "target": "C", "anomaly_severity": 1.0},
            {"trace_id": "T_bc_ab", "source": "A", "target": "B", "anomaly_severity": 1.0},
        ]
    )
    clusters = cluster_traces_by_sequence(invocations)
    assert len(clusters) == 2
    assert clusters[0].sequence == (("A", "B"), ("B", "C"))
    assert clusters[1].sequence == (("B", "C"), ("A", "B"))


def test_stage3_handles_empty_graphs_empty_traces_and_zero_score_sum() -> None:
    """Empty traces, empty graphs, and zero-sum node scores return cleanly without ZeroDivisionError."""
    empty_df = pd.DataFrame(columns=["trace_id", "source", "target", "anomaly_severity"])
    graph = nx.DiGraph()
    graph.add_edge("A", "B", weight=1.0)

    res_empty_df = prioritize_traces(empty_df, graph, {"A": 0.5, "B": 0.5})
    assert res_empty_df.is_empty is True
    assert res_empty_df.empty_reason == "empty_traces"

    non_empty_df = pd.DataFrame(
        [{"trace_id": "T1", "source": "A", "target": "B", "anomaly_severity": 1.0}]
    )
    res_empty_graph = prioritize_traces(non_empty_df, nx.DiGraph(), {})
    assert res_empty_graph.is_empty is True
    assert res_empty_graph.empty_reason == "empty_graph"

    zero_scores = {"A": 0.0, "B": 0.0}
    clusters = cluster_traces_by_sequence(non_empty_df)
    zero_rank_scores = compute_cluster_rank_scores(clusters, graph, zero_scores)
    assert zero_rank_scores[0] == pytest.approx(0.5)  # (2 - 1) / 2 + 0.0


def test_authors_stage3_matches_reference_on_hand_worked_and_tied_clusters() -> None:
    """Compare Stage 3 against reference_care on hand-worked and tied-cluster examples."""
    ref_prioritize = _extract_reference_stage3_function()

    # 1. Hand-worked example
    invocations, graph, node_scores = _build_hand_worked_stage3_inputs()
    our_res = prioritize_traces(invocations, graph, node_scores)
    ref_records = [
        {
            "trace_id": row.trace_id,
            "source": row.source,
            "target": row.target,
            "alpha_product": row.anomaly_severity,
        }
        for row in invocations.itertuples(index=False)
    ]
    ref_scores = ref_prioritize(ref_records, graph, node_scores)
    assert set(our_res.trace_scores.keys()) == set(ref_scores.keys())
    for trace_id, expected_score in ref_scores.items():
        assert our_res.trace_scores[trace_id] == pytest.approx(expected_score, abs=1e-12)

    # 2. Tied cluster rank scores: C1={X,Z} and C2={Y,Z} both have highest_pos=3 (Z) and mean=0.2.
    tied_graph = nx.DiGraph()
    tied_graph.add_edge("X", "Z", weight=2.0)
    tied_graph.add_edge("Y", "Z", weight=2.0)
    tied_node_scores = {"X": 0.1, "Y": 0.1, "Z": 0.3}
    tied_invocations = pd.DataFrame(
        [
            {"trace_id": "T_xz", "source": "X", "target": "Z", "anomaly_severity": 2.0},
            {"trace_id": "T_yz", "source": "Y", "target": "Z", "anomaly_severity": 1.5},
        ]
    )
    our_tied = prioritize_traces(tied_invocations, tied_graph, tied_node_scores)
    ref_tied_records = [
        {
            "trace_id": row.trace_id,
            "source": row.source,
            "target": row.target,
            "alpha_product": row.anomaly_severity,
        }
        for row in tied_invocations.itertuples(index=False)
    ]
    ref_tied = ref_prioritize(ref_tied_records, tied_graph, tied_node_scores)
    for trace_id, expected_score in ref_tied.items():
        assert our_tied.trace_scores[trace_id] == pytest.approx(expected_score, abs=1e-12)


def test_authors_stage3_matches_reference_on_six_real_cases() -> None:
    """Compare Stage 3 trace scores against reference_care on 6 real TrainTicket cases (12 SCGs)."""
    ref_prioritize = _extract_reference_stage3_function()
    if not DATASET_ROOT.is_dir():
        pytest.skip("data/raw/A/ is absent (excluded from Git); skipping real-case Stage 3 comparison.")

    authors = get_profile("authors")
    history_caches = load_or_build_all_history_caches(DATASET_ROOT / "uninjection", CACHE_DIR)
    sample_cases = [
        ("microservice", DATASET_ROOT / "microservice" / "test" / "basic_abort_1011.pkl"),
        ("microservice", DATASET_ROOT / "microservice" / "test" / "admin-order_abort_1011.pkl"),
        ("microservice", DATASET_ROOT / "microservice" / "test" / "price_delay_1014.pkl"),
        ("double_roots", DATASET_ROOT / "microservice" / "double_roots" / "station+basic_delay_1021.pkl"),
        ("api", DATASET_ROOT / "API" / "test" / "basic_delay_0414.pkl"),
        ("container", DATASET_ROOT / "container" / "test" / "basic_delay_0415.pkl"),
    ]

    graphs_matched = 0
    for category, case_path in sample_cases:
        loaded_case = load_fault_case(case_path, category)
        layout_history = history_caches[infer_layout_for_metrics(loaded_case.summary.metrics)]
        feature_res = select_affected_metrics(
            loaded_case.invocations, loaded_case.summary.metrics, layout_history, th1=authors.th1
        )
        det_res = detect_and_score_invocations(
            loaded_case.invocations,
            feature_res.affected_metrics_by_edge,
            history_stats=layout_history,
            baseline_mode=authors.baseline_mode,
            th2=authors.th2,
            std_floor_mode=authors.std_floor_mode,
        )
        graphs = build_service_call_graphs(
            det_res.annotated_invocations,
            normal_edge_weight_mode=authors.normal_edge_weight_mode,
        )
        annotated = det_res.annotated_invocations

        for label_value, graph in ((1, graphs.abnormal_scg), (0, graphs.normal_scg)):
            subset_df = annotated.loc[annotated["trace_detector_label"] == label_value]
            if subset_df.empty or graph.number_of_nodes() == 0:
                continue

            comm_res = detect_communities_heuristic(
                graph,
                weight_threshold=authors.community_weight_threshold,
                traversal=authors.community_heuristic_traversal,
                sort_order=authors.community_heuristic_sort,
            )
            rank_res = rank_nodes_with_communities(
                graph,
                comm_res,
                alpha=authors.pagerank_alpha,
                node_score_weight=authors.node_score_weight,
                community_score_weight=authors.community_score_weight,
            )
            our_stage3 = prioritize_traces(subset_df, graph, rank_res.node_scores)

            ref_records = [
                {
                    "trace_id": str(row.trace_id),
                    "source": str(row.source),
                    "target": str(row.target),
                    "alpha_product": float(row.anomaly_severity),
                }
                for row in subset_df[["trace_id", "source", "target", "anomaly_severity"]].itertuples(
                    index=False
                )
            ]
            ref_stage3 = ref_prioritize(ref_records, graph, rank_res.node_scores)

            assert set(our_stage3.trace_scores.keys()) == set(ref_stage3.keys())
            for trace_id, expected_score in ref_stage3.items():
                assert our_stage3.trace_scores[trace_id] == pytest.approx(expected_score, abs=1e-12)
            graphs_matched += 1

    assert graphs_matched == 12
