"""Unit and upstream-comparison tests for CARE Stage 4 (Equations 10-11 & ranking)."""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import pandas as pd
import pytest

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.call_graph import build_service_call_graphs
from care_rca.community_detection import detect_communities_heuristic
from care_rca.config import get_profile
from care_rca.data_loader import FaultCaseSummary, load_fault_case
from care_rca.evaluation import evaluate_case, summarize_evaluations
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.node_ranking import rank_nodes_with_communities
from care_rca.trace_prioritization import prioritize_traces
from care_rca.weighted_spectrum import (
    compute_weighted_spectrum,
    rank_weighted_spectrum,
    run_care_case,
    score_m2_weighted,
    score_ochiai_weighted,
)

REFERENCE_SINGLE_ROOT_PATH = Path("reference_care/CARE/weightedSpectrumAnalysis.py")
REFERENCE_DOUBLE_ROOT_PATH = Path("reference_care/CARE/weighted SpectrumAnalysis-doubleRoots.py")
DATASET_ROOT = Path("data/raw/A")
CACHE_DIR = Path("data/processed")


def _extract_weighted_count_services(script_path: Path) -> Callable[..., Any]:
    """Extract weighted_count_services via AST without executing GUI/top-level imports."""
    if not script_path.is_file():
        pytest.skip(f"{script_path} is absent (excluded from Git); skipping upstream Stage 4 comparison.")

    source_text = script_path.read_text(encoding="utf-8")
    parsed_ast = ast.parse(source_text)
    for node in parsed_ast.body:
        if isinstance(node, ast.FunctionDef) and node.name == "weighted_count_services":
            segment = ast.get_source_segment(source_text, node)
            if segment is None:
                raise RuntimeError(f"Failed to extract weighted_count_services from {script_path}")
            namespace: dict[str, Any] = {}
            exec(segment, namespace)
            return namespace["weighted_count_services"]
    raise RuntimeError(f"weighted_count_services not found in {script_path}")


def _reference_stage4_rank(
    weighted_count_services_fn: Callable[..., Any],
    at_graph: nx.DiGraph,
    nt_graph: nx.DiGraph,
    at_trace_order: dict[str, float],
    nt_trace_order: dict[str, float],
    abnormal_traces: list[dict[str, Any]],
    normal_traces: list[dict[str, Any]],
    at_node_scores: dict[str, float],
    nt_node_scores: dict[str, float],
    formula: str = "ochiai",
) -> dict[str, tuple[float, int]]:
    """Mirror lines 89-148 of reference_care CARE Stage 4 scripts."""
    o_ef, o_nf = weighted_count_services_fn(at_graph, at_trace_order, abnormal_traces)
    o_ep, o_np = weighted_count_services_fn(nt_graph, nt_trace_order, normal_traces)

    o_ef_w: dict[str, float] = {}
    o_nf_w: dict[str, float] = {}
    o_ep_w: dict[str, float] = {}
    o_np_w: dict[str, float] = {}
    for node in at_graph.nodes():
        o_ef_w[node] = o_ef.get(node, 0) * at_node_scores.get(node, 1)
        o_nf_w[node] = o_nf.get(node, 0) * at_node_scores.get(node, 1)
    for node in nt_graph.nodes():
        o_ep_w[node] = o_ep.get(node, 0) * nt_node_scores.get(node, 1)
        o_np_w[node] = o_np.get(node, 0) * nt_node_scores.get(node, 1)

    candidates: dict[str, float] = {}
    for node in set(at_graph.nodes()) | set(nt_graph.nodes()):
        try:
            if formula == "ochiai":
                candidates[node] = o_ef_w.get(node, 0) / math.sqrt(
                    (o_ef_w.get(node, 0) + o_ep_w.get(node, 0))
                    * (o_ef_w.get(node, 0) + o_nf_w.get(node, 0))
                )
            elif formula == "m2":
                candidates[node] = o_ef_w.get(node, 0) / (
                    o_ef_w.get(node, 0)
                    + o_np_w.get(node, 0)
                    + (2 * o_ep_w.get(node, 0))
                    + (2 * o_nf_w.get(node, 0))
                )
            else:
                raise ValueError(formula)
        except ZeroDivisionError:
            candidates[node] = 0.0

    sorted_candidates = sorted(candidates.items(), key=lambda item: item[1], reverse=True)
    rank = 0
    prev_score: float | None = None
    ranked: dict[str, tuple[float, int]] = {}
    for service, score in sorted_candidates:
        if prev_score != score:
            rank += 1
        ranked[service] = (score, rank)
        prev_score = score
    return ranked


def _build_hand_worked_stage4_inputs() -> tuple[
    nx.DiGraph,
    nx.DiGraph,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, float],
    dict[str, float],
    dict[str, float],
    dict[str, float],
]:
    """Create a small fixture covering both-graph, abn-only, and norm-only services."""
    abn_graph = nx.DiGraph()
    abn_graph.add_edge("A", "B", weight=3.0)
    abn_graph.add_edge("B", "C", weight=3.0)

    norm_graph = nx.DiGraph()
    norm_graph.add_edge("A", "D", weight=2.0)

    abn_invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "A", "target": "B"},
            {"trace_id": "T1", "source": "B", "target": "C"},
            {"trace_id": "T2", "source": "A", "target": "B"},
        ]
    )
    norm_invocations = pd.DataFrame(
        [
            {"trace_id": "T3", "source": "A", "target": "D"},
        ]
    )
    abn_node_scores = {"A": 0.4, "B": 0.5, "C": 0.1}
    norm_node_scores = {"A": 0.6, "D": 0.4}
    abn_trace_scores = {"T1": 3.0, "T2": 1.0}
    norm_trace_scores = {"T3": 2.0}
    return (
        abn_graph,
        norm_graph,
        abn_invocations,
        norm_invocations,
        abn_node_scores,
        norm_node_scores,
        abn_trace_scores,
        norm_trace_scores,
    )


def test_hand_worked_stage4_single_graph_cancellation_and_counting_modes() -> None:
    """Verify Eq. 10-11, single-graph handling, Ochiai node cancellation, and invocation_else vs trace_exclusion."""
    (
        abn_graph,
        norm_graph,
        abn_inv,
        norm_inv,
        abn_nodes,
        norm_nodes,
        abn_traces,
        norm_traces,
    ) = _build_hand_worked_stage4_inputs()

    spec_excl = compute_weighted_spectrum(
        abn_graph,
        norm_graph,
        abn_inv,
        norm_inv,
        abn_nodes,
        norm_nodes,
        abn_traces,
        norm_traces,
        non_coverage_mode="trace_exclusion",
    )
    # D appears only in nt_graph -> o_ef = o_nf = 0 -> Ochiai = 0.0.
    assert spec_excl["D"].in_abnormal_graph is False
    assert spec_excl["D"].in_normal_graph is True
    assert spec_excl["D"].o_ef == 0.0
    assert score_ochiai_weighted(spec_excl["D"]) == 0.0

    # B is only in at_graph: O_ef = 0.5*(3+1)=2.0, O_nf = 0.0 -> Ochiai cancels to sqrt(4/(4+0)) = 1.0.
    assert spec_excl["B"].node_score_cancelled_in_ochiai is True
    assert spec_excl["B"].cancellation_reason == "absent_from_normal_graph"
    assert score_ochiai_weighted(spec_excl["B"]) == pytest.approx(1.0)

    # C is only in at_graph (only in T1): under trace_exclusion, S_ef=3.0, S_nf=1.0 -> sqrt(3/4).
    assert spec_excl["C"].o_ef == pytest.approx(0.3)
    assert spec_excl["C"].o_nf == pytest.approx(0.1)
    assert score_ochiai_weighted(spec_excl["C"]) == pytest.approx(math.sqrt(3.0 / 4.0))

    # Algebra check: shrinking abn_node_score for C from 0.1 to 0.02 leaves C's Ochiai unchanged!
    spec_rescaled_c = compute_weighted_spectrum(
        abn_graph,
        norm_graph,
        abn_inv,
        norm_inv,
        {"A": 0.4, "B": 0.5, "C": 0.02},
        norm_nodes,
        abn_traces,
        norm_traces,
        non_coverage_mode="trace_exclusion",
    )
    assert score_ochiai_weighted(spec_rescaled_c["C"]) == pytest.approx(
        score_ochiai_weighted(spec_excl["C"]), abs=1e-12
    )

    # A is in both graphs -> cancellation is False, and changing A's abnormal node score changes its score.
    assert spec_excl["A"].node_score_cancelled_in_ochiai is False
    assert spec_excl["A"].cancellation_reason is None
    score_a_orig = score_ochiai_weighted(spec_excl["A"])
    score_a_mod = score_ochiai_weighted(
        compute_weighted_spectrum(
            abn_graph,
            norm_graph,
            abn_inv,
            norm_inv,
            {"A": 0.9, "B": 0.5, "C": 0.1},
            norm_nodes,
            abn_traces,
            norm_traces,
            non_coverage_mode="trace_exclusion",
        )["A"]
    )
    assert score_a_mod != pytest.approx(score_a_orig)

    # Under invocation_else, T1 touches both A->B and B->C; A misses B->C so T1 also enters A's S_nf!
    spec_inv = compute_weighted_spectrum(
        abn_graph,
        norm_graph,
        abn_inv,
        norm_inv,
        abn_nodes,
        norm_nodes,
        abn_traces,
        norm_traces,
        non_coverage_mode="invocation_else",
    )
    assert spec_inv["A"].unweighted_o_nf == pytest.approx(3.0)
    assert spec_excl["A"].unweighted_o_nf == pytest.approx(0.0)


def test_empty_normal_graph_empty_abnormal_graph_and_zero_trace_scores() -> None:
    """Empty normal_scg and zero trace_score values must rank cleanly with zero NaN/inf."""
    abn_graph = nx.DiGraph()
    abn_graph.add_edge("svc_a", "svc_b", weight=2.0)
    abn_graph.add_edge("svc_b", "svc_c", weight=2.0)
    abn_inv = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "svc_a", "target": "svc_b"},
            {"trace_id": "T2", "source": "svc_b", "target": "svc_c"},
        ]
    )
    empty_norm_graph = nx.DiGraph()
    empty_norm_inv = abn_inv.iloc[0:0]

    weighted = compute_weighted_spectrum(
        abnormal_graph=abn_graph,
        normal_graph=empty_norm_graph,
        abnormal_invocations=abn_inv,
        normal_invocations=empty_norm_inv,
        abnormal_node_scores={"svc_a": 0.4, "svc_b": 0.4, "svc_c": 0.2},
        normal_node_scores={},
        abnormal_trace_scores={"T1": 2.5, "T2": 0.0},
        normal_trace_scores={},
        non_coverage_mode="trace_exclusion",
    )
    for svc in ("svc_a", "svc_b", "svc_c"):
        assert weighted[svc].node_score_cancelled_in_ochiai is True
        assert weighted[svc].cancellation_reason == "empty_normal_graph"

    ranked = rank_weighted_spectrum(weighted, risk_factor="ochiai")
    by_svc = {entry.service: entry for entry in ranked}
    # svc_c is only in T2 (trace_score = 0.0) -> denominator zero -> clean 0.0 score.
    assert by_svc["svc_c"].suspiciousness_score == 0.0
    assert by_svc["svc_a"].suspiciousness_score == pytest.approx(1.0)
    for entry in ranked:
        assert math.isfinite(entry.suspiciousness_score)

    # Empty abnormal and empty normal graphs produce an empty candidate list safely.
    assert (
        compute_weighted_spectrum(
            nx.DiGraph(),
            nx.DiGraph(),
            empty_norm_inv,
            empty_norm_inv,
            {},
            {},
            {},
            {},
        )
        == {}
    )
    assert rank_weighted_spectrum({}) == []


def test_double_root_m2_formula_and_evaluation_asp_metric() -> None:
    """Verify standard SBFL M2 and ASP reporting in summarize_evaluations."""
    (
        abn_graph,
        norm_graph,
        abn_inv,
        norm_inv,
        abn_nodes,
        norm_nodes,
        abn_traces,
        norm_traces,
    ) = _build_hand_worked_stage4_inputs()
    weighted = compute_weighted_spectrum(
        abn_graph,
        norm_graph,
        abn_inv,
        norm_inv,
        abn_nodes,
        norm_nodes,
        abn_traces,
        norm_traces,
        non_coverage_mode="invocation_else",
    )
    # Check exact M2 formula against manual arithmetic on A:
    spec_a = weighted["A"]
    expected_m2 = spec_a.o_ef / (spec_a.o_ef + spec_a.o_np + 2.0 * spec_a.o_ep + 2.0 * spec_a.o_nf)
    assert score_m2_weighted(spec_a) == pytest.approx(expected_m2)

    ranked_ochiai = rank_weighted_spectrum(weighted, risk_factor="ochiai")
    ranked_m2 = rank_weighted_spectrum(weighted, risk_factor="m2_standard")
    assert len(ranked_ochiai) == len(ranked_m2) == 4

    summary_single = FaultCaseSummary(
        case_id="case_single",
        category="microservice",
        trace_count=3,
        abnormal_trace_count=2,
        services=("A", "B", "C", "D"),
        metrics=("latency",),
        true_root_causes=("B",),
    )
    ev_summary = summarize_evaluations([evaluate_case(summary_single, ranked_ochiai)])
    assert ev_summary["single_root"]["worst_case"]["observable_only"]["asp"] == pytest.approx(0.0)


def test_authors_stage4_matches_reference_on_hand_worked() -> None:
    """Compare Stage 4 weighted counts, scores, and dense ranks against reference_care on hand-worked input."""
    ref_wcs = _extract_weighted_count_services(REFERENCE_SINGLE_ROOT_PATH)
    (
        abn_graph,
        norm_graph,
        abn_inv,
        norm_inv,
        abn_nodes,
        norm_nodes,
        abn_traces,
        norm_traces,
    ) = _build_hand_worked_stage4_inputs()

    weighted = compute_weighted_spectrum(
        abn_graph,
        norm_graph,
        abn_inv,
        norm_inv,
        abn_nodes,
        norm_nodes,
        abn_traces,
        norm_traces,
        non_coverage_mode="invocation_else",
    )
    abn_records = abn_inv.to_dict(orient="records")
    norm_records = norm_inv.to_dict(orient="records")

    for risk_factor, ref_formula in (("ochiai", "ochiai"), ("m2_standard", "m2")):
        our_ranked = rank_weighted_spectrum(weighted, risk_factor=risk_factor)
        ref_ranked = _reference_stage4_rank(
            ref_wcs,
            abn_graph,
            norm_graph,
            abn_traces,
            norm_traces,
            abn_records,
            norm_records,
            abn_nodes,
            norm_nodes,
            formula=ref_formula,
        )
        assert {entry.service for entry in our_ranked} == set(ref_ranked.keys())
        for entry in our_ranked:
            ref_score, ref_rank = ref_ranked[entry.service]
            assert entry.suspiciousness_score == pytest.approx(ref_score, abs=1e-12)
            assert entry.dense_rank == ref_rank


def test_authors_stage4_matches_reference_final_ranking_on_six_real_cases() -> None:
    """Compare authors Stage 4 final rankings against reference_care on 6 real TrainTicket cases."""
    ref_single_wcs = _extract_weighted_count_services(REFERENCE_SINGLE_ROOT_PATH)
    ref_double_wcs = _extract_weighted_count_services(REFERENCE_DOUBLE_ROOT_PATH)
    if not DATASET_ROOT.is_dir():
        pytest.skip("data/raw/A/ is absent (excluded from Git); skipping real-case Stage 4 comparison.")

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

    comparisons_matched = 0
    for category, case_path in sample_cases:
        loaded_case = load_fault_case(case_path, category)
        history = history_caches[infer_layout_for_metrics(loaded_case.summary.metrics)]

        # Run Stages 1-3 cleanly to feed exact shared intermediate inputs into Stage 4 vs. reference_care.
        feat_res = select_affected_metrics(
            loaded_case.invocations, loaded_case.summary.metrics, history, th1=authors.th1
        )
        det_res = detect_and_score_invocations(
            loaded_case.invocations,
            feat_res.affected_metrics_by_edge,
            history_stats=history,
            baseline_mode=authors.baseline_mode,
            th2=authors.th2,
            std_floor_mode=authors.std_floor_mode,
        )
        annotated = det_res.annotated_invocations
        graphs = build_service_call_graphs(annotated, normal_edge_weight_mode=authors.normal_edge_weight_mode)
        abn_comm = detect_communities_heuristic(
            graphs.abnormal_scg,
            weight_threshold=authors.community_weight_threshold,
            traversal=authors.community_heuristic_traversal,
            sort_order=authors.community_heuristic_sort,
        )
        norm_comm = detect_communities_heuristic(
            graphs.normal_scg,
            weight_threshold=authors.community_weight_threshold,
            traversal=authors.community_heuristic_traversal,
            sort_order=authors.community_heuristic_sort,
        )
        abn_rank = rank_nodes_with_communities(
            graphs.abnormal_scg,
            abn_comm,
            alpha=authors.pagerank_alpha,
            node_score_weight=authors.node_score_weight,
            community_score_weight=authors.community_score_weight,
        )
        norm_rank = rank_nodes_with_communities(
            graphs.normal_scg,
            norm_comm,
            alpha=authors.pagerank_alpha,
            node_score_weight=authors.node_score_weight,
            community_score_weight=authors.community_score_weight,
        )
        abn_inv = annotated.loc[annotated["trace_detector_label"] == 1]
        norm_inv = annotated.loc[annotated["trace_detector_label"] == 0]
        abn_traces = prioritize_traces(abn_inv, graphs.abnormal_scg, abn_rank.node_scores)
        norm_traces = prioritize_traces(norm_inv, graphs.normal_scg, norm_rank.node_scores)

        abn_records = [
            {"trace_id": str(r.trace_id), "source": str(r.source), "target": str(r.target)}
            for r in abn_inv[["trace_id", "source", "target"]].itertuples(index=False)
        ]
        norm_records = [
            {"trace_id": str(r.trace_id), "source": str(r.source), "target": str(r.target)}
            for r in norm_inv[["trace_id", "source", "target"]].itertuples(index=False)
        ]

        our_res = run_care_case(loaded_case, history, authors, risk_factor="ochiai", tie_tolerance=0.0)
        ref_ochiai = _reference_stage4_rank(
            ref_single_wcs,
            graphs.abnormal_scg,
            graphs.normal_scg,
            abn_traces.trace_scores,
            norm_traces.trace_scores,
            abn_records,
            norm_records,
            abn_rank.node_scores,
            norm_rank.node_scores,
            formula="ochiai",
        )
        assert {e.service for e in our_res.ranked_services} == set(ref_ochiai.keys())
        for entry in our_res.ranked_services:
            ref_score, ref_rank = ref_ochiai[entry.service]
            assert entry.suspiciousness_score == pytest.approx(ref_score, abs=1e-12)
            assert entry.dense_rank == ref_rank
        comparisons_matched += 1

        if category == "double_roots":
            our_m2 = run_care_case(loaded_case, history, authors, risk_factor="m2_standard", tie_tolerance=0.0)
            ref_m2 = _reference_stage4_rank(
                ref_double_wcs,
                graphs.abnormal_scg,
                graphs.normal_scg,
                abn_traces.trace_scores,
                norm_traces.trace_scores,
                abn_records,
                norm_records,
                abn_rank.node_scores,
                norm_rank.node_scores,
                formula="m2",
            )
            for entry in our_m2.ranked_services:
                ref_score, ref_rank = ref_m2[entry.service]
                assert entry.suspiciousness_score == pytest.approx(ref_score, abs=1e-12)
                assert entry.dense_rank == ref_rank
            comparisons_matched += 1

    # 6 Ochiai real cases + 1 M2 double-root case = 7 upstream real-case comparisons.
    assert comparisons_matched == 7


def test_uniform_node_scores_diagnostic_runs_cleanly_on_real_case() -> None:
    """Verify uniform_node_scores=True diagnostic works cleanly on a real case."""
    if not DATASET_ROOT.is_dir():
        pytest.skip("data/raw/A/ is absent (excluded from Git); skipping real-case diagnostic test.")

    case_path = DATASET_ROOT / "microservice" / "test" / "basic_abort_1011.pkl"
    loaded_case = load_fault_case(case_path, "microservice")
    history_caches = load_or_build_all_history_caches(DATASET_ROOT / "uninjection", CACHE_DIR)
    history = history_caches[infer_layout_for_metrics(loaded_case.summary.metrics)]

    authors = get_profile("authors")
    res_uniform = run_care_case(loaded_case, history, authors, uniform_node_scores=True)
    assert len(res_uniform.ranked_services) > 0
    for entry in res_uniform.ranked_services:
        assert math.isfinite(entry.suspiciousness_score)

    res_ds = run_care_case(loaded_case, history, authors, trace_label_source="dataset_label")
    assert len(res_ds.ranked_services) > 0
    res_plus1 = run_care_case(loaded_case, history, authors, feature_threshold_offset=1.0)
    assert len(res_plus1.ranked_services) > 0
