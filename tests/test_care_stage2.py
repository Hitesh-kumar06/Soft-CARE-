"""Unit and upstream-comparison tests for CARE Stage 2 (Algorithm 2 & Equation 4)."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import networkx as nx
import pytest

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.call_graph import build_service_call_graphs
from care_rca.community_detection import detect_communities_heuristic
from care_rca.config import get_profile
from care_rca.data_loader import load_fault_case
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.node_ranking import rank_nodes_with_communities

REFERENCE_WEIGHTED_SPECTRUM_PATH = Path("reference_care/CARE/weightedSpectrumAnalysis.py")
DATASET_ROOT = Path("data/raw/A")
CACHE_DIR = Path("data/processed")


def _extract_reference_stage2_functions() -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Extract find_weighted_groups and global_combinational_Page_rank2 via AST only.

    Avoids executing module-level imports (TkAgg, infomap, adjustText) in reference_care.
    """
    if not REFERENCE_WEIGHTED_SPECTRUM_PATH.is_file():
        pytest.skip(
            "reference_care/CARE/weightedSpectrumAnalysis.py is absent (excluded from Git); "
            "skipping upstream Stage 2 comparison."
        )

    source_text = REFERENCE_WEIGHTED_SPECTRUM_PATH.read_text(encoding="utf-8")
    parsed_ast = ast.parse(source_text)
    target_names = {"find_weighted_groups", "global_combinational_Page_rank2"}
    extracted_sources: list[str] = []

    for node in parsed_ast.body:
        if isinstance(node, ast.FunctionDef) and node.name in target_names:
            segment = ast.get_source_segment(source_text, node)
            if segment is None:
                raise RuntimeError(f"Could not extract source for {node.name}")
            extracted_sources.append(segment)

    if len(extracted_sources) != len(target_names):
        raise RuntimeError("Missing expected Stage 2 functions in reference_care script.")

    isolated_namespace: dict[str, Any] = {"defaultdict": defaultdict, "nx": nx}
    exec("\n\n".join(extracted_sources), isolated_namespace)
    return (
        isolated_namespace["find_weighted_groups"],
        isolated_namespace["global_combinational_Page_rank2"],
    )


def _build_hand_worked_graph() -> nx.DiGraph:
    """Construct a small directed graph distinguishing outgoing_only vs bidirectional traversal."""
    graph = nx.DiGraph()
    graph.add_edge("A", "B", weight=4.0)
    graph.add_edge("B", "C", weight=5.0)
    graph.add_edge("C", "D", weight=0.5)
    return graph


def test_hand_worked_graph_authors_vs_paper_communities_and_eq4_scores() -> None:
    """Verify outgoing_only (authors) vs bidirectional (paper) and Eq. 4 PageRank math."""
    graph = _build_hand_worked_graph()

    authors_profile = get_profile("authors")
    paper_profile = get_profile("paper")

    authors_comm = detect_communities_heuristic(
        graph,
        weight_threshold=authors_profile.community_weight_threshold,
        traversal=authors_profile.community_heuristic_traversal,
        sort_order=authors_profile.community_heuristic_sort,
    )
    paper_comm = detect_communities_heuristic(
        graph,
        weight_threshold=paper_profile.community_weight_threshold,
        traversal=paper_profile.community_heuristic_traversal,
        sort_order=paper_profile.community_heuristic_sort,
    )

    assert not authors_comm.is_empty
    assert list(authors_comm.communities.values()) == [("B", "C"), ("A",), ("D",)]
    assert list(paper_comm.communities.values()) == [("B", "C", "A"), ("D",)]

    authors_rank = rank_nodes_with_communities(graph, authors_comm)
    paper_rank = rank_nodes_with_communities(graph, paper_comm)

    node_pr = nx.pagerank(graph, weight="weight", alpha=0.85)
    expected_comm_graph = nx.Graph()
    expected_comm_graph.add_nodes_from([0, 1, 2])
    expected_comm_graph.add_edge(0, 0, weight=5.0)
    expected_comm_graph.add_edge(1, 0, weight=4.0)
    expected_comm_graph.add_edge(0, 2, weight=0.5)
    expected_comm_pr = nx.pagerank(expected_comm_graph, weight="weight", alpha=0.85)

    for node_name in graph.nodes():
        cid = authors_comm.node_to_community[node_name]
        expected_score = (0.2 * node_pr[node_name] + 0.8 * expected_comm_pr[cid]) / 2.0
        assert authors_rank.node_scores[node_name] == pytest.approx(expected_score, abs=1e-12)

    assert set(paper_rank.node_scores.keys()) == {"A", "B", "C", "D"}
    assert paper_rank.community_scores[0] > paper_rank.community_scores[1]


def test_authors_profile_matches_reference_functions_on_hand_worked_and_tied_graphs() -> None:
    """Compare authors Stage 2 against reference_care functions including tied outgoing weights."""
    ref_find_groups, ref_page_rank2 = _extract_reference_stage2_functions()

    # 1. Hand-worked graph
    hand_graph = _build_hand_worked_graph()
    our_comm = detect_communities_heuristic(hand_graph, 1.0, "outgoing_only", "descending")
    our_scores = rank_nodes_with_communities(hand_graph, our_comm).node_scores

    ref_comm = ref_find_groups(hand_graph, weight_threshold=1)
    ref_scores = ref_page_rank2(hand_graph, ref_comm)

    assert {cid: list(nodes) for cid, nodes in our_comm.communities.items()} == {
        cid: info["nodes"] for cid, info in ref_comm.items()
    }
    for node_name, expected_val in ref_scores.items():
        assert our_scores[node_name] == pytest.approx(expected_val, abs=1e-12)

    # 2. Tied outgoing weights under both node insertion orders:
    # node_first and node_second both have outgoing sum 3.0 to shared_target.
    for first_seed, second_seed in [("node_first", "node_second"), ("node_second", "node_first")]:
        tied_graph = nx.DiGraph()
        tied_graph.add_edge(first_seed, "shared_target", weight=3.0)
        tied_graph.add_edge(second_seed, "shared_target", weight=3.0)

        tied_comm = detect_communities_heuristic(tied_graph, 1.0, "outgoing_only", "descending")
        tied_scores = rank_nodes_with_communities(tied_graph, tied_comm).node_scores

        ref_tied_comm = ref_find_groups(tied_graph, weight_threshold=1)
        ref_tied_scores = ref_page_rank2(tied_graph, ref_tied_comm)

        # Confirm the first-inserted tied node captures shared_target.
        assert tied_comm.communities[0] == (first_seed, "shared_target")
        assert tied_comm.communities[1] == (second_seed,)
        assert {cid: list(nodes) for cid, nodes in tied_comm.communities.items()} == {
            cid: info["nodes"] for cid, info in ref_tied_comm.items()
        }
        for node_name, expected_val in ref_tied_scores.items():
            assert tied_scores[node_name] == pytest.approx(expected_val, abs=1e-12)


def test_authors_profile_matches_reference_functions_on_real_cases() -> None:
    """Compare authors Stage 2 against reference_care on 6 real TrainTicket cases."""
    ref_find_groups, ref_page_rank2 = _extract_reference_stage2_functions()
    if not DATASET_ROOT.is_dir():
        pytest.skip("data/raw/A/ is absent (excluded from Git); skipping real-case Stage 2 comparison.")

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

    saw_tied_outgoing_weights = False
    graphs_checked = 0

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

        for graph in (graphs.abnormal_scg, graphs.normal_scg):
            if graph.number_of_nodes() == 0:
                continue
            graphs_checked += 1
            out_sums = [
                sum(d.get("weight", 1.0) for _, _, d in graph.out_edges(n, data=True))
                for n in graph.nodes()
            ]
            if len(out_sums) != len(set(out_sums)):
                saw_tied_outgoing_weights = True

            our_comm = detect_communities_heuristic(
                graph,
                weight_threshold=authors.community_weight_threshold,
                traversal=authors.community_heuristic_traversal,
                sort_order=authors.community_heuristic_sort,
            )
            our_scores = rank_nodes_with_communities(
                graph,
                our_comm,
                alpha=authors.pagerank_alpha,
                node_score_weight=authors.node_score_weight,
                community_score_weight=authors.community_score_weight,
            ).node_scores

            ref_comm = ref_find_groups(graph, weight_threshold=authors.community_weight_threshold)
            ref_scores = ref_page_rank2(graph, ref_comm)

            assert {cid: list(nodes) for cid, nodes in our_comm.communities.items()} == {
                cid: info["nodes"] for cid, info in ref_comm.items()
            }
            assert set(our_scores.keys()) == set(ref_scores.keys())
            for node_name, expected_val in ref_scores.items():
                assert our_scores[node_name] == pytest.approx(expected_val, abs=1e-12)

    assert graphs_checked == 12
    assert saw_tied_outgoing_weights


def test_empty_and_isolated_graphs_never_crash() -> None:
    """Empty SCGs return explicit empty flags; edge-free graphs return singleton communities."""
    empty_graph = nx.DiGraph()
    empty_comm = detect_communities_heuristic(empty_graph)
    empty_rank = rank_nodes_with_communities(empty_graph, empty_comm)

    assert empty_comm.is_empty is True
    assert empty_comm.communities == {}
    assert empty_rank.is_empty is True
    assert empty_rank.empty_reason == "empty_graph"
    assert empty_rank.node_scores == {}

    isolated_graph = nx.DiGraph()
    isolated_graph.add_nodes_from(["svc_a", "svc_b"])
    iso_comm = detect_communities_heuristic(isolated_graph)
    iso_rank = rank_nodes_with_communities(isolated_graph, iso_comm)

    assert not iso_comm.is_empty
    assert len(iso_comm.communities) == 2
    assert not iso_rank.is_empty
    # PR(node)=0.5 and PR(comm)=0.5 -> Eq. (4) = (0.2*0.5 + 0.8*0.5) / 2 = 0.25.
    assert iso_rank.node_scores["svc_a"] == pytest.approx(0.25)
    assert iso_rank.node_scores["svc_b"] == pytest.approx(0.25)
