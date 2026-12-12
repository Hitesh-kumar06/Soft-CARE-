"""CARE Stage 4: Weighted Spectrum Analysis (Equations 10 and 11) and final ranking."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Literal

import networkx as nx
import pandas as pd

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.call_graph import build_service_call_graphs
from care_rca.community_detection import detect_communities_heuristic
from care_rca.config import CareProfile, SpectrumNonCoverageMode
from care_rca.data_loader import LoadedFaultCase
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import EdgeMetricStats
from care_rca.node_ranking import rank_nodes_with_communities
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE, RankedService, rank_scored_services
from care_rca.trace_prioritization import prioritize_traces

RiskFactor = Literal["ochiai", "m2_standard"]


TraceLabelSource = Literal["detector", "dataset_label"]


@dataclass(frozen=True)
class WeightedServiceSpectrum:
    """Weighted spectrum statistics and cancellation metadata for one service."""

    service: str
    o_ef: float
    o_nf: float
    o_ep: float
    o_np: float
    unweighted_o_ef: float
    unweighted_o_nf: float
    unweighted_o_ep: float
    unweighted_o_np: float
    in_abnormal_graph: bool
    in_normal_graph: bool
    node_score_cancelled_in_ochiai: bool
    cancellation_reason: str | None


@dataclass(frozen=True)
class CareCaseResult:
    """End-to-end CARE Stage 1-4 outputs for one fault case."""

    case_id: str
    ranked_services: list[RankedService]
    weighted_spectrum: dict[str, WeightedServiceSpectrum]
    abnormal_graph_empty: bool
    normal_graph_empty: bool
    total_trace_count: int
    detector_abnormal_trace_count: int
    detector_normal_trace_count: int
    detector_abnormal_trace_ids: frozenset[str]
    affected_metrics_by_edge: dict[tuple[str, str], tuple[str, ...]]


def _collect_trace_services(invocations: pd.DataFrame) -> dict[str, set[str]]:
    """Map each trace_id to the set of services appearing as source or target."""
    trace_services: dict[str, set[str]] = defaultdict(set)
    if invocations.empty:
        return trace_services
    for trace_id_raw, source_raw, target_raw in invocations[
        ["trace_id", "source", "target"]
    ].itertuples(index=False, name=None):
        trace_id = str(trace_id_raw)
        trace_services[trace_id].add(str(source_raw))
        trace_services[trace_id].add(str(target_raw))
    return trace_services


def compute_graph_weighted_counts(
    graph: nx.DiGraph,
    invocations: pd.DataFrame,
    trace_scores: dict[str, float],
    non_coverage_mode: SpectrumNonCoverageMode = "invocation_else",
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute unweighted-by-node (S_e, S_n) trace-score sums for one SCG.

    Under ``invocation_else`` (matching weighted_count_services in reference_care),
    any invocation whose endpoints exclude ``service`` adds its trace_id to S_n even
    if another invocation in the same trace touched ``service``. Under
    ``trace_exclusion`` (matching Paper Eq. 11), S_n includes only traces with
    ``service not in T``.
    """
    if graph.number_of_nodes() == 0 or invocations.empty:
        return {}, {}

    s_executed: dict[str, float] = {}
    s_non_executed: dict[str, float] = {}

    if non_coverage_mode == "invocation_else":
        records = list(
            invocations[["trace_id", "source", "target"]].itertuples(index=False, name=None)
        )
        for node_raw in graph.nodes():
            service = str(node_raw)
            executed_ids: set[str] = set()
            non_executed_ids: set[str] = set()
            for trace_id_raw, source_raw, target_raw in records:
                trace_id = str(trace_id_raw)
                if str(source_raw) == service or str(target_raw) == service:
                    executed_ids.add(trace_id)
                else:
                    non_executed_ids.add(trace_id)
            s_executed[service] = float(sum(trace_scores.get(tid, 0.0) for tid in executed_ids))
            s_non_executed[service] = float(
                sum(trace_scores.get(tid, 0.0) for tid in non_executed_ids)
            )
        return s_executed, s_non_executed

    if non_coverage_mode == "trace_exclusion":
        trace_services = _collect_trace_services(invocations)
        for node_raw in graph.nodes():
            service = str(node_raw)
            executed_sum = 0.0
            non_executed_sum = 0.0
            for tid, services in trace_services.items():
                score = trace_scores.get(tid, 0.0)
                if service in services:
                    executed_sum += score
                else:
                    non_executed_sum += score
            s_executed[service] = float(executed_sum)
            s_non_executed[service] = float(non_executed_sum)
        return s_executed, s_non_executed

    raise ValueError(f"Unsupported spectrum_non_coverage_mode: {non_coverage_mode}")


def _classify_ochiai_cancellation(
    in_abnormal_graph: bool,
    in_normal_graph: bool,
    normal_graph_empty: bool,
    o_ep_weighted: float,
) -> tuple[bool, str | None]:
    """Identify when abnormal node_score cancels algebraically out of Ochiai."""
    if not in_abnormal_graph:
        return False, "absent_from_abnormal_graph"
    if o_ep_weighted != 0.0:
        return False, None
    if normal_graph_empty:
        return True, "empty_normal_graph"
    if not in_normal_graph:
        return True, "absent_from_normal_graph"
    return True, "zero_normal_trace_score"


def compute_weighted_spectrum(
    abnormal_graph: nx.DiGraph,
    normal_graph: nx.DiGraph,
    abnormal_invocations: pd.DataFrame,
    normal_invocations: pd.DataFrame,
    abnormal_node_scores: dict[str, float],
    normal_node_scores: dict[str, float],
    abnormal_trace_scores: dict[str, float],
    normal_trace_scores: dict[str, float],
    non_coverage_mode: SpectrumNonCoverageMode = "invocation_else",
) -> dict[str, WeightedServiceSpectrum]:
    """Compute Equations (10) and (11) weighted spectrum counts per service."""
    s_ef, s_nf = compute_graph_weighted_counts(
        abnormal_graph, abnormal_invocations, abnormal_trace_scores, non_coverage_mode
    )
    s_ep, s_np = compute_graph_weighted_counts(
        normal_graph, normal_invocations, normal_trace_scores, non_coverage_mode
    )

    abnormal_nodes = {str(node) for node in abnormal_graph.nodes()}
    normal_nodes = {str(node) for node in normal_graph.nodes()}
    normal_graph_empty = normal_graph.number_of_nodes() == 0

    weighted_by_service: dict[str, WeightedServiceSpectrum] = {}
    for service in sorted(abnormal_nodes | normal_nodes):
        in_abn = service in abnormal_nodes
        in_norm = service in normal_nodes

        unw_ef = s_ef.get(service, 0.0)
        unw_nf = s_nf.get(service, 0.0)
        unw_ep = s_ep.get(service, 0.0)
        unw_np = s_np.get(service, 0.0)

        # Match weightedSpectrumAnalysis.py lines 96-101 (.get(node, 1) within each graph).
        abn_weight = abnormal_node_scores.get(service, 1.0) if in_abn else 0.0
        norm_weight = normal_node_scores.get(service, 1.0) if in_norm else 0.0

        w_ef = unw_ef * abn_weight
        w_nf = unw_nf * abn_weight
        w_ep = unw_ep * norm_weight
        w_np = unw_np * norm_weight

        cancelled, reason = _classify_ochiai_cancellation(
            in_abnormal_graph=in_abn,
            in_normal_graph=in_norm,
            normal_graph_empty=normal_graph_empty,
            o_ep_weighted=w_ep,
        )
        weighted_by_service[service] = WeightedServiceSpectrum(
            service=service,
            o_ef=w_ef,
            o_nf=w_nf,
            o_ep=w_ep,
            o_np=w_np,
            unweighted_o_ef=unw_ef,
            unweighted_o_nf=unw_nf,
            unweighted_o_ep=unw_ep,
            unweighted_o_np=unw_np,
            in_abnormal_graph=in_abn,
            in_normal_graph=in_norm,
            node_score_cancelled_in_ochiai=cancelled,
            cancellation_reason=reason,
        )
    return weighted_by_service


def score_ochiai_weighted(spectrum: WeightedServiceSpectrum) -> float:
    """Compute weighted Ochiai suspiciousness score, returning 0.0 on zero denominator."""
    denominator_squared = (spectrum.o_ef + spectrum.o_ep) * (spectrum.o_ef + spectrum.o_nf)
    if denominator_squared <= 0.0:
        return 0.0
    return spectrum.o_ef / math.sqrt(denominator_squared)


def score_m2_weighted(spectrum: WeightedServiceSpectrum) -> float:
    """Compute weighted standard SBFL M2 score (used in reference doubleRoots script)."""
    denominator = spectrum.o_ef + spectrum.o_np + (2.0 * spectrum.o_ep) + (2.0 * spectrum.o_nf)
    if denominator <= 0.0:
        return 0.0
    return spectrum.o_ef / denominator


def rank_weighted_spectrum(
    weighted_spectrum: dict[str, WeightedServiceSpectrum],
    risk_factor: RiskFactor = "ochiai",
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> list[RankedService]:
    """Score and rank services from weighted spectrum statistics."""
    if not weighted_spectrum:
        return []

    if risk_factor == "ochiai":
        score_fn = score_ochiai_weighted
    elif risk_factor == "m2_standard":
        score_fn = score_m2_weighted
    else:
        raise ValueError(f"Unsupported risk factor: {risk_factor}")

    scores = {service: score_fn(spec) for service, spec in weighted_spectrum.items()}
    return rank_scored_services(scores, weighted_spectrum, tie_tolerance=tie_tolerance)


def run_care_case(
    loaded_case: LoadedFaultCase,
    history_stats: dict[tuple[str, str, str], EdgeMetricStats],
    profile: CareProfile,
    risk_factor: RiskFactor = "ochiai",
    non_coverage_mode_override: SpectrumNonCoverageMode | None = None,
    uniform_node_scores: bool = False,
    feature_threshold_offset: float = 0.0,
    trace_label_source: TraceLabelSource = "detector",
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> CareCaseResult:
    """Run CARE Stages 1 through 4 on one loaded fault case."""
    active_metrics = loaded_case.summary.metrics
    if profile.allowed_metrics is not None:
        allowed_set = set(profile.allowed_metrics)
        active_metrics = tuple(metric for metric in active_metrics if metric in allowed_set)

    feature_result = select_affected_metrics(
        loaded_case.invocations,
        active_metrics,
        history_stats,
        th1=profile.th1,
        threshold_offset=feature_threshold_offset,
    )
    detection_result = detect_and_score_invocations(
        loaded_case.invocations,
        feature_result.affected_metrics_by_edge,
        history_stats=history_stats,
        baseline_mode=profile.baseline_mode,
        th2=profile.th2,
        std_floor_mode=profile.std_floor_mode,
    )
    annotated = detection_result.annotated_invocations
    if trace_label_source not in ("detector", "dataset_label"):
        raise ValueError(f"Unsupported trace_label_source: {trace_label_source}")
    split_column = "dataset_label" if trace_label_source == "dataset_label" else "trace_detector_label"

    graphs = build_service_call_graphs(
        annotated,
        normal_edge_weight_mode=profile.normal_edge_weight_mode,
        label_column=split_column,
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

    abn_node_scores = (
        {str(node): 1.0 for node in graphs.abnormal_scg.nodes()}
        if uniform_node_scores
        else abn_rank.node_scores
    )
    norm_node_scores = (
        {str(node): 1.0 for node in graphs.normal_scg.nodes()}
        if uniform_node_scores
        else norm_rank.node_scores
    )

    abn_invocations = annotated.loc[annotated[split_column] == 1]
    norm_invocations = annotated.loc[annotated[split_column] == 0]

    abn_prioritization = prioritize_traces(abn_invocations, graphs.abnormal_scg, abn_node_scores)
    norm_prioritization = prioritize_traces(norm_invocations, graphs.normal_scg, norm_node_scores)

    non_cov_mode = non_coverage_mode_override or profile.spectrum_non_coverage_mode
    weighted_spec = compute_weighted_spectrum(
        abnormal_graph=graphs.abnormal_scg,
        normal_graph=graphs.normal_scg,
        abnormal_invocations=abn_invocations,
        normal_invocations=norm_invocations,
        abnormal_node_scores=abn_node_scores,
        normal_node_scores=norm_node_scores,
        abnormal_trace_scores=abn_prioritization.trace_scores,
        normal_trace_scores=norm_prioritization.trace_scores,
        non_coverage_mode=non_cov_mode,
    )
    ranked_services = rank_weighted_spectrum(
        weighted_spec,
        risk_factor=risk_factor,
        tie_tolerance=tie_tolerance,
    )

    detector_abn_ids = detection_result.abnormal_trace_ids
    detector_norm_count = loaded_case.summary.trace_count - len(detector_abn_ids)
    return CareCaseResult(
        case_id=loaded_case.summary.case_id,
        ranked_services=ranked_services,
        weighted_spectrum=weighted_spec,
        abnormal_graph_empty=graphs.abnormal_scg.number_of_nodes() == 0,
        normal_graph_empty=graphs.normal_scg.number_of_nodes() == 0,
        total_trace_count=loaded_case.summary.trace_count,
        detector_abnormal_trace_count=len(detector_abn_ids),
        detector_normal_trace_count=detector_norm_count,
        detector_abnormal_trace_ids=detector_abn_ids,
        affected_metrics_by_edge=feature_result.affected_metrics_by_edge,
    )
