"""Part 5: Soft-CARE using continuous trace severity evidence blended with trace labels."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import networkx as nx
import pandas as pd

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.call_graph import NormalEdgeWeightMode, ServiceCallGraphs
from care_rca.community_detection import detect_communities_heuristic
from care_rca.config import CareProfile, get_profile
from care_rca.data_loader import FaultCaseSummary, LoadedFaultCase
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import EdgeMetricStats
from care_rca.node_ranking import rank_nodes_with_communities
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE, RankedService
from care_rca.trace_prioritization import (
    TracePrioritizationResult,
    cluster_traces_by_sequence,
    compute_cluster_rank_scores,
    compute_trace_average_alpha,
    normalize_cluster_scores,
    order_clusters_by_diversity,
)
from care_rca.weighted_spectrum import (
    RiskFactor,
    TraceLabelSource,
    WeightedServiceSpectrum,
    compute_weighted_spectrum,
    rank_weighted_spectrum,
)

SeveritySource = Literal["authors", "paper"]
SeverityMode = Literal["full_double_count", "severity_once"]


@dataclass(frozen=True)
class SoftCareParams:
    """Hyperparameters controlling Soft-CARE trace weighting and severity usage."""

    blend: float
    midpoint: float
    steepness: float
    evidence_severity_source: SeveritySource = "paper"
    severity_mode: SeverityMode = "full_double_count"


@dataclass(frozen=True)
class FractionalGraphEdgeStats:
    """Threshold behavior of edge weights relative to community weight_threshold = 1.0."""

    abnormal_total_edges: int
    abnormal_edges_gt_threshold: int
    abnormal_edges_le_threshold: int
    normal_total_edges: int
    normal_edges_gt_threshold: int
    normal_edges_le_threshold: int
    abnormal_communities: int
    normal_communities: int


@dataclass(frozen=True)
class SoftCareCaseResult:
    """End-to-end Soft-CARE outputs for one fault case."""

    case_id: str
    ranked_services: list[RankedService]
    weighted_spectrum: dict[str, WeightedServiceSpectrum]
    abnormal_graph_empty: bool
    normal_graph_empty: bool
    trace_abnormal_weights: dict[str, float]
    edge_threshold_stats: FractionalGraphEdgeStats


@dataclass(frozen=True)
class PreparedSoftCareCase:
    """Precomputed Stage 1 annotations and severities reusable across noise/grid runs."""

    summary: FaultCaseSummary
    annotated_by_profile: dict[str, pd.DataFrame]
    mean_severity_by_source: dict[str, dict[str, float]]
    dataset_labels_by_trace: dict[str, int]
    detector_labels_by_profile: dict[str, dict[str, int]]


def compute_logistic_evidence(
    mean_severity: float,
    midpoint: float,
    steepness: float,
) -> float:
    """Compute logistic(steepness * (log(mean_severity) - midpoint)) safely."""
    safe_severity = max(float(mean_severity), 1e-12)
    exponent = float(steepness) * (math.log(safe_severity) - float(midpoint))
    # Clamp extreme exponents to keep exp() finite under heavy-tailed historical severities.
    if exponent >= 60.0:
        return 1.0
    if exponent <= -60.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-exponent))


def compute_trace_soft_weights(
    detector_labels_by_trace: dict[str, int],
    evidence_mean_severity_by_trace: dict[str, float],
    params: SoftCareParams,
) -> dict[str, float]:
    """Compute p(T) = (1 - blend) * detector_label(T) + blend * evidence(T) in [0, 1]."""
    if not (0.0 <= params.blend <= 1.0):
        raise ValueError(f"blend must be in [0, 1], got {params.blend}")

    trace_weights: dict[str, float] = {}
    for trace_id, det_label in detector_labels_by_trace.items():
        if params.blend == 0.0:
            trace_weights[trace_id] = float(det_label)
            continue
        mean_sev = evidence_mean_severity_by_trace.get(trace_id, 1.0)
        evidence = compute_logistic_evidence(mean_sev, params.midpoint, params.steepness)
        p_value = (1.0 - params.blend) * float(det_label) + params.blend * evidence
        trace_weights[trace_id] = min(1.0, max(0.0, p_value))
    return trace_weights


def _build_soft_directed_graph(
    invocations: pd.DataFrame,
    side_weights_by_trace: dict[str, float],
    use_alpha_weights: bool,
) -> nx.DiGraph:
    """Build one directed SCG over non-zero side-weight traces using p * edge_increment."""
    graph = nx.DiGraph()
    if invocations.empty:
        return graph

    for trace_id_raw, source_raw, target_raw, severity_raw in invocations[
        ["trace_id", "source", "target", "anomaly_severity"]
    ].itertuples(index=False, name=None):
        side_weight = side_weights_by_trace.get(str(trace_id_raw), 0.0)
        if side_weight <= 0.0:
            continue
        source_service = str(source_raw)
        target_service = str(target_raw)
        base_increment = float(severity_raw) if use_alpha_weights else 1.0
        edge_increment = side_weight * base_increment

        if graph.has_edge(source_service, target_service):
            graph[source_service][target_service]["weight"] += edge_increment
        else:
            graph.add_edge(source_service, target_service, weight=edge_increment)
    return graph


def build_soft_call_graphs(
    annotated_invocations: pd.DataFrame,
    abnormal_weights_by_trace: dict[str, float],
    normal_weights_by_trace: dict[str, float],
    normal_edge_weight_mode: NormalEdgeWeightMode,
    severity_mode: SeverityMode = "full_double_count",
) -> ServiceCallGraphs:
    """Build soft abnormal and normal SCGs excluding zero-weight traces from each side."""
    use_abn_alpha = severity_mode == "full_double_count"
    use_norm_alpha = (
        normal_edge_weight_mode == "sum_alpha" and severity_mode == "full_double_count"
    )
    abnormal_scg = _build_soft_directed_graph(
        annotated_invocations, abnormal_weights_by_trace, use_alpha_weights=use_abn_alpha
    )
    normal_scg = _build_soft_directed_graph(
        annotated_invocations, normal_weights_by_trace, use_alpha_weights=use_norm_alpha
    )
    return ServiceCallGraphs(abnormal_scg=abnormal_scg, normal_scg=normal_scg)


def prioritize_soft_traces(
    invocations: pd.DataFrame,
    graph: nx.DiGraph,
    node_scores: dict[str, float],
    side_weights_by_trace: dict[str, float],
    severity_mode: SeverityMode = "full_double_count",
) -> TracePrioritizationResult:
    """Run Stage 3 on positive side-weight traces and scale trace_scores by side weight."""
    if invocations.empty or graph.number_of_nodes() == 0 or not node_scores:
        return TracePrioritizationResult(
            trace_scores={},
            order_values={},
            average_alphas={},
            cluster_count=0,
            is_empty=True,
            empty_reason="empty_inputs",
        )

    clusters = cluster_traces_by_sequence(invocations)
    cluster_rank_scores = compute_cluster_rank_scores(clusters, graph, node_scores)
    normalized_scores = normalize_cluster_scores(cluster_rank_scores)
    ordered_cluster_scores = order_clusters_by_diversity(clusters, normalized_scores)

    if severity_mode == "full_double_count":
        average_alphas = compute_trace_average_alpha(invocations)
    elif severity_mode == "severity_once":
        average_alphas = {
            str(tid): 1.0 for tid in invocations["trace_id"].astype(str).unique()
        }
    else:
        raise ValueError(f"Unsupported severity_mode: {severity_mode}")

    trace_to_order_value: dict[str, float] = {}
    for cluster in clusters:
        cluster_order_score = ordered_cluster_scores[cluster.cluster_id]
        for trace_id in cluster.trace_ids:
            trace_to_order_value[trace_id] = cluster_order_score

    weighted_trace_scores: dict[str, float] = {}
    order_values: dict[str, float] = {}
    for trace_id, avg_alpha in average_alphas.items():
        order_val = trace_to_order_value.get(trace_id, 0.0)
        order_values[trace_id] = order_val
        weighted_trace_scores[trace_id] = side_weights_by_trace[trace_id] * (order_val + avg_alpha)

    return TracePrioritizationResult(
        trace_scores=weighted_trace_scores,
        order_values=order_values,
        average_alphas=average_alphas,
        cluster_count=len(clusters),
        is_empty=False,
        empty_reason=None,
    )


def _summarize_edge_thresholds(
    graphs: ServiceCallGraphs,
    weight_threshold: float,
    abn_comm_count: int,
    norm_comm_count: int,
) -> FractionalGraphEdgeStats:
    """Count how many fractional edges sit above vs. at/below community weight_threshold."""
    abn_gt = sum(
        1 for _, _, d in graphs.abnormal_scg.edges(data=True) if float(d["weight"]) > weight_threshold
    )
    abn_total = graphs.abnormal_scg.number_of_edges()
    norm_gt = sum(
        1 for _, _, d in graphs.normal_scg.edges(data=True) if float(d["weight"]) > weight_threshold
    )
    norm_total = graphs.normal_scg.number_of_edges()
    return FractionalGraphEdgeStats(
        abnormal_total_edges=abn_total,
        abnormal_edges_gt_threshold=abn_gt,
        abnormal_edges_le_threshold=abn_total - abn_gt,
        normal_total_edges=norm_total,
        normal_edges_gt_threshold=norm_gt,
        normal_edges_le_threshold=norm_total - norm_gt,
        abnormal_communities=abn_comm_count,
        normal_communities=norm_comm_count,
    )


def _compute_stage1_invocations(
    loaded_case: LoadedFaultCase,
    history_stats: dict[tuple[str, str], dict[str, EdgeMetricStats]],
    profile: CareProfile,
) -> pd.DataFrame:
    """Compute Stage 1 annotated invocations cleanly for one profile."""
    active_metrics = loaded_case.summary.metrics
    if profile.allowed_metrics is not None:
        allowed_set = set(profile.allowed_metrics)
        active_metrics = tuple(metric for metric in active_metrics if metric in allowed_set)

    feature_result = select_affected_metrics(
        loaded_case.invocations,
        active_metrics,
        history_stats,
        th1=profile.th1,
    )
    detection_result = detect_and_score_invocations(
        loaded_case.invocations,
        feature_result.affected_metrics_by_edge,
        history_stats=history_stats,
        baseline_mode=profile.baseline_mode,
        th2=profile.th2,
        std_floor_mode=profile.std_floor_mode,
    )
    return detection_result.annotated_invocations


def prepare_soft_care_case(
    loaded_case: LoadedFaultCase,
    history_stats: dict[tuple[str, str], dict[str, EdgeMetricStats]],
    ranking_profiles: tuple[CareProfile, ...],
    evidence_sources: tuple[SeveritySource, ...] = ("paper",),
) -> PreparedSoftCareCase:
    """Run Stage 1 once per needed profile/evidence source for fast tuning sweeps."""
    annotated_by_profile: dict[str, pd.DataFrame] = {}
    mean_severity_by_source: dict[str, dict[str, float]] = {}
    detector_labels_by_profile: dict[str, dict[str, int]] = {}

    for prof in ranking_profiles:
        ann = _compute_stage1_invocations(loaded_case, history_stats, prof)
        ann = ann.copy()
        ann["trace_id"] = ann["trace_id"].astype(str)
        annotated_by_profile[prof.name] = ann
        detector_labels_by_profile[prof.name] = {
            tid: int(lbl)
            for tid, lbl in ann[["trace_id", "trace_detector_label"]].itertuples(
                index=False, name=None
            )
        }
        if prof.name in evidence_sources:
            mean_severity_by_source[prof.name] = compute_trace_average_alpha(ann)

    for ev_source in evidence_sources:
        if ev_source not in mean_severity_by_source:
            ev_prof = get_profile(ev_source)
            ev_ann = _compute_stage1_invocations(loaded_case, history_stats, ev_prof)
            mean_severity_by_source[ev_source] = compute_trace_average_alpha(ev_ann)

    first_ann = next(iter(annotated_by_profile.values()))
    dataset_labels_by_trace = {
        tid: int(lbl)
        for tid, lbl in first_ann[["trace_id", "dataset_label"]].itertuples(index=False, name=None)
    }

    return PreparedSoftCareCase(
        summary=loaded_case.summary,
        annotated_by_profile=annotated_by_profile,
        mean_severity_by_source=mean_severity_by_source,
        dataset_labels_by_trace=dataset_labels_by_trace,
        detector_labels_by_profile=detector_labels_by_profile,
    )


@dataclass(frozen=True)
class SoftCareDetailedResult:
    """End-to-end Soft-CARE outputs plus intermediate graphs and node importance scores."""

    case_result: SoftCareCaseResult
    graphs: ServiceCallGraphs
    abnormal_node_scores: dict[str, float]
    normal_node_scores: dict[str, float]
    detector_labels_by_trace: dict[str, int]
    evidence_mean_severity_by_trace: dict[str, float]


def run_soft_care_detailed_from_prepared(
    prepared: PreparedSoftCareCase,
    ranking_profile: CareProfile,
    params: SoftCareParams,
    risk_factor: RiskFactor = "ochiai",
    trace_label_source: TraceLabelSource = "dataset_label",
    custom_trace_labels: dict[str, int] | None = None,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> SoftCareDetailedResult:
    """Run Stages 2-4 of Soft-CARE and return ranking plus graph/node details for export."""
    if params.severity_mode not in ("full_double_count", "severity_once"):
        raise ValueError(f"Unsupported severity_mode: {params.severity_mode}")

    annotated = prepared.annotated_by_profile[ranking_profile.name]
    if custom_trace_labels is not None:
        detector_labels_by_trace = dict(custom_trace_labels)
    elif trace_label_source == "dataset_label":
        detector_labels_by_trace = prepared.dataset_labels_by_trace
    elif trace_label_source == "detector":
        detector_labels_by_trace = prepared.detector_labels_by_profile[ranking_profile.name]
    else:
        raise ValueError(f"Unsupported trace_label_source: {trace_label_source}")

    if params.blend == 0.0:
        evidence_mean_severity: dict[str, float] = {}
    else:
        evidence_mean_severity = prepared.mean_severity_by_source[params.evidence_severity_source]

    abn_weights = compute_trace_soft_weights(
        detector_labels_by_trace, evidence_mean_severity, params
    )
    norm_weights = {tid: 1.0 - p_val for tid, p_val in abn_weights.items()}

    abn_keep_ids = {tid for tid, w in abn_weights.items() if w > 0.0}
    norm_keep_ids = {tid for tid, w in norm_weights.items() if w > 0.0}

    trace_id_series = annotated["trace_id"]
    abn_invocations = annotated.loc[trace_id_series.isin(abn_keep_ids)]
    norm_invocations = annotated.loc[trace_id_series.isin(norm_keep_ids)]

    graphs = build_soft_call_graphs(
        annotated_invocations=annotated,
        abnormal_weights_by_trace=abn_weights,
        normal_weights_by_trace=norm_weights,
        normal_edge_weight_mode=ranking_profile.normal_edge_weight_mode,
        severity_mode=params.severity_mode,
    )

    abn_comm = detect_communities_heuristic(
        graphs.abnormal_scg,
        weight_threshold=ranking_profile.community_weight_threshold,
        traversal=ranking_profile.community_heuristic_traversal,
        sort_order=ranking_profile.community_heuristic_sort,
    )
    norm_comm = detect_communities_heuristic(
        graphs.normal_scg,
        weight_threshold=ranking_profile.community_weight_threshold,
        traversal=ranking_profile.community_heuristic_traversal,
        sort_order=ranking_profile.community_heuristic_sort,
    )
    abn_rank = rank_nodes_with_communities(
        graphs.abnormal_scg,
        abn_comm,
        alpha=ranking_profile.pagerank_alpha,
        node_score_weight=ranking_profile.node_score_weight,
        community_score_weight=ranking_profile.community_score_weight,
    )
    norm_rank = rank_nodes_with_communities(
        graphs.normal_scg,
        norm_comm,
        alpha=ranking_profile.pagerank_alpha,
        node_score_weight=ranking_profile.node_score_weight,
        community_score_weight=ranking_profile.community_score_weight,
    )

    abn_prioritization = prioritize_soft_traces(
        abn_invocations,
        graphs.abnormal_scg,
        abn_rank.node_scores,
        abn_weights,
        severity_mode=params.severity_mode,
    )
    norm_prioritization = prioritize_soft_traces(
        norm_invocations,
        graphs.normal_scg,
        norm_rank.node_scores,
        norm_weights,
        severity_mode=params.severity_mode,
    )

    weighted_spec = compute_weighted_spectrum(
        abnormal_graph=graphs.abnormal_scg,
        normal_graph=graphs.normal_scg,
        abnormal_invocations=abn_invocations,
        normal_invocations=norm_invocations,
        abnormal_node_scores=abn_rank.node_scores,
        normal_node_scores=norm_rank.node_scores,
        abnormal_trace_scores=abn_prioritization.trace_scores,
        normal_trace_scores=norm_prioritization.trace_scores,
        non_coverage_mode=ranking_profile.spectrum_non_coverage_mode,
    )
    ranked_services = rank_weighted_spectrum(
        weighted_spec,
        risk_factor=risk_factor,
        tie_tolerance=tie_tolerance,
    )

    edge_stats = _summarize_edge_thresholds(
        graphs=graphs,
        weight_threshold=ranking_profile.community_weight_threshold,
        abn_comm_count=len(abn_comm.communities),
        norm_comm_count=len(norm_comm.communities),
    )

    case_result = SoftCareCaseResult(
        case_id=prepared.summary.case_id,
        ranked_services=ranked_services,
        weighted_spectrum=weighted_spec,
        abnormal_graph_empty=graphs.abnormal_scg.number_of_nodes() == 0,
        normal_graph_empty=graphs.normal_scg.number_of_nodes() == 0,
        trace_abnormal_weights=abn_weights,
        edge_threshold_stats=edge_stats,
    )
    return SoftCareDetailedResult(
        case_result=case_result,
        graphs=graphs,
        abnormal_node_scores=abn_rank.node_scores,
        normal_node_scores=norm_rank.node_scores,
        detector_labels_by_trace=detector_labels_by_trace,
        evidence_mean_severity_by_trace=prepared.mean_severity_by_source.get(
            params.evidence_severity_source, {}
        ),
    )


def run_soft_care_from_prepared(
    prepared: PreparedSoftCareCase,
    ranking_profile: CareProfile,
    params: SoftCareParams,
    risk_factor: RiskFactor = "ochiai",
    trace_label_source: TraceLabelSource = "dataset_label",
    custom_trace_labels: dict[str, int] | None = None,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> SoftCareCaseResult:
    """Run Stages 2-4 of Soft-CARE using precomputed Stage 1 annotations."""
    return run_soft_care_detailed_from_prepared(
        prepared=prepared,
        ranking_profile=ranking_profile,
        params=params,
        risk_factor=risk_factor,
        trace_label_source=trace_label_source,
        custom_trace_labels=custom_trace_labels,
        tie_tolerance=tie_tolerance,
    ).case_result


def run_soft_care_case(
    loaded_case: LoadedFaultCase,
    history_stats: dict[tuple[str, str], dict[str, EdgeMetricStats]],
    ranking_profile: CareProfile,
    params: SoftCareParams,
    risk_factor: RiskFactor = "ochiai",
    trace_label_source: TraceLabelSource = "dataset_label",
    custom_trace_labels: dict[str, int] | None = None,
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> SoftCareCaseResult:
    """Run Soft-CARE on one fault case while leaving the baseline CARE path untouched."""
    evidence_sources: tuple[SeveritySource, ...] = (
        () if params.blend == 0.0 else (params.evidence_severity_source,)
    )
    prepared = prepare_soft_care_case(
        loaded_case,
        history_stats,
        ranking_profiles=(ranking_profile,),
        evidence_sources=evidence_sources,
    )
    return run_soft_care_from_prepared(
        prepared=prepared,
        ranking_profile=ranking_profile,
        params=params,
        risk_factor=risk_factor,
        trace_label_source=trace_label_source,
        custom_trace_labels=custom_trace_labels,
        tie_tolerance=tie_tolerance,
    )
