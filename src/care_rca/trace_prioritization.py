"""Trace prioritization via Eq. (9), Jaccard diversity, and trace anomaly severity."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import networkx as nx
import pandas as pd


@dataclass(frozen=True)
class TraceCluster:
    """One unique request-type sequence cluster and its member trace IDs."""

    cluster_id: int
    sequence: tuple[tuple[str, str], ...]
    unique_services: frozenset[str]
    trace_ids: tuple[str, ...]


@dataclass(frozen=True)
class TracePrioritizationResult:
    """Per-trace prioritization scores and intermediate term diagnostics."""

    trace_scores: dict[str, float]
    order_values: dict[str, float]
    average_alphas: dict[str, float]
    cluster_count: int
    is_empty: bool
    empty_reason: str | None


def cluster_traces_by_sequence(invocations: pd.DataFrame) -> list[TraceCluster]:
    """Group traces by their ordered (source, target) invocation sequence."""
    if invocations.empty:
        return []

    trace_sequences: dict[str, list[tuple[str, str]]] = defaultdict(list)
    # Preserve original DataFrame row order when building sequences, matching reference_care.
    for trace_id_raw, source_raw, target_raw in invocations[
        ["trace_id", "source", "target"]
    ].itertuples(index=False, name=None):
        trace_sequences[str(trace_id_raw)].append((str(source_raw), str(target_raw)))

    sequence_to_cluster_idx: dict[tuple[tuple[str, str], ...], int] = {}
    cluster_trace_ids: list[list[str]] = []
    cluster_sequences: list[tuple[tuple[str, str], ...]] = []

    for trace_id, sequence_list in trace_sequences.items():
        sequence_tuple = tuple(sequence_list)
        cluster_idx = sequence_to_cluster_idx.get(sequence_tuple)
        if cluster_idx is None:
            cluster_idx = len(cluster_sequences)
            sequence_to_cluster_idx[sequence_tuple] = cluster_idx
            cluster_sequences.append(sequence_tuple)
            cluster_trace_ids.append([])
        cluster_trace_ids[cluster_idx].append(trace_id)

    clusters: list[TraceCluster] = []
    for cluster_idx, sequence_tuple in enumerate(cluster_sequences):
        unique_services = frozenset(
            service for pair in sequence_tuple for service in pair
        )
        clusters.append(
            TraceCluster(
                cluster_id=cluster_idx,
                sequence=sequence_tuple,
                unique_services=unique_services,
                trace_ids=tuple(cluster_trace_ids[cluster_idx]),
            )
        )
    return clusters


def compute_cluster_rank_scores(
    clusters: list[TraceCluster],
    graph: nx.DiGraph,
    node_scores: dict[str, float],
) -> dict[int, float]:
    """Compute Eq. (9) rank score for each request-type cluster."""
    num_graph_nodes = graph.number_of_nodes()
    if num_graph_nodes == 0 or not clusters:
        return {}

    # Preserve graph.nodes() stable tie order for 1-based positions, matching traces_score_based_node.
    sorted_nodes = sorted(graph.nodes(), key=lambda node: node_scores.get(str(node), 0.0))
    node_positions = {str(node): pos for pos, node in enumerate(sorted_nodes, start=1)}
    total_score_sum = sum(node_scores.values())

    cluster_scores: dict[int, float] = {}
    for cluster in clusters:
        highest_position = -1
        score_sum = 0.0
        scored_node_count = 0

        for service in cluster.unique_services:
            if service in node_scores:
                highest_position = max(highest_position, node_positions[service])
                score_sum += node_scores[service]
                scored_node_count += 1

        mean_score = score_sum / scored_node_count if scored_node_count > 0 else 0.0
        position_term = (highest_position - 1) / num_graph_nodes
        mean_term = (
            mean_score / (num_graph_nodes * total_score_sum)
            if total_score_sum != 0.0
            else 0.0
        )
        cluster_scores[cluster.cluster_id] = position_term + mean_term

    return cluster_scores


def normalize_cluster_scores(cluster_scores: dict[int, float]) -> dict[int, float]:
    """Min-max normalize cluster rank scores to [0, 1], returning 1.0 when uniform."""
    if not cluster_scores:
        return {}
    min_score = min(cluster_scores.values())
    max_score = max(cluster_scores.values())
    if min_score == max_score:
        return {cluster_id: 1.0 for cluster_id in cluster_scores}
    score_span = max_score - min_score
    return {
        cluster_id: (score - min_score) / score_span
        for cluster_id, score in cluster_scores.items()
    }


def compute_jaccard_distance(set_a: frozenset[str], set_b: frozenset[str]) -> float:
    """Return Jaccard distance 1 - |A ∩ B| / |A ∪ B| between two service sets."""
    union_size = len(set_a | set_b)
    if union_size == 0:
        return 0.0
    return 1.0 - (len(set_a & set_b) / union_size)


def order_clusters_by_diversity(
    clusters: list[TraceCluster],
    normalized_scores: dict[int, float],
) -> dict[int, float]:
    """Greedily order clusters by normalized rank minus Jaccard distance to previous cluster."""
    if not clusters:
        return {}

    cluster_sets = {cluster.cluster_id: cluster.unique_services for cluster in clusters}
    remaining_ids = [cluster.cluster_id for cluster in clusters]
    ordered_scores: dict[int, float] = {}
    previous_cluster_id: int | None = None

    while remaining_ids:
        best_cluster_id = remaining_ids[0]
        best_score = float("-inf")

        for cluster_id in remaining_ids:
            candidate_score = normalized_scores[cluster_id]
            if previous_cluster_id is not None:
                candidate_score -= compute_jaccard_distance(
                    cluster_sets[cluster_id],
                    cluster_sets[previous_cluster_id],
                )
            if candidate_score > best_score:
                best_score = candidate_score
                best_cluster_id = cluster_id

        ordered_scores[best_cluster_id] = best_score
        previous_cluster_id = best_cluster_id
        remaining_ids.remove(best_cluster_id)

    return ordered_scores


def compute_trace_average_alpha(invocations: pd.DataFrame) -> dict[str, float]:
    """Compute mean anomaly_severity per trace_id."""
    if invocations.empty:
        return {}

    alpha_sums: dict[str, float] = defaultdict(float)
    alpha_counts: dict[str, int] = defaultdict(int)
    for trace_id_raw, severity_raw in invocations[
        ["trace_id", "anomaly_severity"]
    ].itertuples(index=False, name=None):
        trace_id = str(trace_id_raw)
        alpha_sums[trace_id] += float(severity_raw)
        alpha_counts[trace_id] += 1

    return {
        trace_id: alpha_sums[trace_id] / alpha_counts[trace_id]
        for trace_id in alpha_sums
    }


def prioritize_traces(
    invocations: pd.DataFrame,
    graph: nx.DiGraph,
    node_scores: dict[str, float],
) -> TracePrioritizationResult:
    """Compute Stage 3 trace scores = cluster diversity order score + trace average alpha."""
    if invocations.empty:
        return TracePrioritizationResult(
            trace_scores={},
            order_values={},
            average_alphas={},
            cluster_count=0,
            is_empty=True,
            empty_reason="empty_traces",
        )
    if graph.number_of_nodes() == 0 or not node_scores:
        return TracePrioritizationResult(
            trace_scores={},
            order_values={},
            average_alphas={},
            cluster_count=0,
            is_empty=True,
            empty_reason="empty_graph",
        )

    clusters = cluster_traces_by_sequence(invocations)
    cluster_rank_scores = compute_cluster_rank_scores(clusters, graph, node_scores)
    normalized_scores = normalize_cluster_scores(cluster_rank_scores)
    ordered_cluster_scores = order_clusters_by_diversity(clusters, normalized_scores)
    average_alphas = compute_trace_average_alpha(invocations)

    trace_to_order_value: dict[str, float] = {}
    for cluster in clusters:
        cluster_order_score = ordered_cluster_scores[cluster.cluster_id]
        for trace_id in cluster.trace_ids:
            trace_to_order_value[trace_id] = cluster_order_score

    trace_scores: dict[str, float] = {}
    order_values: dict[str, float] = {}
    for trace_id, avg_alpha in average_alphas.items():
        order_val = trace_to_order_value.get(trace_id, 0.0)
        order_values[trace_id] = order_val
        trace_scores[trace_id] = order_val + avg_alpha

    return TracePrioritizationResult(
        trace_scores=trace_scores,
        order_values=order_values,
        average_alphas=average_alphas,
        cluster_count=len(clusters),
        is_empty=False,
        empty_reason=None,
    )
