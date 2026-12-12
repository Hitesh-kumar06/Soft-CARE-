"""Weighted Service Call Graph construction (CARE Paper Section III-B3, Eq. 3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import networkx as nx
import pandas as pd

NormalEdgeWeightMode = Literal["frequency", "sum_alpha"]


@dataclass(frozen=True)
class ServiceCallGraphs:
    """Directed normal and abnormal weighted Service Call Graphs for one window."""

    abnormal_scg: nx.DiGraph
    normal_scg: nx.DiGraph


def _build_directed_graph(
    invocations: pd.DataFrame,
    use_alpha_weights: bool,
) -> nx.DiGraph:
    """Build a directed graph summing either anomaly_severity or 1.0 per edge."""
    graph = nx.DiGraph()
    if invocations.empty:
        return graph

    for source_raw, target_raw, severity_raw in invocations[
        ["source", "target", "anomaly_severity"]
    ].itertuples(index=False, name=None):
        source_service = str(source_raw)
        target_service = str(target_raw)
        edge_increment = float(severity_raw) if use_alpha_weights else 1.0

        if graph.has_edge(source_service, target_service):
            graph[source_service][target_service]["weight"] += edge_increment
        else:
            graph.add_edge(source_service, target_service, weight=edge_increment)

    return graph


def build_service_call_graphs(
    annotated_invocations: pd.DataFrame,
    normal_edge_weight_mode: NormalEdgeWeightMode = "frequency",
    label_column: str = "trace_detector_label",
) -> ServiceCallGraphs:
    """Construct abnormal and normal weighted SCGs partitioned by label_column."""
    if normal_edge_weight_mode not in ("frequency", "sum_alpha"):
        raise ValueError(f"Unsupported normal_edge_weight_mode: {normal_edge_weight_mode}")

    if annotated_invocations.empty:
        return ServiceCallGraphs(abnormal_scg=nx.DiGraph(), normal_scg=nx.DiGraph())

    abnormal_mask = annotated_invocations[label_column] == 1
    abnormal_invocations = annotated_invocations.loc[abnormal_mask]
    normal_invocations = annotated_invocations.loc[~abnormal_mask]

    abnormal_scg = _build_directed_graph(abnormal_invocations, use_alpha_weights=True)
    # Paper pp. 5-6 states normal edge weights equal invocation frequency (alpha_I = 1).
    normal_scg = _build_directed_graph(
        normal_invocations,
        use_alpha_weights=(normal_edge_weight_mode == "sum_alpha"),
    )
    return ServiceCallGraphs(abnormal_scg=abnormal_scg, normal_scg=normal_scg)
