"""Affected profiling metric selection (CARE Paper Section II, Eq. 2)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from care_rca.history_cache import EdgeMetricStats

DEFAULT_FEATURE_THRESHOLD = 0.1


@dataclass(frozen=True)
class FeatureSelectionResult:
    """Selected affected metrics per edge and edges absent from historical data."""

    affected_metrics_by_edge: dict[tuple[str, str], tuple[str, ...]]
    missing_history_edges: tuple[tuple[str, str], ...]


def select_affected_metrics(
    invocations: pd.DataFrame,
    metric_columns: tuple[str, ...],
    history_stats: dict[tuple[str, str], dict[str, EdgeMetricStats]],
    th1: float = DEFAULT_FEATURE_THRESHOLD,
    threshold_offset: float = 0.0,
) -> FeatureSelectionResult:
    """Identify metrics whose empirical anomaly severity exceeds historical alpha_reference."""
    if invocations.empty:
        return FeatureSelectionResult(affected_metrics_by_edge={}, missing_history_edges=())

    affected_metrics_by_edge: dict[tuple[str, str], tuple[str, ...]] = {}
    missing_history_edges: list[tuple[str, str]] = []

    for (source_raw, target_raw), edge_df in invocations.groupby(
        ["source", "target"], sort=True
    ):
        edge_key = (str(source_raw), str(target_raw))
        edge_history = history_stats.get(edge_key)
        if edge_history is None:
            missing_history_edges.append(edge_key)
            # Without historical baseline, keep all case metrics so empirical fallback can evaluate them.
            affected_metrics_by_edge[edge_key] = metric_columns
            continue

        selected_metrics: list[str] = []
        for metric_name in metric_columns:
            metric_stats = edge_history.get(metric_name)
            if metric_stats is None:
                continue
            observed_values = edge_df[metric_name].dropna().to_numpy(dtype=float)
            if observed_values.size == 0:
                continue

            alpha_empirical = float(
                np.mean(np.abs(observed_values - metric_stats.mean)) / metric_stats.floored_std
            )
            alpha_reference = metric_stats.alpha_reference
            if (alpha_empirical - alpha_reference) > (th1 * alpha_reference + threshold_offset):
                selected_metrics.append(metric_name)

        affected_metrics_by_edge[edge_key] = tuple(selected_metrics)

    return FeatureSelectionResult(
        affected_metrics_by_edge=affected_metrics_by_edge,
        missing_history_edges=tuple(missing_history_edges),
    )
