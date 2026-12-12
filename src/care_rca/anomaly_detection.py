"""CARE Stage 1 anomaly detection and anomaly severity computation (Algorithm 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from care_rca.history_cache import EdgeMetricStats, compute_std_floor

BaselineMode = Literal["historical", "empirical"]
DEFAULT_DETECTION_THRESHOLD = 1.0


@dataclass(frozen=True)
class DetectionAndSeverityResult:
    """Annotated invocation DataFrame and trace-level detector outputs."""

    annotated_invocations: pd.DataFrame
    abnormal_trace_ids: frozenset[str]
    fallback_invocation_count: int
    total_invocation_count: int
    missing_history_edges: tuple[tuple[str, str], ...]
    max_alpha: float
    median_alpha: float


def _resolve_metric_baseline(
    values: np.ndarray,
    edge_history: dict[str, EdgeMetricStats] | None,
    metric_name: str,
    baseline_mode: BaselineMode,
) -> tuple[float, float, bool]:
    """Return (mean, floored_std, used_fallback) for one edge and metric."""
    if baseline_mode == "historical" and edge_history is not None and metric_name in edge_history:
        stats = edge_history[metric_name]
        return stats.mean, stats.floored_std, False

    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        return 0.0, compute_std_floor(0.0, 0.0), baseline_mode == "historical"

    empirical_mean = float(np.mean(finite_values))
    empirical_std = float(np.std(finite_values))
    floored_std = compute_std_floor(empirical_mean, empirical_std)
    return empirical_mean, floored_std, baseline_mode == "historical"


def detect_and_score_invocations(
    invocations: pd.DataFrame,
    affected_metrics_by_edge: dict[tuple[str, str], tuple[str, ...]],
    history_stats: dict[tuple[str, str], dict[str, EdgeMetricStats]] | None = None,
    baseline_mode: BaselineMode = "historical",
    th2: float = DEFAULT_DETECTION_THRESHOLD,
) -> DetectionAndSeverityResult:
    """Flag abnormal invocations/traces and compute Algorithm 1 severity alpha_I.

    Never reads dataset_label. A trace receives trace_detector_label=1 if any
    of its invocations exceeds th2 on at least one affected metric.
    """
    if baseline_mode not in ("historical", "empirical"):
        raise ValueError(f"Unsupported baseline_mode: {baseline_mode}")

    if invocations.empty:
        annotated = invocations.copy()
        annotated["invocation_detector_label"] = pd.Series(dtype=int)
        annotated["trace_detector_label"] = pd.Series(dtype=int)
        annotated["anomaly_severity"] = pd.Series(dtype=float)
        annotated["used_history_fallback"] = pd.Series(dtype=bool)
        return DetectionAndSeverityResult(
            annotated_invocations=annotated,
            abnormal_trace_ids=frozenset(),
            fallback_invocation_count=0,
            total_invocation_count=0,
            missing_history_edges=(),
            max_alpha=1.0,
            median_alpha=1.0,
        )

    annotated = invocations.copy()
    row_count = len(annotated)
    invocation_flags = np.zeros(row_count, dtype=int)
    severity_scores = np.ones(row_count, dtype=float)
    fallback_flags = np.zeros(row_count, dtype=bool)
    missing_edges: set[tuple[str, str]] = set()
    history_lookup = history_stats or {}

    for (source_raw, target_raw), row_positions in annotated.groupby(
        ["source", "target"], sort=False
    ).indices.items():
        edge_key = (str(source_raw), str(target_raw))
        affected_metrics = affected_metrics_by_edge.get(edge_key, ())
        edge_history = history_lookup.get(edge_key)

        if baseline_mode == "historical" and edge_history is None:
            missing_edges.add(edge_key)

        if not affected_metrics:
            if baseline_mode == "historical" and edge_history is None:
                fallback_flags[row_positions] = True
            continue

        edge_is_abnormal = np.zeros(len(row_positions), dtype=bool)
        edge_alpha_product = np.ones(len(row_positions), dtype=float)
        edge_used_fallback = False

        for metric_name in affected_metrics:
            values = annotated[metric_name].to_numpy(dtype=float)[row_positions]
            mean_val, floored_std, used_fallback = _resolve_metric_baseline(
                values, edge_history, metric_name, baseline_mode
            )
            if used_fallback:
                edge_used_fallback = True

            # Treat missing metric entries as normal (alpha_m=1.0) rather than propagating NaN.
            safe_values = np.where(np.isfinite(values), values, mean_val)
            deviation = np.abs(safe_values - mean_val) / floored_std
            edge_is_abnormal |= deviation > th2
            edge_alpha_product *= np.maximum(1.0, deviation)

        invocation_flags[row_positions] = edge_is_abnormal.astype(int)
        severity_scores[row_positions] = edge_alpha_product
        if edge_used_fallback:
            fallback_flags[row_positions] = True

    if not np.isfinite(severity_scores).all():
        raise ValueError("Non-finite anomaly severity detected (NaN or inf).")

    annotated["invocation_detector_label"] = invocation_flags
    annotated["anomaly_severity"] = severity_scores
    annotated["used_history_fallback"] = fallback_flags

    abnormal_trace_ids = frozenset(
        annotated.loc[annotated["invocation_detector_label"] == 1, "trace_id"].astype(str).unique()
    )
    # Any abnormal invocation marks the entire trace abnormal, matching weightedSpectrumAnalysis.py line 45.
    annotated["trace_detector_label"] = (
        annotated["trace_id"].astype(str).isin(abnormal_trace_ids).astype(int)
    )

    return DetectionAndSeverityResult(
        annotated_invocations=annotated,
        abnormal_trace_ids=abnormal_trace_ids,
        fallback_invocation_count=int(fallback_flags.sum()),
        total_invocation_count=row_count,
        missing_history_edges=tuple(sorted(missing_edges)),
        max_alpha=float(np.max(severity_scores)),
        median_alpha=float(np.median(severity_scores)),
    )
