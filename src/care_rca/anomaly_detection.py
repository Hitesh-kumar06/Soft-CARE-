"""CARE Stage 1 anomaly detection and anomaly severity computation (Algorithm 1)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from care_rca.history_cache import EdgeMetricStats, compute_std_floor

BaselineMode = Literal["historical", "empirical"]
StdFloorMode = Literal["project_unified", "authors_code"]
DEFAULT_DETECTION_THRESHOLD = 1.0
AUTHORS_DETECTION_STD_FLOOR = 0.1
AUTHORS_SEVERITY_STD_FLOOR = 1e-10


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


def _apply_std_floors(
    mean_value: float,
    raw_std: float,
    std_floor_mode: StdFloorMode,
) -> tuple[float, float]:
    """Return (detection_std, severity_std) under the chosen std-floor policy."""
    if std_floor_mode == "project_unified":
        unified_std = compute_std_floor(mean_value, raw_std)
        return unified_std, unified_std
    if std_floor_mode == "authors_code":
        return max(raw_std, AUTHORS_DETECTION_STD_FLOOR), max(raw_std, AUTHORS_SEVERITY_STD_FLOOR)
    raise ValueError(f"Unsupported std_floor_mode: {std_floor_mode}")


def _resolve_metric_baseline(
    values: np.ndarray,
    edge_history: dict[str, EdgeMetricStats] | None,
    metric_name: str,
    baseline_mode: BaselineMode,
    std_floor_mode: StdFloorMode,
) -> tuple[float, float, float, bool]:
    """Return (mean, detection_std, severity_std, used_fallback) for one edge and metric."""
    if baseline_mode == "historical" and edge_history is not None and metric_name in edge_history:
        stats = edge_history[metric_name]
        det_std, sev_std = _apply_std_floors(stats.mean, stats.std, std_floor_mode)
        return stats.mean, det_std, sev_std, False

    finite_values = values[np.isfinite(values)]
    if finite_values.size == 0:
        det_std, sev_std = _apply_std_floors(0.0, 0.0, std_floor_mode)
        return 0.0, det_std, sev_std, baseline_mode == "historical"

    empirical_mean = float(np.mean(finite_values))
    empirical_std = float(np.std(finite_values))
    det_std, sev_std = _apply_std_floors(empirical_mean, empirical_std, std_floor_mode)
    return empirical_mean, det_std, sev_std, baseline_mode == "historical"


def detect_and_score_invocations(
    invocations: pd.DataFrame,
    affected_metrics_by_edge: dict[tuple[str, str], tuple[str, ...]],
    history_stats: dict[tuple[str, str], dict[str, EdgeMetricStats]] | None = None,
    baseline_mode: BaselineMode = "historical",
    th2: float = DEFAULT_DETECTION_THRESHOLD,
    std_floor_mode: StdFloorMode = "project_unified",
) -> DetectionAndSeverityResult:
    """Flag abnormal invocations/traces and compute Algorithm 1 severity alpha_I.

    Never reads dataset_label. A trace receives trace_detector_label=1 if any
    of its invocations exceeds th2 on at least one affected metric.
    """
    if baseline_mode not in ("historical", "empirical"):
        raise ValueError(f"Unsupported baseline_mode: {baseline_mode}")
    if std_floor_mode not in ("project_unified", "authors_code"):
        raise ValueError(f"Unsupported std_floor_mode: {std_floor_mode}")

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
            mean_val, detection_std, severity_std, used_fallback = _resolve_metric_baseline(
                values, edge_history, metric_name, baseline_mode, std_floor_mode
            )
            if used_fallback:
                edge_used_fallback = True

            # Treat missing metric entries as normal (alpha_m=1.0) rather than propagating NaN.
            safe_values = np.where(np.isfinite(values), values, mean_val)
            abs_diff = np.abs(safe_values - mean_val)
            edge_is_abnormal |= (abs_diff / detection_std) > th2
            edge_alpha_product *= np.maximum(1.0, abs_diff / severity_std)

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
