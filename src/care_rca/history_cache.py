"""Streaming historical statistics builder and JSON cache per dataset layout."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import gc
import json
import math
from pathlib import Path
import pickle
from typing import Any

from care_rca.data_loader import KNOWN_METRIC_COLUMNS

TWO_METRIC_LAYOUT = "2metric"
NINE_METRIC_LAYOUT = "9metric"
EDGE_KEY_SEPARATOR = "||"


@dataclass(frozen=True)
class EdgeMetricStats:
    """Historical baseline statistics for one (source, target, metric)."""

    count: int
    mean: float
    std: float
    floored_std: float
    alpha_reference: float


def compute_std_floor(mean: float, std: float) -> float:
    """Apply scale-aware minimum std floor to handle zero-variance metrics."""
    # Matches run_selecting_features.py line 48 (abs protects negative metrics) and prevents 1e-10 explosions.
    return max(std, abs(mean) * 0.01 + 0.01)


def infer_layout_for_metrics(metrics: tuple[str, ...]) -> str:
    """Map a fault case's metric tuple to its matching history layout name."""
    if len(metrics) == 2 and set(metrics) == {"latency", "http_status"}:
        return TWO_METRIC_LAYOUT
    if len(metrics) == len(KNOWN_METRIC_COLUMNS):
        return NINE_METRIC_LAYOUT
    raise ValueError(f"Unsupported metric layout for history matching: {metrics}")


def _to_finite_float(raw_value: Any) -> float | None:
    """Convert raw pickle metric value to finite float, returning None if invalid."""
    if raw_value is None:
        return None
    try:
        numeric_value = float(raw_value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric_value):
        return None
    return numeric_value


def _discover_history_files_by_layout(uninjection_dir: Path) -> dict[str, list[Path]]:
    """Classify uninjection pickle files into 2-metric and 9-metric layouts."""
    layout_files: dict[str, list[Path]] = {
        TWO_METRIC_LAYOUT: [],
        NINE_METRIC_LAYOUT: [],
    }
    for history_path in sorted(uninjection_dir.glob("*.pkl")):
        with history_path.open("rb") as pickle_file:
            trace_records: list[dict[str, Any]] = pickle.load(pickle_file)
        if not trace_records:
            del trace_records
            gc.collect()
            continue

        sample_keys = set(trace_records[0].keys())
        has_all_nine = all(metric in sample_keys for metric in KNOWN_METRIC_COLUMNS)
        layout_name = NINE_METRIC_LAYOUT if has_all_nine else TWO_METRIC_LAYOUT
        layout_files[layout_name].append(history_path)

        del trace_records
        gc.collect()

    return layout_files


def _accumulate_mean_and_m2(
    history_files: list[Path],
    metric_columns: tuple[str, ...],
) -> dict[tuple[str, str], dict[str, list[float]]]:
    """Pass 1: compute online count, mean, and M2 per (edge, metric) one file at a time."""
    # Store [count, mean, m2] lists to avoid per-span object allocation overhead.
    welford_state: dict[tuple[str, str], dict[str, list[float]]] = {}

    for history_path in history_files:
        with history_path.open("rb") as pickle_file:
            trace_records: list[dict[str, Any]] = pickle.load(pickle_file)

        for trace_record in trace_records:
            service_pairs = trace_record.get("s_t", [])
            metric_lists = {
                metric_name: trace_record.get(metric_name, []) for metric_name in metric_columns
            }

            for span_index, (source_service, target_service) in enumerate(service_pairs):
                edge_key = (str(source_service), str(target_service))
                edge_metrics = welford_state.setdefault(edge_key, {})
                for metric_name in metric_columns:
                    values = metric_lists[metric_name]
                    if span_index >= len(values):
                        continue
                    numeric_value = _to_finite_float(values[span_index])
                    if numeric_value is None:
                        continue

                    accumulator = edge_metrics.get(metric_name)
                    if accumulator is None:
                        edge_metrics[metric_name] = [1.0, numeric_value, 0.0]
                    else:
                        count = accumulator[0] + 1.0
                        delta = numeric_value - accumulator[1]
                        mean = accumulator[1] + delta / count
                        delta2 = numeric_value - mean
                        accumulator[0] = count
                        accumulator[1] = mean
                        accumulator[2] += delta * delta2

        del trace_records
        gc.collect()

    return welford_state


def _accumulate_abs_deviation(
    history_files: list[Path],
    metric_columns: tuple[str, ...],
    mean_lookup: dict[tuple[str, str], dict[str, float]],
) -> dict[tuple[str, str], dict[str, float]]:
    """Pass 2: compute sum(|value - historical_mean|) per (edge, metric) one file at a time."""
    abs_dev_sums: dict[tuple[str, str], dict[str, float]] = {}

    for history_path in history_files:
        with history_path.open("rb") as pickle_file:
            trace_records: list[dict[str, Any]] = pickle.load(pickle_file)

        for trace_record in trace_records:
            service_pairs = trace_record.get("s_t", [])
            metric_lists = {
                metric_name: trace_record.get(metric_name, []) for metric_name in metric_columns
            }

            for span_index, (source_service, target_service) in enumerate(service_pairs):
                edge_key = (str(source_service), str(target_service))
                edge_means = mean_lookup.get(edge_key)
                if edge_means is None:
                    continue
                edge_sums = abs_dev_sums.setdefault(edge_key, {})
                for metric_name in metric_columns:
                    values = metric_lists[metric_name]
                    if span_index >= len(values) or metric_name not in edge_means:
                        continue
                    numeric_value = _to_finite_float(values[span_index])
                    if numeric_value is None:
                        continue
                    edge_sums[metric_name] = edge_sums.get(metric_name, 0.0) + abs(
                        numeric_value - edge_means[metric_name]
                    )

        del trace_records
        gc.collect()

    return abs_dev_sums


def build_history_stats(
    history_files: list[Path],
    metric_columns: tuple[str, ...],
) -> dict[tuple[str, str], dict[str, EdgeMetricStats]]:
    """Build exact historical mean, std, floored_std, and alpha_reference in streaming fashion."""
    welford_state = _accumulate_mean_and_m2(history_files, metric_columns)
    mean_lookup = {
        edge_key: {metric: acc[1] for metric, acc in edge_metrics.items()}
        for edge_key, edge_metrics in welford_state.items()
    }
    abs_dev_sums = _accumulate_abs_deviation(history_files, metric_columns, mean_lookup)

    stats_by_edge: dict[tuple[str, str], dict[str, EdgeMetricStats]] = {}
    for edge_key, edge_metrics in welford_state.items():
        edge_stats: dict[str, EdgeMetricStats] = {}
        for metric_name, acc in edge_metrics.items():
            count = int(acc[0])
            mean = acc[1]
            # Match numpy's population std (ddof=0) used in reference_care/CARE/run_selecting_features.py.
            std = math.sqrt(max(acc[2] / count, 0.0))
            floored_std = compute_std_floor(mean, std)
            mad = abs_dev_sums.get(edge_key, {}).get(metric_name, 0.0) / count
            alpha_reference = mad / floored_std
            edge_stats[metric_name] = EdgeMetricStats(
                count=count,
                mean=mean,
                std=std,
                floored_std=floored_std,
                alpha_reference=alpha_reference,
            )
        stats_by_edge[edge_key] = edge_stats

    return stats_by_edge


def _save_cache(
    cache_path: Path,
    stats_by_edge: dict[tuple[str, str], dict[str, EdgeMetricStats]],
) -> None:
    """Serialize edge metric statistics to JSON."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {
        f"{source}{EDGE_KEY_SEPARATOR}{target}": {
            metric_name: asdict(stats) for metric_name, stats in edge_stats.items()
        }
        for (source, target), edge_stats in sorted(stats_by_edge.items())
    }
    with cache_path.open("w", encoding="utf-8") as handle:
        json.dump(serializable, handle, indent=2)


def _load_cache(cache_path: Path) -> dict[tuple[str, str], dict[str, EdgeMetricStats]]:
    """Deserialize edge metric statistics from JSON."""
    with cache_path.open("r", encoding="utf-8") as handle:
        raw_payload: dict[str, dict[str, dict[str, Any]]] = json.load(handle)

    stats_by_edge: dict[tuple[str, str], dict[str, EdgeMetricStats]] = {}
    for encoded_edge, metrics_map in raw_payload.items():
        source, target = encoded_edge.split(EDGE_KEY_SEPARATOR, maxsplit=1)
        stats_by_edge[(source, target)] = {
            metric_name: EdgeMetricStats(
                count=int(entry["count"]),
                mean=float(entry["mean"]),
                std=float(entry["std"]),
                floored_std=float(entry["floored_std"]),
                alpha_reference=float(entry["alpha_reference"]),
            )
            for metric_name, entry in metrics_map.items()
        }
    return stats_by_edge


def load_or_build_all_history_caches(
    uninjection_dir: Path,
    cache_dir: Path,
) -> dict[str, dict[tuple[str, str], dict[str, EdgeMetricStats]]]:
    """Load cached historical statistics per layout or build them from uninjection files."""
    cache_paths = {
        TWO_METRIC_LAYOUT: cache_dir / "history_stats_2metric.json",
        NINE_METRIC_LAYOUT: cache_dir / "history_stats_9metric.json",
    }
    metrics_by_layout = {
        TWO_METRIC_LAYOUT: ("latency", "http_status"),
        NINE_METRIC_LAYOUT: KNOWN_METRIC_COLUMNS,
    }

    if all(path.is_file() for path in cache_paths.values()):
        return {layout: _load_cache(path) for layout, path in cache_paths.items()}

    files_by_layout = _discover_history_files_by_layout(uninjection_dir)
    caches: dict[str, dict[tuple[str, str], dict[str, EdgeMetricStats]]] = {}
    for layout_name, cache_path in cache_paths.items():
        if cache_path.is_file():
            caches[layout_name] = _load_cache(cache_path)
        else:
            stats = build_history_stats(
                files_by_layout[layout_name],
                metrics_by_layout[layout_name],
            )
            _save_cache(cache_path, stats)
            caches[layout_name] = stats

    return caches
