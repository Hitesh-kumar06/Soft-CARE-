"""Streaming loader for the TraceRCA TrainTicket pickle dataset."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import pickle
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

KNOWN_METRIC_COLUMNS: tuple[str, ...] = (
    "latency",
    "http_status",
    "cpu_use",
    "mem_use_percent",
    "mem_use_amount",
    "file_write_rate",
    "file_read_rate",
    "net_send_rate",
    "net_receive_rate",
)

FAULT_CATEGORIES: tuple[str, ...] = (
    "microservice",
    "double_roots",
    "api",
    "container",
)


@dataclass(frozen=True)
class FaultCaseSummary:
    """Summary statistics for a single fault-injection window."""

    case_id: str
    category: str
    trace_count: int
    abnormal_trace_count: int
    services: tuple[str, ...]
    metrics: tuple[str, ...]
    true_root_causes: tuple[str, ...]


@dataclass(frozen=True)
class LoadedFaultCase:
    """Flattened invocation records and metadata for one fault case."""

    summary: FaultCaseSummary
    invocations: pd.DataFrame


def parse_root_causes(file_name: str, category: str) -> tuple[str, ...]:
    """Extract ground-truth root-cause service names from a dataset filename."""
    prefix = file_name.split("_", maxsplit=1)[0]
    raw_names = prefix.split("+")
    if category in ("microservice", "double_roots"):
        return tuple(f"ts-{service_name}-service" for service_name in raw_names)
    return tuple(raw_names)


def discover_fault_cases(
    dataset_root: Path,
    categories: tuple[str, ...] = FAULT_CATEGORIES,
) -> list[tuple[str, Path]]:
    """Return sorted (category, path) pairs without double-counting double-root files."""
    category_dirs: dict[str, Path] = {
        "microservice": dataset_root / "microservice" / "test",
        "double_roots": dataset_root / "microservice" / "double_roots",
        "api": dataset_root / "API" / "test",
        "container": dataset_root / "container" / "test",
    }

    discovered_cases: list[tuple[str, Path]] = []
    for category in categories:
        if category not in category_dirs:
            raise ValueError(f"Unsupported fault category: {category}")
        folder_path = category_dirs[category]
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Dataset category folder not found: {folder_path}")

        for case_path in sorted(folder_path.glob("*.pkl")):
            # Double-root files are duplicated inside microservice/test/; keep them under double_roots only.
            if category == "microservice" and "+" in case_path.stem:
                continue
            discovered_cases.append((category, case_path))

    return discovered_cases


def _detect_present_metrics(trace_records: list[dict[str, Any]]) -> tuple[str, ...]:
    """Identify which known profiling metrics exist in this fault case."""
    observed_keys: set[str] = set()
    for trace_record in trace_records:
        observed_keys.update(trace_record.keys())
    return tuple(metric for metric in KNOWN_METRIC_COLUMNS if metric in observed_keys)


def _extract_invocation_rows(
    trace_records: list[dict[str, Any]],
    metric_columns: tuple[str, ...],
) -> list[dict[str, Any]]:
    """Flatten trace-level dictionaries into one row per service-to-service invocation."""
    invocation_rows: list[dict[str, Any]] = []
    for trace_record in trace_records:
        trace_id = str(trace_record.get("trace_id", ""))
        # Keep dataset ground-truth label separate from CARE's future detector output.
        dataset_label = int(trace_record.get("label", 0))
        service_pairs = trace_record.get("s_t", [])
        timestamps = trace_record.get("timestamp", [])
        endtimes = trace_record.get("endtime", [])

        for span_index, (source_service, target_service) in enumerate(service_pairs):
            invocation_row: dict[str, Any] = {
                "trace_id": trace_id,
                "dataset_label": dataset_label,
                "source": str(source_service),
                "target": str(target_service),
                "timestamp": timestamps[span_index] if span_index < len(timestamps) else None,
                "endtime": endtimes[span_index] if span_index < len(endtimes) else None,
            }
            for metric_name in metric_columns:
                metric_values = trace_record.get(metric_name, [])
                invocation_row[metric_name] = (
                    metric_values[span_index] if span_index < len(metric_values) else None
                )
            invocation_rows.append(invocation_row)

    return invocation_rows


def _build_invocations_dataframe(
    invocation_rows: list[dict[str, Any]],
    metric_columns: tuple[str, ...],
) -> pd.DataFrame:
    """Create a typed DataFrame of invocations with normalized numeric metric columns."""
    base_columns = ["trace_id", "dataset_label", "source", "target", "timestamp", "endtime"]
    all_columns = base_columns + list(metric_columns)
    invocations_df = pd.DataFrame(invocation_rows, columns=all_columns)

    # API and container pickles store http_status as strings whereas microservice pickles store floats.
    for numeric_column in ("timestamp", "endtime", *metric_columns):
        if numeric_column in invocations_df.columns:
            invocations_df[numeric_column] = pd.to_numeric(
                invocations_df[numeric_column], errors="coerce"
            )
    invocations_df["dataset_label"] = invocations_df["dataset_label"].astype(int)
    return invocations_df


def load_fault_case(case_path: Path, category: str) -> LoadedFaultCase:
    """Load and flatten a single fault-case pickle file into memory."""
    with case_path.open("rb") as pickle_file:
        trace_records: list[dict[str, Any]] = pickle.load(pickle_file)

    metric_columns = _detect_present_metrics(trace_records)
    invocation_rows = _extract_invocation_rows(trace_records, metric_columns)
    invocations_df = _build_invocations_dataframe(invocation_rows, metric_columns)

    unique_trace_ids = {str(record.get("trace_id", "")) for record in trace_records}
    abnormal_trace_ids = {
        str(record.get("trace_id", ""))
        for record in trace_records
        if int(record.get("label", 0)) == 1
    }

    observed_services: set[str] = set()
    if not invocations_df.empty:
        observed_services.update(invocations_df["source"].unique())
        observed_services.update(invocations_df["target"].unique())

    summary = FaultCaseSummary(
        case_id=case_path.stem,
        category=category,
        trace_count=len(unique_trace_ids),
        abnormal_trace_count=len(abnormal_trace_ids),
        services=tuple(sorted(observed_services)),
        metrics=metric_columns,
        true_root_causes=parse_root_causes(case_path.name, category),
    )
    return LoadedFaultCase(summary=summary, invocations=invocations_df)


def iter_fault_cases(
    fault_cases: list[tuple[str, Path]],
) -> Iterator[LoadedFaultCase]:
    """Yield one fault case at a time and release references between cases."""
    for category, case_path in fault_cases:
        loaded_case = load_fault_case(case_path, category)
        yield loaded_case
        del loaded_case
        # Reclaim intermediate DataFrame buffers promptly to stay comfortably inside 8 GB RAM.
        gc.collect()
