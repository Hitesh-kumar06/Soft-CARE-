"""Inspect TraceRCA TrainTicket fault cases one by one and report peak process memory."""

from __future__ import annotations

import argparse
from pathlib import Path

import psutil

from care_rca.data_loader import (
    FAULT_CATEGORIES,
    discover_fault_cases,
    iter_fault_cases,
    load_fault_case,
)


def _get_peak_memory_mb() -> float:
    """Return Windows peak working set size in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _format_case_summary(
    case_id: str,
    category: str,
    trace_count: int,
    abnormal_trace_count: int,
    service_count: int,
    metrics: tuple[str, ...],
    true_root_causes: tuple[str, ...],
) -> str:
    """Format a compact single-line summary for one fault case."""
    metrics_text = ",".join(metrics)
    root_causes_text = ",".join(true_root_causes)
    return (
        f"[{category}] {case_id} | traces={trace_count} | "
        f"abnormal_traces={abnormal_trace_count} | services={service_count} | "
        f"metrics=({len(metrics)}: {metrics_text}) | root_cause={root_causes_text}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect extracted TraceRCA TrainTicket fault cases.")
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("data/raw/A"),
        help="Path to extracted A/ dataset folder.",
    )
    parser.add_argument(
        "--single-case",
        type=Path,
        default=None,
        help="Optional path to a single fault .pkl file to inspect.",
    )
    parser.add_argument(
        "--single-category",
        choices=FAULT_CATEGORIES,
        default="microservice",
        help="Category for --single-case root-cause parsing.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=FAULT_CATEGORIES,
        default=list(FAULT_CATEGORIES),
        help="Fault categories to scan when --single-case is not provided.",
    )
    args = parser.parse_args()

    if args.single_case is not None:
        loaded_case = load_fault_case(args.single_case, args.single_category)
        summary = loaded_case.summary
        print(
            _format_case_summary(
                summary.case_id,
                summary.category,
                summary.trace_count,
                summary.abnormal_trace_count,
                len(summary.services),
                summary.metrics,
                summary.true_root_causes,
            )
        )
        print(f"Peak process memory (peak_wset): {_get_peak_memory_mb():.2f} MB")
        return

    discovered_cases = discover_fault_cases(args.dataset_root, tuple(args.categories))
    total_cases = 0
    for loaded_case in iter_fault_cases(discovered_cases):
        summary = loaded_case.summary
        total_cases += 1
        print(
            _format_case_summary(
                summary.case_id,
                summary.category,
                summary.trace_count,
                summary.abnormal_trace_count,
                len(summary.services),
                summary.metrics,
                summary.true_root_causes,
            )
        )

    print(f"Total fault cases processed: {total_cases}")
    print(f"Peak process memory (peak_wset): {_get_peak_memory_mb():.2f} MB")


if __name__ == "__main__":
    main()
