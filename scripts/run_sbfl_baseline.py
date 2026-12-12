"""Run the plain SBFL (Ochiai) baseline across all TrainTicket fault cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import psutil

from care_rca.data_loader import discover_fault_cases, iter_fault_cases
from care_rca.evaluation import CaseEvaluation, evaluate_case, summarize_evaluations
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE, compute_trace_spectrum, rank_services


def _get_peak_memory_mb() -> float:
    """Return Windows peak working set size in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _serialize_case(case_eval: CaseEvaluation) -> dict[str, Any]:
    """Convert a CaseEvaluation into a JSON-serializable dictionary."""
    return {
        "case_id": case_eval.case_id,
        "category": case_eval.category,
        "is_double_root": case_eval.is_double_root,
        "trace_count": case_eval.trace_count,
        "abnormal_trace_count": case_eval.abnormal_trace_count,
        "service_count": case_eval.service_count,
        "true_root_causes": list(case_eval.true_root_causes),
        "missing_root_causes": list(case_eval.missing_root_causes),
        "root_cause_results": [
            {
                "service": match.service,
                "present_in_services": match.present_in_services,
                "score": match.suspiciousness_score,
                "worst_case_rank": match.worst_case_rank,
                "dense_rank": match.dense_rank,
                "tied_service_count": match.tied_service_count,
            }
            for match in case_eval.root_cause_matches
        ],
        "ranked_services": [
            {
                "service": entry.service,
                "score": entry.suspiciousness_score,
                "worst_case_rank": entry.worst_case_rank,
                "dense_rank": entry.dense_rank,
                "tied_service_count": entry.tied_service_count,
                "Oef": entry.spectrum.o_ef,
                "Onf": entry.spectrum.o_nf,
                "Oep": entry.spectrum.o_ep,
                "Onp": entry.spectrum.o_np,
            }
            for entry in case_eval.ranked_services
        ],
    }


def _print_summary(summary: dict[str, Any], peak_memory_mb: float, output_path: Path) -> None:
    """Print single-root, double-root, and memory summaries to stdout."""
    single_worst = summary["single_root"]["worst_case"]
    single_dense = summary["single_root"]["dense"]
    double_worst = summary["double_root"]["worst_case"]
    double_dense = summary["double_root"]["dense"]

    print("=== Plain SBFL (Ochiai, label_source=dataset_label) ===")
    print("Assumption: assumes_perfect_anomaly_detection=True")
    print(f"Unranked / missing-root-cause cases: {single_worst['unranked_cases']}")
    print("\n-- Single-Root (headline = worst_case_rank, comparison = dense_rank) --")
    print(
        f"Worst-case (all n={single_worst['total_cases']}): "
        f"R@1={single_worst['all_cases']['recall_at_1']:.4f}, "
        f"R@3={single_worst['all_cases']['recall_at_3']:.4f}, "
        f"R@5={single_worst['all_cases']['recall_at_5']:.4f}"
    )
    print(
        f"Worst-case (observable n={single_worst['observable_cases']}): "
        f"R@1={single_worst['observable_only']['recall_at_1']:.4f}, "
        f"R@3={single_worst['observable_only']['recall_at_3']:.4f}, "
        f"R@5={single_worst['observable_only']['recall_at_5']:.4f}, "
        f"MAR={single_worst['observable_only']['mar']:.4f}"
    )
    print(
        f"Dense (observable n={single_dense['observable_cases']}): "
        f"R@1={single_dense['observable_only']['recall_at_1']:.4f}, "
        f"R@3={single_dense['observable_only']['recall_at_3']:.4f}, "
        f"R@5={single_dense['observable_only']['recall_at_5']:.4f}, "
        f"MAR={single_dense['observable_only']['mar']:.4f}"
    )

    print(f"\n-- Double-Root (n={double_worst['total_cases']}) --")
    print(
        "Worst-case | At least one: "
        f"R@1={double_worst['at_least_one_found']['recall_at_1']:.4f}, "
        f"R@3={double_worst['at_least_one_found']['recall_at_3']:.4f}, "
        f"R@5={double_worst['at_least_one_found']['recall_at_5']:.4f} | "
        "Both found: "
        f"FR@2={double_worst['both_found']['full_recall_at_2']:.4f}, "
        f"FR@3={double_worst['both_found']['full_recall_at_3']:.4f}, "
        f"FR@5={double_worst['both_found']['full_recall_at_5']:.4f} | "
        f"MAR={double_worst['mar']:.4f}"
    )
    print(
        "Dense      | At least one: "
        f"R@1={double_dense['at_least_one_found']['recall_at_1']:.4f}, "
        f"R@3={double_dense['at_least_one_found']['recall_at_3']:.4f}, "
        f"R@5={double_dense['at_least_one_found']['recall_at_5']:.4f} | "
        "Both found: "
        f"FR@2={double_dense['both_found']['full_recall_at_2']:.4f}, "
        f"FR@3={double_dense['both_found']['full_recall_at_3']:.4f}, "
        f"FR@5={double_dense['both_found']['full_recall_at_5']:.4f} | "
        f"MAR={double_dense['mar']:.4f}"
    )
    print(f"\nSaved rankings to: {output_path}")
    print(f"Peak process memory (peak_wset): {peak_memory_mb:.2f} MB")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Plain SBFL (Ochiai) baseline.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/A"))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/plain_sbfl_ochiai_dataset_label.json"),
    )
    args = parser.parse_args()

    fault_cases = discover_fault_cases(args.dataset_root)
    evaluations: list[CaseEvaluation] = []

    for loaded_case in iter_fault_cases(fault_cases):
        invocations = loaded_case.invocations
        # Explicitly pass dataset_label trace IDs as input; assumes perfect anomaly detection.
        abnormal_trace_ids = set(
            invocations.loc[invocations["dataset_label"] == 1, "trace_id"].astype(str)
        )
        spectrum_by_service = compute_trace_spectrum(invocations, abnormal_trace_ids)
        ranked_services = rank_services(spectrum_by_service, tie_tolerance=DEFAULT_TIE_TOLERANCE)
        evaluations.append(evaluate_case(loaded_case.summary, ranked_services))

    summary = summarize_evaluations(evaluations)
    peak_memory_mb = _get_peak_memory_mb()

    payload = {
        "metadata": {
            "method": "plain_sbfl",
            "risk_factor": "ochiai",
            "label_source": "dataset_label",
            "assumes_perfect_anomaly_detection": True,
            "tie_tolerance": DEFAULT_TIE_TOLERANCE,
            "headline_tie_rule": "worst_case_rank (last position in tied group)",
            "comparison_tie_rule": "dense_rank (1,1,2 matching Regular/SpectrumAnalysis.py)",
            "zero_abnormal_policy": (
                "Unobserved root causes get rank=None, count as 0 in all_cases Recall@K, "
                "and are excluded from observable_only Recall@K and MAR."
            ),
            "peak_memory_mb": round(peak_memory_mb, 2),
        },
        "summary": summary,
        "cases": [_serialize_case(case_eval) for case_eval in evaluations],
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2)

    _print_summary(summary, peak_memory_mb, args.output_path)


if __name__ == "__main__":
    main()
