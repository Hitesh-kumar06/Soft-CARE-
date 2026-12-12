"""Run CARE Stage 4 end-to-end evaluation, diagnostics, and Plain SBFL baselines."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import pandas as pd
import psutil

from care_rca.config import get_profile
from care_rca.data_loader import discover_fault_cases, iter_fault_cases
from care_rca.evaluation import CaseEvaluation, evaluate_case, summarize_evaluations
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE, compute_trace_spectrum, rank_services
from care_rca.weighted_spectrum import CareCaseResult, rank_weighted_spectrum, run_care_case


def _get_peak_memory_mb() -> float:
    """Return peak working set memory usage in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _extract_http_error_trace_ids(invocations: pd.DataFrame) -> set[str]:
    """Return trace_ids with http_status in 400..599 (matching Regular/SpectrumAnalysis.py)."""
    if invocations.empty or "http_status" not in invocations.columns:
        return set()
    numeric_status = pd.to_numeric(invocations["http_status"], errors="coerce")
    mask = numeric_status.between(400, 599, inclusive="both")
    return set(invocations.loc[mask, "trace_id"].astype(str).unique())


def _track_root_cause_cancellations(
    care_result: CareCaseResult,
    true_root_causes: tuple[str, ...],
    is_double_root: bool,
    counts: dict[str, Any],
) -> None:
    """Record how often Ochiai cancels Stage 2 node_score for true root causes."""
    bucket = counts["double_root"] if is_double_root else counts["single_root"]
    for root_cause in true_root_causes:
        bucket["total_root_causes"] += 1
        spec = care_result.weighted_spectrum.get(root_cause)
        if spec is None:
            bucket["not_in_any_graph"] += 1
            continue
        if spec.node_score_cancelled_in_ochiai:
            bucket["cancelled_count"] += 1
            reason = spec.cancellation_reason or "unknown"
            bucket["cancelled_reasons"][reason] = bucket["cancelled_reasons"].get(reason, 0) + 1
        else:
            reason = spec.cancellation_reason or "active_in_both_graphs"
            bucket["active_or_absent_abnormal_reasons"][reason] = (
                bucket["active_or_absent_abnormal_reasons"].get(reason, 0) + 1
            )


def _empty_cancellation_tracker() -> dict[str, Any]:
    """Create an empty cancellation statistics container."""
    return {
        "single_root": {
            "total_root_causes": 0,
            "cancelled_count": 0,
            "not_in_any_graph": 0,
            "cancelled_reasons": {},
            "active_or_absent_abnormal_reasons": {},
        },
        "double_root": {
            "total_root_causes": 0,
            "cancelled_count": 0,
            "not_in_any_graph": 0,
            "cancelled_reasons": {},
            "active_or_absent_abnormal_reasons": {},
        },
    }


def _finalize_cancellation_summary(tracker: dict[str, Any]) -> dict[str, Any]:
    """Compute combined totals and fractions for cancellation stats."""
    total_rc = tracker["single_root"]["total_root_causes"] + tracker["double_root"]["total_root_causes"]
    total_cancelled = tracker["single_root"]["cancelled_count"] + tracker["double_root"]["cancelled_count"]
    combined_reasons: Counter[str] = Counter()
    combined_reasons.update(tracker["single_root"]["cancelled_reasons"])
    combined_reasons.update(tracker["double_root"]["cancelled_reasons"])
    return {
        "all_root_causes": {
            "total_root_causes": total_rc,
            "cancelled_count": total_cancelled,
            "cancelled_fraction": (total_cancelled / total_rc) if total_rc else 0.0,
            "cancelled_reasons": dict(combined_reasons),
        },
        "single_root": tracker["single_root"],
        "double_root": tracker["double_root"],
    }


def _serialize_case_matches(evaluations: list[CaseEvaluation]) -> list[dict[str, Any]]:
    """Serialize compact per-case true-root-cause ranks for inspection without bloating JSON."""
    rows: list[dict[str, Any]] = []
    for ev in evaluations:
        rows.append(
            {
                "case_id": ev.case_id,
                "category": ev.category,
                "is_double_root": ev.is_double_root,
                "root_cause_results": [
                    {
                        "service": match.service,
                        "present": match.present_in_services,
                        "score": match.suspiciousness_score,
                        "worst_case_rank": match.worst_case_rank,
                        "dense_rank": match.dense_rank,
                        "tied_service_count": match.tied_service_count,
                    }
                    for match in ev.root_cause_matches
                ],
            }
        )
    return rows


def _format_row(label: str, summary: dict[str, Any]) -> str:
    """Format single-root worst-case / dense and double-root metrics on two concise lines."""
    sw = summary["single_root"]["worst_case"]
    sd = summary["single_root"]["dense"]
    dw = summary["double_root"]["worst_case"]
    dd = summary["double_root"]["dense"]
    line1 = (
        f"{label:34s} | Single-Worst (obs={sw['observable_cases']}/{sw['total_cases']}): "
        f"R@1={sw['observable_only']['recall_at_1']:.3f} R@3={sw['observable_only']['recall_at_3']:.3f} "
        f"R@5={sw['observable_only']['recall_at_5']:.3f} MAR={sw['observable_only']['mar']:.2f} "
        f"ASP={sw['observable_only']['asp']:.2f}"
    )
    line2 = (
        f"{'':34s} | Single-Dense: R@1={sd['observable_only']['recall_at_1']:.3f} "
        f"R@3={sd['observable_only']['recall_at_3']:.3f} R@5={sd['observable_only']['recall_at_5']:.3f} "
        f"MAR={sd['observable_only']['mar']:.2f} ASP={sd['observable_only']['asp']:.2f} || "
        f"Double-Worst (n={dw['total_cases']}): R@1={dw['at_least_one_found']['recall_at_1']:.3f} "
        f"R@5={dw['at_least_one_found']['recall_at_5']:.3f} "
        f"FR@2={dw['both_found']['full_recall_at_2']:.3f} FR@5={dw['both_found']['full_recall_at_5']:.3f} "
        f"MAR={dw['mar']:.2f} | Double-Dense FR@2={dd['both_found']['full_recall_at_2']:.3f} "
        f"FR@5={dd['both_found']['full_recall_at_5']:.3f}"
    )
    return line1 + "\n" + line2


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CARE Stage 4 and Plain SBFL baselines.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/A"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/care_stage4_summary.json"),
    )
    parser.add_argument(
        "--dataset-label-sbfl-path",
        type=Path,
        default=Path("results/plain_sbfl_ochiai_dataset_label.json"),
    )
    args = parser.parse_args()

    authors_profile = get_profile("authors")
    paper_profile = get_profile("paper")
    history_caches = load_or_build_all_history_caches(args.dataset_root / "uninjection", args.cache_dir)
    fault_cases = discover_fault_cases(args.dataset_root)

    variant_names = (
        "care_authors_ochiai",
        "care_paper_ochiai",
        "diagnostic_authors_trace_exclusion",
        "diagnostic_authors_uniform_node_scores",
        "diagnostic_paper_uniform_node_scores",
        "plain_sbfl_authors_detector",
        "plain_sbfl_paper_detector",
        "plain_sbfl_http_400_599",
    )
    evals: dict[str, list[CaseEvaluation]] = {name: [] for name in variant_names}
    double_root_m2_evals: dict[str, list[CaseEvaluation]] = {
        "care_authors_double_root_m2": [],
        "care_paper_double_root_m2": [],
    }
    graph_empty_counts: dict[str, dict[str, int]] = {
        name: {"abnormal_empty": 0, "normal_empty": 0}
        for name in variant_names[:5]
    }
    cancellations = {
        name: _empty_cancellation_tracker()
        for name in ("care_authors_ochiai", "care_paper_ochiai", "diagnostic_authors_trace_exclusion")
    }

    for loaded_case in iter_fault_cases(fault_cases):
        history = history_caches[infer_layout_for_metrics(loaded_case.summary.metrics)]
        is_double = len(loaded_case.summary.true_root_causes) > 1

        res_authors = run_care_case(
            loaded_case, history, authors_profile, risk_factor="ochiai", tie_tolerance=DEFAULT_TIE_TOLERANCE
        )
        res_paper = run_care_case(
            loaded_case, history, paper_profile, risk_factor="ochiai", tie_tolerance=DEFAULT_TIE_TOLERANCE
        )
        res_authors_te = run_care_case(
            loaded_case,
            history,
            authors_profile,
            risk_factor="ochiai",
            non_coverage_mode_override="trace_exclusion",
            tie_tolerance=DEFAULT_TIE_TOLERANCE,
        )
        res_authors_uni = run_care_case(
            loaded_case,
            history,
            authors_profile,
            risk_factor="ochiai",
            uniform_node_scores=True,
            tie_tolerance=DEFAULT_TIE_TOLERANCE,
        )
        res_paper_uni = run_care_case(
            loaded_case,
            history,
            paper_profile,
            risk_factor="ochiai",
            uniform_node_scores=True,
            tie_tolerance=DEFAULT_TIE_TOLERANCE,
        )

        care_runs = (
            ("care_authors_ochiai", res_authors),
            ("care_paper_ochiai", res_paper),
            ("diagnostic_authors_trace_exclusion", res_authors_te),
            ("diagnostic_authors_uniform_node_scores", res_authors_uni),
            ("diagnostic_paper_uniform_node_scores", res_paper_uni),
        )
        for name, care_res in care_runs:
            evals[name].append(evaluate_case(loaded_case.summary, care_res.ranked_services))
            if care_res.abnormal_graph_empty:
                graph_empty_counts[name]["abnormal_empty"] += 1
            if care_res.normal_graph_empty:
                graph_empty_counts[name]["normal_empty"] += 1
            if name in cancellations:
                _track_root_cause_cancellations(
                    care_res,
                    loaded_case.summary.true_root_causes,
                    is_double,
                    cancellations[name],
                )

        if is_double:
            m2_authors_ranked = rank_weighted_spectrum(
                res_authors.weighted_spectrum,
                risk_factor="m2_standard",
                tie_tolerance=DEFAULT_TIE_TOLERANCE,
            )
            m2_paper_ranked = rank_weighted_spectrum(
                res_paper.weighted_spectrum,
                risk_factor="m2_standard",
                tie_tolerance=DEFAULT_TIE_TOLERANCE,
            )
            double_root_m2_evals["care_authors_double_root_m2"].append(
                evaluate_case(loaded_case.summary, m2_authors_ranked)
            )
            double_root_m2_evals["care_paper_double_root_m2"].append(
                evaluate_case(loaded_case.summary, m2_paper_ranked)
            )

        # Plain SBFL runs using CARE detector labels and Regular HTTP 400-599 labels.
        sbfl_sources = (
            ("plain_sbfl_authors_detector", set(res_authors.detector_abnormal_trace_ids)),
            ("plain_sbfl_paper_detector", set(res_paper.detector_abnormal_trace_ids)),
            ("plain_sbfl_http_400_599", _extract_http_error_trace_ids(loaded_case.invocations)),
        )
        for name, abnormal_ids in sbfl_sources:
            spec = compute_trace_spectrum(loaded_case.invocations, abnormal_ids)
            ranked = rank_services(spec, tie_tolerance=DEFAULT_TIE_TOLERANCE)
            evals[name].append(evaluate_case(loaded_case.summary, ranked))

    summaries = {name: summarize_evaluations(cases) for name, cases in evals.items()}
    double_root_m2_summaries = {
        name: summarize_evaluations(cases)["double_root"]
        for name, cases in double_root_m2_evals.items()
    }
    cancellation_summaries = {
        name: _finalize_cancellation_summary(tracker) for name, tracker in cancellations.items()
    }

    dataset_label_summary: dict[str, Any] | None = None
    if args.dataset_label_sbfl_path.is_file():
        with args.dataset_label_sbfl_path.open("r", encoding="utf-8") as handle:
            dataset_label_summary = json.load(handle)["summary"]

    peak_memory_mb = _get_peak_memory_mb()
    output_payload = {
        "metadata": {
            "stage": "CARE Stage 4 (Eq. 10-11, Ochiai/M2 ranking, diagnostics, Plain SBFL comparison)",
            "main_reproduction_profile": "authors",
            "tie_tolerance": DEFAULT_TIE_TOLERANCE,
            "headline_tie_rule": "worst_case_rank",
            "comparison_tie_rule": "dense_rank",
            "total_cases": len(fault_cases),
            "peak_memory_mb": round(peak_memory_mb, 2),
        },
        "summaries": summaries,
        "double_root_m2_separate": double_root_m2_summaries,
        "plain_sbfl_dataset_label_reference": dataset_label_summary,
        "empty_graph_counts": graph_empty_counts,
        "true_root_cause_node_score_cancellations": cancellation_summaries,
        "case_details": {
            "care_authors_ochiai": _serialize_case_matches(evals["care_authors_ochiai"]),
            "care_paper_ochiai": _serialize_case_matches(evals["care_paper_ochiai"]),
            "care_authors_double_root_m2": _serialize_case_matches(
                double_root_m2_evals["care_authors_double_root_m2"]
            ),
            "care_paper_double_root_m2": _serialize_case_matches(
                double_root_m2_evals["care_paper_double_root_m2"]
            ),
        },
    }

    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        json.dump(output_payload, handle, indent=2)

    print("=== CARE Stage 4 & Baseline Comparison ===")
    for name in variant_names:
        print(_format_row(name, summaries[name]))
    if dataset_label_summary is not None:
        # Part 3 JSON may lack 'asp' key until re-run; guard safely if absent.
        sw_obs = dataset_label_summary["single_root"]["worst_case"]["observable_only"]
        if "asp" not in sw_obs:
            print(
                f"{'plain_sbfl_dataset_label':34s} | Single-Worst (obs={dataset_label_summary['single_root']['worst_case']['observable_cases']}/"
                f"{dataset_label_summary['single_root']['worst_case']['total_cases']}): "
                f"R@1={sw_obs['recall_at_1']:.3f} R@3={sw_obs['recall_at_3']:.3f} R@5={sw_obs['recall_at_5']:.3f} MAR={sw_obs['mar']:.2f}"
            )
        else:
            print(_format_row("plain_sbfl_dataset_label", dataset_label_summary))

    print("\n=== Double-Root Separate M2 (standard SBFL, matching weighted SpectrumAnalysis-doubleRoots.py) ===")
    for name, dr in double_root_m2_summaries.items():
        dw = dr["worst_case"]
        dd = dr["dense"]
        print(
            f"{name:34s} | Worst: R@1={dw['at_least_one_found']['recall_at_1']:.3f} R@3={dw['at_least_one_found']['recall_at_3']:.3f} "
            f"R@5={dw['at_least_one_found']['recall_at_5']:.3f} FR@2={dw['both_found']['full_recall_at_2']:.3f} "
            f"FR@3={dw['both_found']['full_recall_at_3']:.3f} FR@5={dw['both_found']['full_recall_at_5']:.3f} MAR={dw['mar']:.2f} ASP={dw['asp']:.2f}"
        )
        print(
            f"{'':34s} | Dense: R@1={dd['at_least_one_found']['recall_at_1']:.3f} R@3={dd['at_least_one_found']['recall_at_3']:.3f} "
            f"R@5={dd['at_least_one_found']['recall_at_5']:.3f} FR@2={dd['both_found']['full_recall_at_2']:.3f} "
            f"FR@3={dd['both_found']['full_recall_at_3']:.3f} FR@5={dd['both_found']['full_recall_at_5']:.3f} MAR={dd['mar']:.2f} ASP={dd['asp']:.2f}"
        )

    print("\n=== True Root Cause Ochiai Node-Score Cancellations ===")
    for name, csum in cancellation_summaries.items():
        all_rc = csum["all_root_causes"]
        print(
            f"{name:34s}: cancelled={all_rc['cancelled_count']}/{all_rc['total_root_causes']} "
            f"({all_rc['cancelled_fraction']:.2%}), reasons={all_rc['cancelled_reasons']}"
        )

    print(f"\nSaved Stage 4 summary to: {args.output_path}")
    print(f"Peak process memory (peak_wset): {peak_memory_mb:.2f} MB")


if __name__ == "__main__":
    main()
