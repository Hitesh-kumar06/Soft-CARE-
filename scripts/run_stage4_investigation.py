"""Diagnose Stage 4 divergence: dataset_label split, +1.0 feature rule, and all.xlsx comparison."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import pandas as pd
import psutil

from care_rca.config import get_profile
from care_rca.data_loader import discover_fault_cases, iter_fault_cases, load_fault_case
from care_rca.evaluation import CaseEvaluation, evaluate_case, summarize_evaluations
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE
from care_rca.weighted_spectrum import CareCaseResult, rank_weighted_spectrum, run_care_case


def _get_peak_memory_mb() -> float:
    """Return peak working set memory usage in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _load_reference_excel(excel_path: Path) -> dict[str, dict[str, Any]]:
    """Load case_id -> (rank, score, equal_ranks) from an authors' Excel sheet."""
    if not excel_path.is_file():
        return {}
    frame = pd.read_excel(excel_path)
    records: dict[str, dict[str, Any]] = {}
    for _, row in frame.iterrows():
        raw_path = row.get("Filename")
        if pd.isna(raw_path):
            continue
        case_id = Path(str(raw_path).replace("\\", "/")).stem
        records[case_id] = {
            "rank": int(row["Rank"]),
            "score": float(row["Score"]),
            "equal_ranks": int(row["Number of Services with Equal Ranks"]),
        }
    return records


def _compare_with_excel(
    evaluations: list[CaseEvaluation],
    ref_map: dict[str, dict[str, Any]],
    rank_field: str = "dense_rank",
) -> dict[str, Any]:
    """Compare observable single-root evaluations case by case against a reference Excel sheet."""
    if not ref_map:
        return {"available": False}

    matched_rank = 0
    matched_top1 = 0
    score_diffs: list[float] = []
    compared = 0
    mismatches_sample: list[dict[str, Any]] = []

    for ev in evaluations:
        if ev.is_double_root or ev.case_id not in ref_map:
            continue
        match = ev.root_cause_matches[0]
        our_rank = match.dense_rank if rank_field == "dense_rank" else match.worst_case_rank
        our_score = match.suspiciousness_score
        if our_rank is None or our_score is None:
            continue
        ref = ref_map[ev.case_id]
        compared += 1
        if our_rank == ref["rank"]:
            matched_rank += 1
        elif len(mismatches_sample) < 10:
            mismatches_sample.append(
                {
                    "case_id": ev.case_id,
                    "our_rank": our_rank,
                    "ref_rank": ref["rank"],
                    "our_score": round(our_score, 5),
                    "ref_score": round(ref["score"], 5),
                }
            )
        if our_rank == 1 and ref["rank"] == 1:
            matched_top1 += 1
        score_diffs.append(abs(our_score - ref["score"]))

    return {
        "available": True,
        "compared_cases": compared,
        "exact_rank_matches": matched_rank,
        "exact_rank_match_fraction": (matched_rank / compared) if compared else 0.0,
        "both_rank_1_count": matched_top1,
        "mean_abs_score_diff": (sum(score_diffs) / len(score_diffs)) if score_diffs else None,
        "sample_mismatches": mismatches_sample,
    }


def _update_detector_and_metric_stats(
    tracker: dict[str, Any],
    care_res: CareCaseResult,
    invocations: pd.DataFrame,
    is_double_root: bool,
) -> None:
    """Accumulate selected metric counts and trace-level precision/recall against dataset_label."""
    tracker["cases"] += 1
    if care_res.abnormal_graph_empty:
        tracker["abnormal_empty"] += 1
    if care_res.normal_graph_empty:
        tracker["normal_empty"] += 1

    edge_count = len(care_res.affected_metrics_by_edge)
    tracker["total_edges"] += edge_count
    for selected_metrics in care_res.affected_metrics_by_edge.values():
        tracker["total_selected_edge_metrics"] += len(selected_metrics)
        if selected_metrics:
            tracker["edges_with_at_least_one_metric"] += 1
        for metric_name in selected_metrics:
            tracker["metric_counts"][metric_name] = tracker["metric_counts"].get(metric_name, 0) + 1

    trace_df = invocations[["trace_id", "dataset_label"]].drop_duplicates("trace_id")
    det_abn = care_res.detector_abnormal_trace_ids
    is_pred = trace_df["trace_id"].astype(str).isin(det_abn)
    is_true = trace_df["dataset_label"] == 1

    tracker["total_traces"] += int(len(trace_df))
    tracker["true_abnormal_traces"] += int(is_true.sum())
    tracker["flagged_traces"] += int(is_pred.sum())
    tracker["tp"] += int((is_pred & is_true).sum())
    tracker["fp"] += int((is_pred & ~is_true).sum())
    tracker["fn"] += int((~is_pred & is_true).sum())


def _empty_detector_tracker() -> dict[str, Any]:
    return {
        "cases": 0,
        "abnormal_empty": 0,
        "normal_empty": 0,
        "total_edges": 0,
        "edges_with_at_least_one_metric": 0,
        "total_selected_edge_metrics": 0,
        "metric_counts": {},
        "total_traces": 0,
        "true_abnormal_traces": 0,
        "flagged_traces": 0,
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }


def _finalize_detector_tracker(t: dict[str, Any]) -> dict[str, Any]:
    tp, fp, fn = t["tp"], t["fp"], t["fn"]
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "cases": t["cases"],
        "abnormal_empty": t["abnormal_empty"],
        "normal_empty": t["normal_empty"],
        "total_edges": t["total_edges"],
        "edges_with_at_least_one_metric": t["edges_with_at_least_one_metric"],
        "total_selected_edge_metrics": t["total_selected_edge_metrics"],
        "metric_selection_counts": dict(
            sorted(t["metric_counts"].items(), key=lambda kv: (-kv[1], kv[0]))
        ),
        "total_traces": t["total_traces"],
        "true_abnormal_fraction": t["true_abnormal_traces"] / t["total_traces"],
        "flagged_fraction": t["flagged_traces"] / t["total_traces"],
        "precision": prec,
        "recall": rec,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _inspect_case_stages(
    case_id: str,
    dataset_root: Path,
    history: dict[tuple[str, str], Any],
    all_xlsx_map: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run all diagnostic configs on one named case for stage-by-stage inspection."""
    loaded_case = load_fault_case(dataset_root / "microservice" / "test" / f"{case_id}.pkl", "microservice")
    authors = get_profile("authors")
    paper = get_profile("paper")
    root_cause = loaded_case.summary.true_root_causes[0]

    configs = (
        ("authors_baseline", authors, 0.0, "detector"),
        ("authors_plus1", authors, 1.0, "detector"),
        ("authors_dataset_label", authors, 0.0, "dataset_label"),
        ("paper_baseline", paper, 0.0, "detector"),
        ("paper_plus1", paper, 1.0, "detector"),
        ("paper_dataset_label", paper, 0.0, "dataset_label"),
    )
    stage_details: dict[str, Any] = {}
    for label, prof, offset, src in configs:
        res = run_care_case(
            loaded_case,
            history,
            prof,
            feature_threshold_offset=offset,
            trace_label_source=src,
            tie_tolerance=DEFAULT_TIE_TOLERANCE,
        )
        ev = evaluate_case(loaded_case.summary, res.ranked_services)
        rc_match = ev.root_cause_matches[0]
        rc_spec = res.weighted_spectrum.get(root_cause)
        stage_details[label] = {
            "selected_edge_metrics_total": sum(len(v) for v in res.affected_metrics_by_edge.values()),
            "edges_with_selected": sum(1 for v in res.affected_metrics_by_edge.values() if v),
            "total_edges": len(res.affected_metrics_by_edge),
            "detector_abnormal_traces": res.detector_abnormal_trace_count,
            "normal_graph_empty": res.normal_graph_empty,
            "rc_worst_rank": rc_match.worst_case_rank,
            "rc_dense_rank": rc_match.dense_rank,
            "rc_score": rc_match.suspiciousness_score,
            "rc_weighted_spectrum": (
                {
                    "o_ef": rc_spec.o_ef,
                    "o_nf": rc_spec.o_nf,
                    "o_ep": rc_spec.o_ep,
                    "o_np": rc_spec.o_np,
                    "cancelled_in_ochiai": rc_spec.node_score_cancelled_in_ochiai,
                }
                if rc_spec
                else None
            ),
            "top3": [
                {"service": e.service, "score": e.suspiciousness_score, "dense_rank": e.dense_rank}
                for e in res.ranked_services[:3]
            ],
        }
    return {
        "case_id": case_id,
        "true_root_cause": root_cause,
        "trace_count": loaded_case.summary.trace_count,
        "true_abnormal_traces": loaded_case.summary.abnormal_trace_count,
        "reference_all_xlsx": all_xlsx_map.get(case_id),
        "variants": stage_details,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 4 diagnostics for dataset_label and +1.0 rule.")
    parser.add_argument("--dataset-root", type=Path, default=Path("data/raw/A"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--ref-all-xlsx", type=Path, default=Path("reference_care/CARE/final/ochiai/all.xlsx"))
    parser.add_argument("--ref-noise0-xlsx", type=Path, default=Path("reference_care/CARE/final/Noise/0/Ochiai.xlsx"))
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("results/care_stage4_investigation.json"),
    )
    args = parser.parse_args()

    authors = get_profile("authors")
    paper = get_profile("paper")
    history_caches = load_or_build_all_history_caches(args.dataset_root / "uninjection", args.cache_dir)
    fault_cases = discover_fault_cases(args.dataset_root)

    variant_specs = (
        ("diagnostic_authors_dataset_label", authors, 0.0, "dataset_label"),
        ("diagnostic_paper_dataset_label", paper, 0.0, "dataset_label"),
        ("diagnostic_authors_plus1", authors, 1.0, "detector"),
        ("diagnostic_paper_plus1", paper, 1.0, "detector"),
    )
    evals: dict[str, list[CaseEvaluation]] = {name: [] for name, _, _, _ in variant_specs}
    m2_evals: dict[str, list[CaseEvaluation]] = {name: [] for name, _, _, _ in variant_specs}
    trackers: dict[str, dict[str, Any]] = {name: _empty_detector_tracker() for name, _, _, _ in variant_specs}

    for loaded_case in iter_fault_cases(fault_cases):
        history = history_caches[infer_layout_for_metrics(loaded_case.summary.metrics)]
        is_double = len(loaded_case.summary.true_root_causes) > 1

        for name, prof, offset, src in variant_specs:
            care_res = run_care_case(
                loaded_case,
                history,
                prof,
                risk_factor="ochiai",
                feature_threshold_offset=offset,
                trace_label_source=src,
                tie_tolerance=DEFAULT_TIE_TOLERANCE,
            )
            evals[name].append(evaluate_case(loaded_case.summary, care_res.ranked_services))
            _update_detector_and_metric_stats(trackers[name], care_res, loaded_case.invocations, is_double)
            if is_double:
                m2_ranked = rank_weighted_spectrum(
                    care_res.weighted_spectrum,
                    risk_factor="m2_standard",
                    tie_tolerance=DEFAULT_TIE_TOLERANCE,
                )
                m2_evals[name].append(evaluate_case(loaded_case.summary, m2_ranked))

    summaries = {name: summarize_evaluations(cases) for name, cases in evals.items()}
    m2_summaries = {name: summarize_evaluations(cases)["double_root"] for name, cases in m2_evals.items()}
    detector_stats = {name: _finalize_detector_tracker(t) for name, t in trackers.items()}

    all_xlsx_map = _load_reference_excel(args.ref_all_xlsx)
    noise0_xlsx_map = _load_reference_excel(args.ref_noise0_xlsx)

    excel_comparisons = {
        "vs_all_xlsx": {name: _compare_with_excel(cases, all_xlsx_map, "dense_rank") for name, cases in evals.items()},
        "vs_noise0_xlsx": {
            name: _compare_with_excel(cases, noise0_xlsx_map, "dense_rank") for name, cases in evals.items()
        },
    }

    case_inspections = {
        cid: _inspect_case_stages(cid, args.dataset_root, history_caches["9metric"], all_xlsx_map)
        for cid in ("assurance_abort_1011", "auth_abort_1011")
    }

    peak_memory_mb = _get_peak_memory_mb()
    payload = {
        "metadata": {
            "purpose": "Diagnose CARE Stage 4 gap using dataset_label split and commented +1.0 feature rule",
            "total_cases": len(fault_cases),
            "peak_memory_mb": round(peak_memory_mb, 2),
        },
        "summaries": summaries,
        "double_root_m2_summaries": m2_summaries,
        "detector_and_feature_stats": detector_stats,
        "excel_comparisons": excel_comparisons,
        "case_stage_inspections": case_inspections,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    with args.output_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    print("=== CARE Stage 4 Investigation ===")
    for name, _, _, _ in variant_specs:
        sw = summaries[name]["single_root"]["worst_case"]["observable_only"]
        sd = summaries[name]["single_root"]["dense"]["observable_only"]
        dw = summaries[name]["double_root"]["worst_case"]
        det = detector_stats[name]
        print(
            f"{name:32s} | Single-Worst: R@1={sw['recall_at_1']:.3f} R@3={sw['recall_at_3']:.3f} R@5={sw['recall_at_5']:.3f} MAR={sw['mar']:.2f} ASP={sw['asp']:.2f}"
            f" | Single-Dense: R@1={sd['recall_at_1']:.3f} R@3={sd['recall_at_3']:.3f} R@5={sd['recall_at_5']:.3f} MAR={sd['mar']:.2f}"
        )
        print(
            f"{'':32s} | Double-Worst: R@1={dw['at_least_one_found']['recall_at_1']:.3f} R@5={dw['at_least_one_found']['recall_at_5']:.3f} FR@2={dw['both_found']['full_recall_at_2']:.3f} FR@5={dw['both_found']['full_recall_at_5']:.3f} MAR={dw['mar']:.2f}"
            f" | det_flagged={det['flagged_fraction']:.3f} P={det['precision']:.3f} R={det['recall']:.3f} empty_norm={det['normal_empty']}"
        )
        print(f"{'':32s} | selected_edge_metrics={det['total_selected_edge_metrics']}/{det['total_edges']} edges, counts={det['metric_selection_counts']}")

    print("\n=== Case-by-case Excel Comparison (188 cases) ===")
    for target_name, cmp_dict in excel_comparisons.items():
        print(f"-- {target_name} --")
        for name, c in cmp_dict.items():
            if c.get("available"):
                print(
                    f"  {name:32s}: exact_rank={c['exact_rank_matches']}/{c['compared_cases']} ({c['exact_rank_match_fraction']:.3f}), "
                    f"both_rank1={c['both_rank_1_count']}, mae_score={c['mean_abs_score_diff']:.4f}"
                )

    print(f"\nSaved investigation JSON to: {args.output_path}")
    print(f"Peak process memory (peak_wset): {peak_memory_mb:.2f} MB")


if __name__ == "__main__":
    main()
