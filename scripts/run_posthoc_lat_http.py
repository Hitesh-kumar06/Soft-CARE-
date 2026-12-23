"""Post-hoc exploratory evaluation of paper Stage 1 detector with latency + http_status only."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import gc
import json
from pathlib import Path
import time
from typing import Any

import psutil

from care_rca.config import get_profile
from care_rca.data_loader import load_fault_case
from care_rca.evaluation import evaluate_case
from care_rca.heldout_eval import extract_fault_type
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE, compute_trace_spectrum, rank_services
from care_rca.soft_care import (
    SoftCareParams,
    prepare_soft_care_case,
    run_soft_care_from_prepared,
)
from care_rca.split import load_dataset_split
from care_rca.statistics import apply_holm_bonferroni, summarize_paired_comparison

BASELINE_CHECKPOINT_FILES: dict[str, str] = {
    "plain_sbfl": "real_paper__plain_sbfl.json",
    "care_blend_0": "real_paper__care_blend_0.json",
    "soft_care_frozen": "real_paper__soft_care_frozen.json",
    "severity_only": "severity_only__constant.json",
}
EVAL_METHODS: tuple[str, ...] = ("plain_sbfl", "care_blend_0", "soft_care_frozen", "severity_only")
FAULT_TYPES: tuple[str, ...] = ("delay", "abort", "cpu")


def _get_peak_memory_mb() -> float:
    """Return peak working set memory in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _is_top1(worst_ranks: list[int | None], is_double_root: bool) -> bool:
    """Return True if a case achieves Top-1 (at-least-one for double-root)."""
    if is_double_root:
        return any(rank == 1 for rank in worst_ranks if rank is not None)
    return bool(worst_ranks) and worst_ranks[0] == 1


def _hit_at_k(worst_rank: int | None, cutoff: int) -> float:
    """Return 1.0 when worst_rank <= cutoff, counting None as a miss."""
    return 1.0 if (worst_rank is not None and worst_rank <= cutoff) else 0.0


def summarize_detector_counts(
    case_detector_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate trace-level precision, recall, flagged rate, and all-flagged cases."""
    tp = sum(int(row["tp"]) for row in case_detector_rows)
    fp = sum(int(row["fp"]) for row in case_detector_rows)
    fn = sum(int(row["fn"]) for row in case_detector_rows)
    tn = sum(int(row["tn"]) for row in case_detector_rows)
    total_traces = tp + fp + fn + tn
    flagged_traces = tp + fp
    precision = tp / flagged_traces if flagged_traces > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "cases": len(case_detector_rows),
        "total_traces": total_traces,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "flagged_traces": flagged_traces,
        "flagged_fraction": flagged_traces / total_traces if total_traces > 0 else 0.0,
        "precision": precision,
        "recall": recall,
        "all_flagged_cases": sum(1 for row in case_detector_rows if bool(row["all_flagged"])),
        "none_flagged_cases": sum(1 for row in case_detector_rows if bool(row["none_flagged"])),
    }


def summarize_single_root_rows(
    case_rows: list[dict[str, Any]],
    unobservable_ids: set[str],
) -> dict[str, Any]:
    """Compute single-root R@1/3/5 over all cases and MAR over observable cases."""
    total_cases = len(case_rows)
    if total_cases == 0:
        return {"total_cases": 0, "observable_cases": 0, "unranked_observable_cases": 0}

    r1_vals = [_hit_at_k(row["worst_ranks"][0], 1) for row in case_rows]
    r3_vals = [_hit_at_k(row["worst_ranks"][0], 3) for row in case_rows]
    r5_vals = [_hit_at_k(row["worst_ranks"][0], 5) for row in case_rows]

    observable_rows = [row for row in case_rows if row["case_id"] not in unobservable_ids]
    ranked_observable = [float(row["worst_ranks"][0]) for row in observable_rows if row["worst_ranks"][0] is not None]
    unranked_observable = [row["case_id"] for row in observable_rows if row["worst_ranks"][0] is None]

    return {
        "total_cases": total_cases,
        "observable_cases": len(observable_rows),
        "ranked_observable_cases": len(ranked_observable),
        "unranked_observable_cases": len(unranked_observable),
        "unranked_observable_case_ids": unranked_observable,
        "r1": sum(r1_vals) / total_cases,
        "r3": sum(r3_vals) / total_cases,
        "r5": sum(r5_vals) / total_cases,
        "mar": sum(ranked_observable) / len(ranked_observable) if ranked_observable else None,
    }


def summarize_double_root_rows(case_rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute double-root Any R@1/3/5, FR@2/3/5, and MAR separately."""
    total_cases = len(case_rows)
    if total_cases == 0:
        return {"total_cases": 0}

    r1 = r3 = r5 = fr2 = fr3 = fr5 = 0
    mar_values: list[float] = []
    for row in case_rows:
        ranks = row["worst_ranks"]
        if any(rank is not None and rank <= 1 for rank in ranks):
            r1 += 1
        if any(rank is not None and rank <= 3 for rank in ranks):
            r3 += 1
        if any(rank is not None and rank <= 5 for rank in ranks):
            r5 += 1
        if all(rank is not None and rank <= 2 for rank in ranks):
            fr2 += 1
        if all(rank is not None and rank <= 3 for rank in ranks):
            fr3 += 1
        if all(rank is not None and rank <= 5 for rank in ranks):
            fr5 += 1
        if all(rank is not None for rank in ranks):
            mar_values.append(sum(float(rank) for rank in ranks) / len(ranks))

    return {
        "total_cases": total_cases,
        "ranked_cases_for_mar": len(mar_values),
        "r1": r1 / total_cases,
        "r3": r3 / total_cases,
        "r5": r5 / total_cases,
        "fr2": fr2 / total_cases,
        "fr3": fr3 / total_cases,
        "fr5": fr5 / total_cases,
        "mar": sum(mar_values) / len(mar_values) if mar_values else None,
    }


def compute_fixed_and_broken_cases(
    baseline_by_case: dict[str, dict[str, Any]],
    candidate_by_case: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Identify cases moving into Top-1 (fixed) and out of Top-1 (broken)."""
    fixed_single: list[dict[str, Any]] = []
    broken_single: list[dict[str, Any]] = []
    fixed_double: list[dict[str, Any]] = []
    broken_double: list[dict[str, Any]] = []

    for cid in sorted(candidate_by_case):
        base_row = baseline_by_case[cid]
        cand_row = candidate_by_case[cid]
        is_dr = bool(cand_row["is_double_root"])
        base_top1 = _is_top1(base_row["worst_ranks"], is_dr)
        cand_top1 = _is_top1(cand_row["worst_ranks"], is_dr)
        if base_top1 == cand_top1:
            continue

        transition = {
            "case_id": cid,
            "fault_type": cand_row["fault_type"],
            "category": cand_row["category"],
            "paper_ranks": base_row["worst_ranks"],
            "lat_http_ranks": cand_row["worst_ranks"],
        }
        if not base_top1 and cand_top1:
            (fixed_double if is_dr else fixed_single).append(transition)
        else:
            (broken_double if is_dr else broken_single).append(transition)

    return {
        "single_root": {
            "fixed_count": len(fixed_single),
            "broken_count": len(broken_single),
            "net_gain": len(fixed_single) - len(broken_single),
            "fixed_cases": fixed_single,
            "broken_cases": broken_single,
        },
        "double_root": {
            "fixed_count": len(fixed_double),
            "broken_count": len(broken_double),
            "net_gain": len(fixed_double) - len(broken_double),
            "fixed_cases": fixed_double,
            "broken_cases": broken_double,
        },
    }


def _single_root_metric_vectors(
    by_case: dict[str, dict[str, Any]],
    single_root_ids: list[str],
    observable_ids: list[str],
) -> tuple[list[float], list[float], list[str]]:
    """Build aligned per-case R@1 vector (all SR) and MAR vector (observable with finite ranks)."""
    r1_vec = [_hit_at_k(by_case[cid]["worst_ranks"][0], 1) for cid in single_root_ids]
    mar_ids = [cid for cid in observable_ids if by_case[cid]["worst_ranks"][0] is not None]
    mar_vec = [float(by_case[cid]["worst_ranks"][0]) for cid in mar_ids]
    return r1_vec, mar_vec, mar_ids


def compute_paired_posthoc_families(
    paper_cases_by_method: dict[str, dict[str, dict[str, Any]]],
    lat_http_cases_by_method: dict[str, dict[str, dict[str, Any]]],
    single_root_ids: list[str],
    observable_ids: list[str],
    bootstrap_resamples: int = 10_000,
    permutation_resamples: int = 100_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Run paired sign-flip permutation tests and Holm adjustments for both families."""
    upgrade_tests_r1: list[dict[str, Any]] = []
    upgrade_tests_mar: list[dict[str, Any]] = []

    for method_id in ("plain_sbfl", "care_blend_0", "soft_care_frozen"):
        base_map = paper_cases_by_method[method_id]
        cand_map = lat_http_cases_by_method[method_id]
        base_r1, _, _ = _single_root_metric_vectors(base_map, single_root_ids, observable_ids)
        cand_r1, _, _ = _single_root_metric_vectors(cand_map, single_root_ids, observable_ids)
        res_r1 = summarize_paired_comparison(
            cand_r1, base_r1, bootstrap_resamples, permutation_resamples, seed
        )
        upgrade_tests_r1.append({"comparison": f"{method_id}: lat_http - paper", **res_r1})

        # Align MAR on observable cases ranked by both runs.
        mar_ids = [
            cid
            for cid in observable_ids
            if base_map[cid]["worst_ranks"][0] is not None
            and cand_map[cid]["worst_ranks"][0] is not None
        ]
        base_mar = [float(base_map[cid]["worst_ranks"][0]) for cid in mar_ids]
        cand_mar = [float(cand_map[cid]["worst_ranks"][0]) for cid in mar_ids]
        res_mar = summarize_paired_comparison(
            cand_mar, base_mar, bootstrap_resamples, permutation_resamples, seed
        )
        upgrade_tests_mar.append({"comparison": f"{method_id}: lat_http - paper", **res_mar})

    for row, adj in zip(
        upgrade_tests_r1, apply_holm_bonferroni([r["p_value"] for r in upgrade_tests_r1]), strict=True
    ):
        row["holm_p_value"] = adj
    for row, adj in zip(
        upgrade_tests_mar, apply_holm_bonferroni([r["p_value"] for r in upgrade_tests_mar]), strict=True
    ):
        row["holm_p_value"] = adj

    method_contrasts = (
        ("soft_care_frozen", "care_blend_0"),
        ("soft_care_frozen", "plain_sbfl"),
        ("soft_care_frozen", "severity_only"),
        ("care_blend_0", "severity_only"),
    )
    between_r1: list[dict[str, Any]] = []
    between_mar: list[dict[str, Any]] = []
    for lhs, rhs in method_contrasts:
        lhs_map = lat_http_cases_by_method[lhs]
        rhs_map = lat_http_cases_by_method[rhs]
        lhs_r1, _, _ = _single_root_metric_vectors(lhs_map, single_root_ids, observable_ids)
        rhs_r1, _, _ = _single_root_metric_vectors(rhs_map, single_root_ids, observable_ids)
        res_r1 = summarize_paired_comparison(
            lhs_r1, rhs_r1, bootstrap_resamples, permutation_resamples, seed
        )
        between_r1.append({"comparison": f"{lhs} - {rhs}", **res_r1})

        mar_ids = [
            cid
            for cid in observable_ids
            if lhs_map[cid]["worst_ranks"][0] is not None
            and rhs_map[cid]["worst_ranks"][0] is not None
        ]
        lhs_mar = [float(lhs_map[cid]["worst_ranks"][0]) for cid in mar_ids]
        rhs_mar = [float(rhs_map[cid]["worst_ranks"][0]) for cid in mar_ids]
        res_mar = summarize_paired_comparison(
            lhs_mar, rhs_mar, bootstrap_resamples, permutation_resamples, seed
        )
        between_mar.append({"comparison": f"{lhs} - {rhs}", **res_mar})

    for row, adj in zip(
        between_r1, apply_holm_bonferroni([r["p_value"] for r in between_r1]), strict=True
    ):
        row["holm_p_value"] = adj
    for row, adj in zip(
        between_mar, apply_holm_bonferroni([r["p_value"] for r in between_mar]), strict=True
    ):
        row["holm_p_value"] = adj

    return {
        "detector_upgrade_family_3_tests": {"r1": upgrade_tests_r1, "mar": upgrade_tests_mar},
        "within_lat_http_method_family_4_tests": {"r1": between_r1, "mar": between_mar},
    }


def _load_baseline_checkpoints(checkpoint_dir: Path) -> dict[str, dict[str, dict[str, Any]]]:
    """Load real_paper and severity_only per-case results from frozen Part 6 checkpoints."""
    loaded: dict[str, dict[str, dict[str, Any]]] = {}
    for method_id, filename in BASELINE_CHECKPOINT_FILES.items():
        payload = json.loads((checkpoint_dir / filename).read_text(encoding="utf-8"))
        loaded[method_id] = {row["case_id"]: row for row in payload["cases"]}
    return loaded


def _summarize_methods_all_and_by_fault(
    cases_by_method: dict[str, dict[str, dict[str, Any]]],
    unobservable_ids: set[str],
) -> dict[str, Any]:
    """Summarize single-root and double-root overall and by fault type for every method."""
    out: dict[str, Any] = {}
    for method_id in EVAL_METHODS:
        rows = list(cases_by_method[method_id].values())
        sr_rows = [row for row in rows if not row["is_double_root"]]
        dr_rows = [row for row in rows if row["is_double_root"]]
        out[method_id] = {
            "single_root": summarize_single_root_rows(sr_rows, unobservable_ids),
            "double_root": summarize_double_root_rows(dr_rows),
            "by_fault_type": {
                ft: {
                    "single_root": summarize_single_root_rows(
                        [row for row in sr_rows if row["fault_type"] == ft], unobservable_ids
                    ),
                    "double_root": summarize_double_root_rows(
                        [row for row in dr_rows if row["fault_type"] == ft]
                    ),
                }
                for ft in FAULT_TYPES
            },
        }
    return out


def _format_markdown_report(results: dict[str, Any]) -> str:
    """Format concise Markdown tables explicitly labelled post-hoc and exploratory."""
    lines: list[str] = [
        "# Post-Hoc Exploratory Check: `paper` Stage 1 Detector with `latency + http_status` Only",
        "",
        "> **POST-HOC AND EXPLORATORY ONLY:** The `140` evaluation cases were previously inspected in Parts 3–4, Part 6 v1, and Part 8. Frozen Soft-CARE v1 results (`results/part6_heldout_results.json`) remain the primary results.",
        "",
        "## 1. Stage 1 Detector Trace Performance (`140` Evaluation Cases)",
        "",
        "| Detector | Subset | Cases | Flagged | Precision | Recall | All-Flagged Cases |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for det_name in ("paper", "diagnostic_lat_http"):
        det_block = results["detector_stats"][det_name]
        ovr = det_block["overall"]
        lines.append(
            f"| `{det_name}` | Overall | {ovr['cases']} | {100*ovr['flagged_fraction']:.2f}% | {ovr['precision']:.4f} | {ovr['recall']:.4f} | {ovr['all_flagged_cases']} |"
        )
        for ft in FAULT_TYPES:
            sub = det_block["by_fault_type"][ft]
            lines.append(
                f"| `{det_name}` | `fault={ft}` | {sub['cases']} | {100*sub['flagged_fraction']:.2f}% | {sub['precision']:.4f} | {sub['recall']:.4f} | {sub['all_flagged_cases']} |"
            )

    lines.extend([
        "",
        "## 2. Single-Root Results (`132` Cases; `131` Observable MAR; Worst-Case Rank)",
        "",
        "| Detector | Method | R@1 | R@3 | R@5 | MAR |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for det_key, det_label in (("paper", "paper (all)"), ("diagnostic_lat_http", "diagnostic_lat_http")):
        for method_id in EVAL_METHODS:
            sr = results["localization"][det_key][method_id]["single_root"]
            mar_str = f"{sr['mar']:.4f}" if sr["mar"] is not None else "n/a"
            lines.append(
                f"| `{det_label}` | `{method_id}` | {sr['r1']:.4f} | {sr['r3']:.4f} | {sr['r5']:.4f} | {mar_str} |"
            )

    lines.extend([
        "",
        "## 3. Double-Root Results (`8` Cases; Separate Reporting)",
        "",
        "| Detector | Method | Any R@1 | Any R@3 | Any R@5 | FR@2 | FR@3 | FR@5 | MAR |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for det_key, det_label in (("paper", "paper (all)"), ("diagnostic_lat_http", "diagnostic_lat_http")):
        for method_id in EVAL_METHODS:
            dr = results["localization"][det_key][method_id]["double_root"]
            mar_str = f"{dr['mar']:.4f}" if dr["mar"] is not None else "n/a"
            lines.append(
                f"| `{det_label}` | `{method_id}` | {dr['r1']:.4f} | {dr['r3']:.4f} | {dr['r5']:.4f} | {dr['fr2']:.4f} | {dr['fr3']:.4f} | {dr['fr5']:.4f} | {mar_str} |"
            )

    lines.extend([
        "",
        "## 4. Exploratory Paired Tests (Single-Root)",
        "",
        "| Family | Metric | Comparison | Mean Diff | 95% Bootstrap CI | Raw p | Holm p |",
        "| --- | --- | --- | ---: | --- | ---: | ---: |",
    ])
    for fam_key, fam_label in (
        ("detector_upgrade_family_3_tests", "Detector upgrade (3)"),
        ("within_lat_http_method_family_4_tests", "Within lat+http (4)"),
    ):
        for metric_key in ("r1", "mar"):
            for row in results["paired_tests"][fam_key][metric_key]:
                lines.append(
                    f"| {fam_label} | {metric_key.upper()} | `{row['comparison']}` | {row['mean_difference']:+.4f} | [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}] | {row['p_value']:.5f} | {row['holm_p_value']:.5f} |"
                )

    return "\n".join(lines) + "\n"


def main() -> None:
    """Execute the single post-hoc lat+http run across all 140 evaluation cases."""
    parser = argparse.ArgumentParser(description="Post-hoc lat+http Stage 1 check on 140 evaluation cases.")
    parser.add_argument("--protocol", type=Path, default=Path("configs/part6_heldout_protocol.json"))
    parser.add_argument("--uninjection-dir", type=Path, default=Path("data/raw/A/uninjection"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed/history_cache"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("results/part6_heldout_checkpoints"))
    parser.add_argument("--out-json", type=Path, default=Path("results/posthoc_lat_http_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("results/posthoc_lat_http_tables.md"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    split = load_dataset_split(Path(protocol["split_path"]))
    unobservable_ids = set(protocol["unobservable_single_root_cases"])
    frozen = protocol["frozen_soft_care_config"]

    authors_profile = get_profile(frozen["ranking_profile"])
    paper_profile = get_profile("paper")
    lat_http_profile = get_profile("diagnostic_lat_http")
    history_caches = load_or_build_all_history_caches(args.uninjection_dir, args.cache_dir)

    care_params = SoftCareParams(
        blend=0.0,
        midpoint=float(frozen["midpoint"]),
        steepness=float(frozen["steepness"]),
        evidence_severity_source=frozen["evidence_severity_source"],
        severity_mode=frozen["severity_mode"],
    )
    soft_params = SoftCareParams(
        blend=float(frozen["blend"]),
        midpoint=float(frozen["midpoint"]),
        steepness=float(frozen["steepness"]),
        evidence_severity_source=frozen["evidence_severity_source"],
        severity_mode=frozen["severity_mode"],
    )

    paper_baseline_cases = _load_baseline_checkpoints(args.checkpoint_dir)
    lat_http_cases: dict[str, dict[str, dict[str, Any]]] = {
        method_id: {} for method_id in EVAL_METHODS
    }
    lat_http_cases["severity_only"] = paper_baseline_cases["severity_only"]

    detector_case_rows: dict[str, list[dict[str, Any]]] = {"paper": [], "diagnostic_lat_http": []}
    single_root_ids: list[str] = []

    for index, entry in enumerate(split.evaluation, 1):
        loaded_case = load_fault_case(entry.relative_path, entry.category)
        layout = infer_layout_for_metrics(loaded_case.summary.metrics)
        history_stats = history_caches[layout]
        fault_type = extract_fault_type(loaded_case.summary.case_id)
        if len(loaded_case.summary.true_root_causes) == 1:
            single_root_ids.append(loaded_case.summary.case_id)

        prepared = prepare_soft_care_case(
            loaded_case,
            history_stats,
            ranking_profiles=(authors_profile, paper_profile, lat_http_profile),
            evidence_sources=(frozen["evidence_severity_source"],),
        )

        # Record Stage 1 trace detector confusion counts for both paper and diagnostic_lat_http.
        ds_labels = prepared.dataset_labels_by_trace
        for det_name in ("paper", "diagnostic_lat_http"):
            det_labels = prepared.detector_labels_by_profile[det_name]
            tp = fp = fn = tn = 0
            for tid, y_true in ds_labels.items():
                y_pred = det_labels.get(tid, 0)
                if y_true == 1 and y_pred == 1:
                    tp += 1
                elif y_true == 0 and y_pred == 1:
                    fp += 1
                elif y_true == 1 and y_pred == 0:
                    fn += 1
                else:
                    tn += 1
            total_t = len(ds_labels)
            detector_case_rows[det_name].append({
                "case_id": loaded_case.summary.case_id,
                "category": loaded_case.summary.category,
                "fault_type": fault_type,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "all_flagged": total_t > 0 and (tp + fp) == total_t,
                "none_flagged": (tp + fp) == 0,
            })

        lat_labels = prepared.detector_labels_by_profile["diagnostic_lat_http"]
        lat_abnormal_ids = {tid for tid, lbl in lat_labels.items() if lbl == 1}

        sbfl_spectrum = compute_trace_spectrum(
            prepared.annotated_by_profile[authors_profile.name], lat_abnormal_ids
        )
        sbfl_ranked = rank_services(sbfl_spectrum, float(frozen["tie_tolerance"]))
        care_ranked = run_soft_care_from_prepared(
            prepared,
            authors_profile,
            care_params,
            risk_factor=frozen["risk_factor"],
            custom_trace_labels=lat_labels,
            tie_tolerance=float(frozen["tie_tolerance"]),
        ).ranked_services
        soft_ranked = run_soft_care_from_prepared(
            prepared,
            authors_profile,
            soft_params,
            risk_factor=frozen["risk_factor"],
            custom_trace_labels=lat_labels,
            tie_tolerance=float(frozen["tie_tolerance"]),
        ).ranked_services

        for method_id, ranked in (
            ("plain_sbfl", sbfl_ranked),
            ("care_blend_0", care_ranked),
            ("soft_care_frozen", soft_ranked),
        ):
            ev = evaluate_case(loaded_case.summary, ranked)
            lat_http_cases[method_id][ev.case_id] = {
                "case_id": ev.case_id,
                "category": ev.category,
                "fault_type": fault_type,
                "is_double_root": ev.is_double_root,
                "worst_ranks": [m.worst_case_rank for m in ev.root_cause_matches],
                "dense_ranks": [m.dense_rank for m in ev.root_cause_matches],
                "tied_counts": [m.tied_service_count for m in ev.root_cause_matches],
            }

        del loaded_case, prepared
        if index % 20 == 0:
            gc.collect()
            print(f"[{index}/140] processed (elapsed={time.perf_counter()-t0:.1f}s)", flush=True)

    observable_ids = [cid for cid in single_root_ids if cid not in unobservable_ids]
    detector_stats_summary: dict[str, Any] = {}
    for det_name in ("paper", "diagnostic_lat_http"):
        d_rows = detector_case_rows[det_name]
        detector_stats_summary[det_name] = {
            "overall": summarize_detector_counts(d_rows),
            "by_fault_type": {
                ft: summarize_detector_counts([r for r in d_rows if r["fault_type"] == ft])
                for ft in FAULT_TYPES
            },
        }

    transitions = {
        method_id: compute_fixed_and_broken_cases(
            paper_baseline_cases[method_id], lat_http_cases[method_id]
        )
        for method_id in ("plain_sbfl", "care_blend_0", "soft_care_frozen")
    }

    stat_cfg = protocol["statistics"]
    paired_tests = compute_paired_posthoc_families(
        paper_baseline_cases,
        lat_http_cases,
        single_root_ids,
        observable_ids,
        bootstrap_resamples=int(stat_cfg["bootstrap_resamples"]),
        permutation_resamples=int(stat_cfg["permutation_resamples"]),
        seed=int(stat_cfg["permutation_seed"]),
    )

    payload = {
        "status": "POST_HOC_EXPLORATORY_ONLY",
        "primary_results_reference": "results/part6_heldout_results.json (frozen Soft-CARE v1 remains primary)",
        "protocol_doc": "docs/posthoc_detector_protocol.md",
        "detector_profile": asdict(lat_http_profile),
        "baseline_detector_profile": asdict(paper_profile),
        "ranking_config": frozen,
        "detector_stats": detector_stats_summary,
        "localization": {
            "paper": _summarize_methods_all_and_by_fault(paper_baseline_cases, unobservable_ids),
            "diagnostic_lat_http": _summarize_methods_all_and_by_fault(lat_http_cases, unobservable_ids),
        },
        "transitions_lat_http_vs_paper": transitions,
        "paired_tests": paired_tests,
        "per_case_lat_http": lat_http_cases,
        "runtime": {
            "elapsed_seconds": round(time.perf_counter() - t0, 2),
            "peak_memory_mb": round(_get_peak_memory_mb(), 2),
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    args.out_md.write_text(_format_markdown_report(payload), encoding="utf-8")
    print(f"Done in {payload['runtime']['elapsed_seconds']}s, peak RAM={payload['runtime']['peak_memory_mb']} MB")


if __name__ == "__main__":
    main()
