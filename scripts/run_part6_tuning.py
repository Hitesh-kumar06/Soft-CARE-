"""Part 6 tuning sweep on the 60 tuning cases only (never touches the 140 held-out cases)."""

from __future__ import annotations

import argparse
from itertools import product
import json
from pathlib import Path
import time
from typing import Any

import psutil

from care_rca.config import get_profile
from care_rca.data_loader import load_fault_case
from care_rca.evaluation import CaseEvaluation, evaluate_case, summarize_evaluations
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.noise import flip_trace_labels
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE, compute_trace_spectrum, rank_services
from care_rca.soft_care import (
    PreparedSoftCareCase,
    SoftCareParams,
    prepare_soft_care_case,
    run_soft_care_from_prepared,
)
from care_rca.split import load_dataset_split


def _get_peak_memory_mb() -> float:
    """Return peak working set memory in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _extract_slice_metrics(summary: dict[str, Any]) -> dict[str, Any]:
    """Extract compact single-root and double-root metrics for aggregation."""
    sw = summary["single_root"]["worst_case"]["observable_only"]
    sd = summary["single_root"]["dense"]["observable_only"]
    dw = summary["double_root"]["worst_case"]
    return {
        "single_worst_r1": sw["recall_at_1"],
        "single_worst_r3": sw["recall_at_3"],
        "single_worst_r5": sw["recall_at_5"],
        "single_worst_mar": sw["mar"],
        "single_worst_asp": sw["asp"],
        "single_dense_r1": sd["recall_at_1"],
        "single_dense_mar": sd["mar"],
        "double_worst_r1": dw["at_least_one_found"]["recall_at_1"],
        "double_worst_r5": dw["at_least_one_found"]["recall_at_5"],
        "double_worst_fr2": dw["both_found"]["full_recall_at_2"],
        "double_worst_fr5": dw["both_found"]["full_recall_at_5"],
        "double_worst_mar": dw["mar"],
    }


def _aggregate_noise_curve(
    per_noise_seed_metrics: dict[float, list[dict[str, Any]]],
    noise_levels: list[float],
) -> dict[str, Any]:
    """Average metrics per noise level across seeds, then equally across all noise levels."""
    by_noise: dict[str, dict[str, float]] = {}
    metric_keys = list(next(iter(per_noise_seed_metrics.values()))[0].keys())
    for noise_rate in noise_levels:
        seed_rows = per_noise_seed_metrics[noise_rate]
        by_noise[f"{noise_rate:.2f}"] = {
            key: sum(row[key] for row in seed_rows) / len(seed_rows) for key in metric_keys
        }

    overall_mean = {
        key: sum(by_noise[f"{nr:.2f}"][key] for nr in noise_levels) / len(noise_levels)
        for key in metric_keys
    }
    return {"by_noise": by_noise, "overall_mean": overall_mean}


def _evaluate_prepared_config(
    prepared_cases: list[PreparedSoftCareCase],
    ranking_profile_name: str,
    params: SoftCareParams,
    noise_levels: list[float],
    seeds: list[int],
    flipped_labels_cache: dict[tuple[float, int, str], dict[str, int]],
) -> dict[str, Any]:
    """Evaluate one Soft-CARE (or CARE blend=0) config across all (noise, seed) slices."""
    profile = get_profile(ranking_profile_name)
    per_noise_seed: dict[float, list[dict[str, Any]]] = {}

    for noise_rate in noise_levels:
        if noise_rate == 0.0:
            evals: list[CaseEvaluation] = []
            for prep in prepared_cases:
                clean = flipped_labels_cache[(0.0, seeds[0], prep.summary.case_id)]
                res = run_soft_care_from_prepared(
                    prep, profile, params, custom_trace_labels=clean, tie_tolerance=DEFAULT_TIE_TOLERANCE
                )
                evals.append(evaluate_case(prep.summary, res.ranked_services))
            slice_metrics = _extract_slice_metrics(summarize_evaluations(evals))
            per_noise_seed[noise_rate] = [slice_metrics for _ in seeds]
            continue

        seed_list: list[dict[str, Any]] = []
        for seed in seeds:
            evals = []
            for prep in prepared_cases:
                labels = flipped_labels_cache[(noise_rate, seed, prep.summary.case_id)]
                res = run_soft_care_from_prepared(
                    prep, profile, params, custom_trace_labels=labels, tie_tolerance=DEFAULT_TIE_TOLERANCE
                )
                evals.append(evaluate_case(prep.summary, res.ranked_services))
            seed_list.append(_extract_slice_metrics(summarize_evaluations(evals)))
        per_noise_seed[noise_rate] = seed_list

    return _aggregate_noise_curve(per_noise_seed, noise_levels)


def _evaluate_plain_sbfl_on_tuning(
    prepared_cases: list[PreparedSoftCareCase],
    noise_levels: list[float],
    seeds: list[int],
    flipped_labels_cache: dict[tuple[float, int, str], dict[str, int]],
) -> dict[str, Any]:
    """Evaluate Plain SBFL (Ochiai) on the exact same flipped trace labels."""
    per_noise_seed: dict[float, list[dict[str, Any]]] = {}
    for noise_rate in noise_levels:
        if noise_rate == 0.0:
            evals: list[CaseEvaluation] = []
            for prep in prepared_cases:
                ann = prep.annotated_by_profile["authors"]
                clean = flipped_labels_cache[(0.0, seeds[0], prep.summary.case_id)]
                abn_ids = {tid for tid, lbl in clean.items() if lbl == 1}
                spec = compute_trace_spectrum(ann, abn_ids)
                evals.append(evaluate_case(prep.summary, rank_services(spec, DEFAULT_TIE_TOLERANCE)))
            slice_metrics = _extract_slice_metrics(summarize_evaluations(evals))
            per_noise_seed[noise_rate] = [slice_metrics for _ in seeds]
            continue

        seed_list: list[dict[str, Any]] = []
        for seed in seeds:
            evals = []
            for prep in prepared_cases:
                ann = prep.annotated_by_profile["authors"]
                labels = flipped_labels_cache[(noise_rate, seed, prep.summary.case_id)]
                abn_ids = {tid for tid, lbl in labels.items() if lbl == 1}
                spec = compute_trace_spectrum(ann, abn_ids)
                evals.append(evaluate_case(prep.summary, rank_services(spec, DEFAULT_TIE_TOLERANCE)))
            seed_list.append(_extract_slice_metrics(summarize_evaluations(evals)))
        per_noise_seed[noise_rate] = seed_list

    return _aggregate_noise_curve(per_noise_seed, noise_levels)


def _evaluate_severity_only_once(
    prepared_cases: list[PreparedSoftCareCase],
    ranking_profile_name: str,
    midpoint: float,
    steepness: float,
) -> dict[str, Any]:
    """Evaluate blend=1.0 once over tuning cases (invariant to noise_rate and seed)."""
    profile = get_profile(ranking_profile_name)
    params = SoftCareParams(
        blend=1.0,
        midpoint=midpoint,
        steepness=steepness,
        evidence_severity_source="paper",
        severity_mode="full_double_count",
    )
    evals: list[CaseEvaluation] = []
    for prep in prepared_cases:
        res = run_soft_care_from_prepared(
            prep,
            profile,
            params,
            custom_trace_labels=prep.dataset_labels_by_trace,
            tie_tolerance=DEFAULT_TIE_TOLERANCE,
        )
        evals.append(evaluate_case(prep.summary, res.ranked_services))
    return _extract_slice_metrics(summarize_evaluations(evals))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part 6 5-seed Soft-CARE tuning on 60 tuning cases.")
    parser.add_argument("--protocol-path", type=Path, default=Path("configs/part6_tuning_protocol.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--uninjection-dir", type=Path, default=Path("data/raw/A/uninjection"))
    parser.add_argument("--output-path", type=Path, default=Path("results/part6_tuning_results.json"))
    args = parser.parse_args()

    protocol = json.loads(args.protocol_path.read_text(encoding="utf-8"))
    split = load_dataset_split(Path(protocol["split_path"]))
    eval_ids = {entry.case_id for entry in split.evaluation}

    noise_levels: list[float] = [float(x) for x in protocol["noise_levels"]]
    seeds: list[int] = [int(s) for s in protocol["seeds"]]
    authors_profile = get_profile("authors")
    paper_profile = get_profile("paper")
    history_caches = load_or_build_all_history_caches(args.uninjection_dir, args.cache_dir)

    t_start = time.perf_counter()
    prepared_cases: list[PreparedSoftCareCase] = []
    for entry in split.tuning:
        assert entry.case_id not in eval_ids
        loaded = load_fault_case(entry.relative_path, entry.category)
        hist = history_caches[infer_layout_for_metrics(loaded.summary.metrics)]
        prepared_cases.append(
            prepare_soft_care_case(
                loaded,
                hist,
                ranking_profiles=(authors_profile, paper_profile),
                evidence_sources=("paper", "authors"),
            )
        )
    assert len(prepared_cases) == 60
    print(f"Prepared Stage 1 for {len(prepared_cases)} tuning cases in {time.perf_counter() - t_start:.2f}s")

    # Pre-generate identical flips per (noise_rate, seed, case_id) shared across all methods.
    flipped_cache: dict[tuple[float, int, str], dict[str, int]] = {}
    for noise_rate in noise_levels:
        active_seeds = [seeds[0]] if noise_rate == 0.0 else seeds
        for seed in active_seeds:
            for prep in prepared_cases:
                flipped_cache[(noise_rate, seed, prep.summary.case_id)] = flip_trace_labels(
                    prep.dataset_labels_by_trace, noise_rate, seed, prep.summary.case_id
                )

    plain_sbfl = _evaluate_plain_sbfl_on_tuning(prepared_cases, noise_levels, seeds, flipped_cache)
    care_baseline = _evaluate_prepared_config(
        prepared_cases,
        "authors",
        SoftCareParams(blend=0.0, midpoint=2.5, steepness=1.0, evidence_severity_source="paper"),
        noise_levels,
        seeds,
        flipped_cache,
    )
    print(
        f"[Plain SBFL] mean worst R@1={plain_sbfl['overall_mean']['single_worst_r1']:.4f}, "
        f"MAR={plain_sbfl['overall_mean']['single_worst_mar']:.3f}"
    )
    print(
        f"[CARE blend=0] mean worst R@1={care_baseline['overall_mean']['single_worst_r1']:.4f}, "
        f"MAR={care_baseline['overall_mean']['single_worst_mar']:.3f}"
    )

    grid = protocol["blended_grid"]
    blended_results: list[dict[str, Any]] = []
    combos = list(product(grid["blend"], grid["midpoint"], grid["steepness"]))
    for idx, (blend, midpoint, steepness) in enumerate(combos, start=1):
        params = SoftCareParams(
            blend=float(blend),
            midpoint=float(midpoint),
            steepness=float(steepness),
            evidence_severity_source="paper",
            severity_mode="full_double_count",
        )
        res = _evaluate_prepared_config(
            prepared_cases, "authors", params, noise_levels, seeds, flipped_cache
        )
        om = res["overall_mean"]
        blended_results.append(
            {
                "blend": float(blend),
                "midpoint": float(midpoint),
                "steepness": float(steepness),
                "overall_mean": om,
                "by_noise": res["by_noise"],
            }
        )
        print(
            f"[{idx:02d}/{len(combos)}] blend={blend:.2f} mid={midpoint:.1f} steep={steepness:.1f} -> "
            f"mean_R@1={om['single_worst_r1']:.4f} R@5={om['single_worst_r5']:.4f} MAR={om['single_worst_mar']:.3f}"
        )

    # Selection metric: highest mean worst-case R@1 across noise levels, ties broken by lowest MAR.
    ranked_blended = sorted(
        blended_results,
        key=lambda row: (
            -row["overall_mean"]["single_worst_r1"],
            row["overall_mean"]["single_worst_mar"],
        ),
    )
    chosen = ranked_blended[0]

    # Separate "severity only" evaluation (blend = 1.0 ignores detector_label completely).
    sev_grid = protocol["severity_only_grid"]
    severity_only_results: list[dict[str, Any]] = []
    for midpoint, steepness in product(sev_grid["midpoint"], sev_grid["steepness"]):
        metrics = _evaluate_severity_only_once(
            prepared_cases, "authors", float(midpoint), float(steepness)
        )
        severity_only_results.append(
            {"blend": 1.0, "midpoint": float(midpoint), "steepness": float(steepness), "metrics": metrics}
        )
    ranked_sev_only = sorted(
        severity_only_results,
        key=lambda row: (-row["metrics"]["single_worst_r1"], row["metrics"]["single_worst_mar"]),
    )
    best_sev_only = ranked_sev_only[0]
    severity_only_wins_overall = (
        best_sev_only["metrics"]["single_worst_r1"],
        -best_sev_only["metrics"]["single_worst_mar"],
    ) > (
        chosen["overall_mean"]["single_worst_r1"],
        -chosen["overall_mean"]["single_worst_mar"],
    )

    # Separate ablations at the chosen blended config (never used to alter chosen settings).
    ablation_specs = (
        (
            "ablation_severity_once",
            "authors",
            SoftCareParams(
                blend=chosen["blend"],
                midpoint=chosen["midpoint"],
                steepness=chosen["steepness"],
                evidence_severity_source="paper",
                severity_mode="severity_once",
            ),
        ),
        (
            "ablation_authors_evidence",
            "authors",
            SoftCareParams(
                blend=chosen["blend"],
                midpoint=chosen["midpoint"],
                steepness=chosen["steepness"],
                evidence_severity_source="authors",
                severity_mode="full_double_count",
            ),
        ),
        (
            "ablation_paper_ranking",
            "paper",
            SoftCareParams(
                blend=chosen["blend"],
                midpoint=chosen["midpoint"],
                steepness=chosen["steepness"],
                evidence_severity_source="paper",
                severity_mode="full_double_count",
            ),
        ),
    )
    ablations: dict[str, Any] = {}
    for ab_name, prof_name, ab_params in ablation_specs:
        ablations[ab_name] = _evaluate_prepared_config(
            prepared_cases, prof_name, ab_params, noise_levels, seeds, flipped_cache
        )

    peak_mb = _get_peak_memory_mb()
    total_seconds = time.perf_counter() - t_start

    payload = {
        "metadata": {
            "partition": "tuning_only (60 cases; 140 held-out cases untouched)",
            "seeds": seeds,
            "noise_levels": noise_levels,
            "total_seconds": round(total_seconds, 2),
            "peak_memory_mb": round(peak_mb, 2),
        },
        "baselines": {
            "plain_sbfl": plain_sbfl,
            "care_blend_0": care_baseline,
        },
        "chosen_blended_soft_care": chosen,
        "all_blended_grid_ranked": ranked_blended,
        "severity_only_blend_1_separate": {
            "best": best_sev_only,
            "all_configs": ranked_sev_only,
            "beats_chosen_blended": severity_only_wins_overall,
        },
        "ablations_at_chosen_settings": ablations,
    }
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== Part 6 Tuning Summary (60 tuning cases, 5 seeds) ===")
    print(
        f"Chosen Blended Soft-CARE: blend={chosen['blend']}, midpoint={chosen['midpoint']}, "
        f"steepness={chosen['steepness']} | mean worst R@1={chosen['overall_mean']['single_worst_r1']:.4f}, "
        f"MAR={chosen['overall_mean']['single_worst_mar']:.3f}"
    )
    print(
        f"Best Severity-Only (blend=1.0): midpoint={best_sev_only['midpoint']}, "
        f"steepness={best_sev_only['steepness']} | R@1={best_sev_only['metrics']['single_worst_r1']:.4f}, "
        f"MAR={best_sev_only['metrics']['single_worst_mar']:.3f} | beats_blended={severity_only_wins_overall}"
    )
    for ab_name, ab_res in ablations.items():
        om = ab_res["overall_mean"]
        print(
            f"Ablation {ab_name:26s}: mean worst R@1={om['single_worst_r1']:.4f}, "
            f"R@5={om['single_worst_r5']:.4f}, MAR={om['single_worst_mar']:.3f}"
        )
    print(f"Saved results to: {args.output_path} (elapsed={total_seconds:.2f}s, peak_wset={peak_mb:.2f} MB)")


if __name__ == "__main__":
    main()
