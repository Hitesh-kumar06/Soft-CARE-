"""Post-hoc held-out evaluation under the paper ranking profile (140 evaluation cases)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
from typing import Any

import psutil

from care_rca.config import get_profile
from care_rca.data_loader import load_fault_case
from care_rca.evaluation import evaluate_case
from care_rca.heldout_eval import (
    _average_metric_dicts,
    _compute_single_root_case_vectors,
    _summarize_double_root,
    _summarize_subset_metrics,
    extract_fault_type,
)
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
from care_rca.statistics import (
    apply_holm_bonferroni,
    compute_paired_bootstrap_ci,
    summarize_paired_comparison,
)

ALL_METHODS: tuple[str, ...] = ("plain_sbfl", "care_blend_0", "soft_care_frozen", "severity_only")
CARE_LIKE_METHODS: tuple[str, ...] = ("care_blend_0", "soft_care_frozen")
FAULT_TYPES: tuple[str, ...] = ("delay", "abort", "cpu")
CATEGORIES: tuple[str, ...] = ("api", "container", "microservice")

_WORKER_STATE: dict[str, Any] = {}


def _get_peak_memory_mb() -> float:
    """Return peak working set memory in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def build_posthoc_paper_slices(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    """Build 58 checkpoint slice specs covering Plain SBFL, CARE, Soft-CARE, and Severity only."""
    cfg = protocol["paper_profile_config"]
    noise_levels = [float(nr) for nr in protocol["noise_levels"]]
    seeds = [int(s) for s in protocol["seeds"]]
    detectors = [str(d) for d in protocol["real_detector_conditions"]]

    specs: list[dict[str, Any]] = [
        {
            "slice_id": "severity_only__constant",
            "group": "severity_only",
            "method_id": "severity_only",
            "noise_rate": None,
            "seed": None,
            "detector_name": None,
            "blend": 1.0,
            "midpoint": float(cfg["midpoint"]),
            "steepness": float(cfg["steepness"]),
            "ranking_profile": cfg["ranking_profile"],
            "evidence_source": cfg["evidence_severity_source"],
            "severity_mode": cfg["severity_mode"],
        },
        {
            "slice_id": "plain_sbfl__all_conditions",
            "group": "plain_sbfl_bundle",
            "method_id": "plain_sbfl",
            "noise_rate": None,
            "seed": None,
            "detector_name": None,
            "blend": None,
            "midpoint": float(cfg["midpoint"]),
            "steepness": float(cfg["steepness"]),
            "ranking_profile": cfg["ranking_profile"],
            "evidence_source": cfg["evidence_severity_source"],
            "severity_mode": cfg["severity_mode"],
        },
    ]

    for method_id in CARE_LIKE_METHODS:
        blend = 0.0 if method_id == "care_blend_0" else float(cfg["blend"])
        for noise_rate in noise_levels:
            active_seeds = [seeds[0]] if noise_rate == 0.0 else seeds
            for seed in active_seeds:
                specs.append(
                    {
                        "slice_id": f"{method_id}__n{noise_rate:.2f}__s{seed}",
                        "group": "noisy",
                        "method_id": method_id,
                        "noise_rate": noise_rate,
                        "seed": seed,
                        "detector_name": None,
                        "blend": blend,
                        "midpoint": float(cfg["midpoint"]),
                        "steepness": float(cfg["steepness"]),
                        "ranking_profile": cfg["ranking_profile"],
                        "evidence_source": cfg["evidence_severity_source"],
                        "severity_mode": cfg["severity_mode"],
                    }
                )
        for detector_name in detectors:
            specs.append(
                {
                    "slice_id": f"real_{detector_name}__{method_id}",
                    "group": "real_detector",
                    "method_id": method_id,
                    "noise_rate": None,
                    "seed": None,
                    "detector_name": detector_name,
                    "blend": blend,
                    "midpoint": float(cfg["midpoint"]),
                    "steepness": float(cfg["steepness"]),
                    "ranking_profile": cfg["ranking_profile"],
                    "evidence_source": cfg["evidence_severity_source"],
                    "severity_mode": cfg["severity_mode"],
                }
            )
    return specs


def _load_evaluation_state(
    protocol_path: Path,
    uninjection_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    """Load and prepare the 140 evaluation cases once per worker process."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    split = load_dataset_split(Path(protocol["split_path"]))
    tuning_ids = {entry.case_id for entry in split.tuning}
    if len(split.evaluation) != int(protocol["held_out_case_count"]):
        raise ValueError(
            f"Expected {protocol['held_out_case_count']} evaluation cases, got {len(split.evaluation)}"
        )

    paper_profile = get_profile("paper")
    lat_http_profile = get_profile("diagnostic_lat_http")
    history_caches = load_or_build_all_history_caches(uninjection_dir, cache_dir)

    prepared_cases: list[PreparedSoftCareCase] = []
    fault_types_by_case: dict[str, str] = {}
    for entry in sorted(split.evaluation, key=lambda item: item.case_id):
        if entry.case_id in tuning_ids:
            raise AssertionError(f"Tuning case leaked into evaluation loader: {entry.case_id}")
        loaded = load_fault_case(entry.relative_path, entry.category)
        hist = history_caches[infer_layout_for_metrics(loaded.summary.metrics)]
        prepared_cases.append(
            prepare_soft_care_case(
                loaded,
                hist,
                ranking_profiles=(paper_profile, lat_http_profile),
                evidence_sources=("paper",),
            )
        )
        fault_types_by_case[entry.case_id] = extract_fault_type(entry.case_id)

    noise_levels = [float(nr) for nr in protocol["noise_levels"]]
    seeds = [int(seed) for seed in protocol["seeds"]]
    flipped_cache: dict[tuple[float, int, str], dict[str, int]] = {}
    for noise_rate in noise_levels:
        active_seeds = [seeds[0]] if noise_rate == 0.0 else seeds
        for seed in active_seeds:
            for prep in prepared_cases:
                flipped_cache[(noise_rate, seed, prep.summary.case_id)] = flip_trace_labels(
                    prep.dataset_labels_by_trace, noise_rate, seed, prep.summary.case_id
                )

    return {
        "protocol": protocol,
        "prepared_cases": prepared_cases,
        "fault_types_by_case": fault_types_by_case,
        "flipped_cache": flipped_cache,
    }


def _init_worker(protocol_path: str, uninjection_dir: str, cache_dir: str) -> None:
    """Initialize process-local state inside a worker process."""
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        _load_evaluation_state(Path(protocol_path), Path(uninjection_dir), Path(cache_dir))
    )


def _eval_case_row(
    prep: PreparedSoftCareCase,
    ranked_services: list[Any],
    fault_types: dict[str, str],
) -> dict[str, Any]:
    """Evaluate one case and return compact rank record."""
    ev = evaluate_case(prep.summary, ranked_services)
    return {
        "case_id": ev.case_id,
        "category": ev.category,
        "fault_type": fault_types[ev.case_id],
        "is_double_root": ev.is_double_root,
        "worst_ranks": [m.worst_case_rank for m in ev.root_cause_matches],
        "dense_ranks": [m.dense_rank for m in ev.root_cause_matches],
        "tied_counts": [m.tied_service_count for m in ev.root_cause_matches],
    }


def _compute_detector_quality_stats(state: dict[str, Any]) -> dict[str, Any]:
    """Compute Stage 1 detector precision, recall, flagged rate, and all-flagged cases."""
    prepared_cases: list[PreparedSoftCareCase] = state["prepared_cases"]
    stats_by_detector: dict[str, Any] = {}
    for det_name in state["protocol"]["real_detector_conditions"]:
        tp = fp = fn = total_traces = flagged_traces = 0
        fallback_inv = total_inv = all_flagged_cases = 0
        for prep in prepared_cases:
            det_labels = prep.detector_labels_by_profile[det_name]
            true_labels = prep.dataset_labels_by_trace
            case_flagged = 0
            for tid, true_lbl in true_labels.items():
                pred_lbl = det_labels.get(tid, 0)
                total_traces += 1
                flagged_traces += pred_lbl
                case_flagged += pred_lbl
                if pred_lbl == 1 and true_lbl == 1:
                    tp += 1
                elif pred_lbl == 1 and true_lbl == 0:
                    fp += 1
                elif pred_lbl == 0 and true_lbl == 1:
                    fn += 1
            if true_labels and case_flagged == len(true_labels):
                all_flagged_cases += 1
            ann = prep.annotated_by_profile[det_name]
            total_inv += len(ann)
            fallback_inv += int(ann["used_history_fallback"].sum())

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        stats_by_detector[det_name] = {
            "precision": precision,
            "recall": recall,
            "flagged_fraction": flagged_traces / total_traces if total_traces else 0.0,
            "fallback_fraction": fallback_inv / total_inv if total_inv else 0.0,
            "all_flagged_cases": all_flagged_cases,
            "total_traces": total_traces,
        }
    return stats_by_detector


def _evaluate_slice_with_state(
    state: dict[str, Any],
    slice_spec: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one protocol slice on all 140 evaluation cases."""
    t0 = time.perf_counter()
    prepared_cases: list[PreparedSoftCareCase] = state["prepared_cases"]
    fault_types: dict[str, str] = state["fault_types_by_case"]
    flipped_cache: dict[tuple[float, int, str], dict[str, int]] = state["flipped_cache"]
    protocol = state["protocol"]

    group = slice_spec["group"]
    if group == "plain_sbfl_bundle":
        noise_levels = [float(nr) for nr in protocol["noise_levels"]]
        seeds = [int(seed) for seed in protocol["seeds"]]
        detectors = [str(d) for d in protocol["real_detector_conditions"]]
        sub_slices: dict[str, list[dict[str, Any]]] = {}

        for nr in noise_levels:
            active_seeds = [seeds[0]] if nr == 0.0 else seeds
            for seed in active_seeds:
                key = f"plain_sbfl__n{nr:.2f}__s{seed}"
                rows: list[dict[str, Any]] = []
                for prep in prepared_cases:
                    labels = flipped_cache[(nr, seed, prep.summary.case_id)]
                    abnormal_ids = {tid for tid, lbl in labels.items() if lbl == 1}
                    ann = prep.annotated_by_profile["paper"]
                    ranked = rank_services(compute_trace_spectrum(ann, abnormal_ids), DEFAULT_TIE_TOLERANCE)
                    rows.append(_eval_case_row(prep, ranked, fault_types))
                sub_slices[key] = rows

        for det_name in detectors:
            key = f"real_{det_name}__plain_sbfl"
            rows = []
            for prep in prepared_cases:
                labels = prep.detector_labels_by_profile[det_name]
                abnormal_ids = {tid for tid, lbl in labels.items() if lbl == 1}
                ann = prep.annotated_by_profile["paper"]
                ranked = rank_services(compute_trace_spectrum(ann, abnormal_ids), DEFAULT_TIE_TOLERANCE)
                rows.append(_eval_case_row(prep, ranked, fault_types))
            sub_slices[key] = rows

        elapsed = time.perf_counter() - t0
        return {
            **slice_spec,
            "sub_slices": sub_slices,
            "elapsed_seconds": round(elapsed, 2),
            "worker_peak_memory_mb": round(_get_peak_memory_mb(), 2),
        }

    profile = get_profile(str(slice_spec["ranking_profile"]))
    params = SoftCareParams(
        blend=float(slice_spec["blend"]),
        midpoint=float(slice_spec["midpoint"]),
        steepness=float(slice_spec["steepness"]),
        evidence_severity_source=slice_spec["evidence_source"],
        severity_mode=slice_spec["severity_mode"],
    )

    case_rows: list[dict[str, Any]] = []
    for prep in prepared_cases:
        cid = prep.summary.case_id
        if group == "noisy":
            labels = flipped_cache[(float(slice_spec["noise_rate"]), int(slice_spec["seed"]), cid)]
        elif group == "severity_only":
            labels = prep.dataset_labels_by_trace
        elif group == "real_detector":
            labels = prep.detector_labels_by_profile[str(slice_spec["detector_name"])]
        else:
            raise ValueError(f"Unsupported slice group: {group}")

        res = run_soft_care_from_prepared(
            prep,
            profile,
            params,
            custom_trace_labels=labels,
            tie_tolerance=DEFAULT_TIE_TOLERANCE,
        )
        case_rows.append(_eval_case_row(prep, res.ranked_services, fault_types))

    elapsed = time.perf_counter() - t0
    return {
        **slice_spec,
        "cases": case_rows,
        "elapsed_seconds": round(elapsed, 2),
        "worker_peak_memory_mb": round(_get_peak_memory_mb(), 2),
    }


def _worker_evaluate_slice(slice_spec: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint running one slice against preloaded state."""
    return _evaluate_slice_with_state(_WORKER_STATE, slice_spec)


def _save_atomic_json(target: Path, payload: dict[str, Any]) -> None:
    """Persist JSON atomically via temporary file replacement."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(target)


def _load_slice_checkpoints(checkpoint_dir: Path) -> dict[str, dict[str, Any]]:
    """Load saved per-slice checkpoints, expanding Plain SBFL bundle sub-slices."""
    loaded: dict[str, dict[str, Any]] = {}
    if not checkpoint_dir.is_dir():
        return loaded
    for path in sorted(checkpoint_dir.glob("*.json")):
        if path.name == "detector_stats.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        slice_id = str(payload["slice_id"])
        loaded[slice_id] = payload
        if "sub_slices" in payload:
            for sub_id, sub_rows in payload["sub_slices"].items():
                loaded[sub_id] = {"slice_id": sub_id, "cases": sub_rows}
    return loaded


def aggregate_posthoc_paper_results(
    protocol: dict[str, Any],
    slices_by_id: dict[str, dict[str, Any]],
    detector_stats: dict[str, Any],
    authors_results: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate paper-profile held-out results and build authors-vs-paper side-by-side summary."""
    noise_levels = [float(nr) for nr in protocol["noise_levels"]]
    seeds = [int(s) for s in protocol["seeds"]]
    stats_cfg = protocol["statistics"]
    boot_n = int(stats_cfg["bootstrap_resamples"])
    perm_n = int(stats_cfg["permutation_resamples"])
    boot_seed = int(stats_cfg["bootstrap_seed"])
    perm_seed = int(stats_cfg["permutation_seed"])

    sev_only_by_case = {row["case_id"]: row for row in slices_by_id["severity_only__constant"]["cases"]}
    indexed: dict[tuple[str, float], list[dict[str, dict[str, Any]]]] = {}
    for nr in noise_levels:
        for mid in ALL_METHODS:
            if mid == "severity_only":
                indexed[(mid, nr)] = [sev_only_by_case for _ in seeds]
                continue
            active_seeds = [seeds[0]] if nr == 0.0 else seeds
            seed_maps = [
                {row["case_id"]: row for row in slices_by_id[f"{mid}__n{nr:.2f}__s{seed}"]["cases"]}
                for seed in active_seeds
            ]
            indexed[(mid, nr)] = [seed_maps[0] for _ in seeds] if nr == 0.0 else seed_maps

    sample_cases = list(indexed[("soft_care_frozen", noise_levels[0])][0].values())
    single_root_rows = sorted(
        (row for row in sample_cases if not row["is_double_root"]),
        key=lambda row: row["case_id"],
    )
    single_root_ids = [row["case_id"] for row in single_root_rows]
    double_root_ids = sorted(row["case_id"] for row in sample_cases if row["is_double_root"])

    unobservable_set = set(protocol["unobservable_single_root_cases"])
    for key_pair, seed_maps in indexed.items():
        for smap in seed_maps:
            for cid in single_root_ids:
                rank_val = smap[cid]["worst_ranks"][0]
                if cid in unobservable_set:
                    if rank_val is not None:
                        raise AssertionError(
                            f"Expected unobservable {cid} to remain unranked, got {rank_val} in {key_pair}"
                        )
                elif rank_val is None:
                    raise AssertionError(f"Observable case {cid} became unranked in {key_pair}")

    observable_ids = [cid for cid in single_root_ids if cid not in unobservable_set]

    case_vectors: dict[tuple[str, float], dict[str, list[float]]] = {}
    main_by_noise: dict[str, dict[str, Any]] = {}
    for nr in noise_levels:
        nr_key = f"{nr:.2f}"
        main_by_noise[nr_key] = {}
        for mid in ALL_METHODS:
            vecs = _compute_single_root_case_vectors(
                indexed[(mid, nr)], single_root_ids, observable_ids
            )
            case_vectors[(mid, nr)] = vecs
            main_by_noise[nr_key][mid] = {
                metric: compute_paired_bootstrap_ci(
                    vecs[metric],
                    num_resamples=boot_n,
                    confidence_level=0.95,
                    seed=boot_seed,
                )
                for metric in ("r1", "r3", "r5", "mar")
            }

    main_overall: dict[str, Any] = {}
    overall_vectors: dict[tuple[str, str], list[float]] = {}
    for mid in ALL_METHODS:
        main_overall[mid] = {}
        for metric in ("r1", "r3", "r5", "mar"):
            case_count = len(single_root_ids) if metric != "mar" else len(observable_ids)
            averaged_per_case = [
                sum(case_vectors[(mid, nr)][metric][idx] for nr in noise_levels) / len(noise_levels)
                for idx in range(case_count)
            ]
            overall_vectors[(mid, metric)] = averaged_per_case
            main_overall[mid][metric] = compute_paired_bootstrap_ci(
                averaged_per_case,
                num_resamples=boot_n,
                confidence_level=0.95,
                seed=boot_seed,
            )

    paired_tests_by_metric: dict[str, Any] = {}
    vs_severity_only_by_metric: dict[str, Any] = {}
    overall_paired_by_metric: dict[str, Any] = {}
    for metric in ("r1", "r3", "r5", "mar"):
        family_entries: list[dict[str, Any]] = []
        raw_p_values: list[float] = []
        sev_entries: list[dict[str, Any]] = []
        for nr in noise_levels:
            nr_key = f"{nr:.2f}"
            soft_vec = case_vectors[("soft_care_frozen", nr)][metric]
            for baseline_id in ("care_blend_0", "plain_sbfl"):
                base_vec = case_vectors[(baseline_id, nr)][metric]
                comp = summarize_paired_comparison(
                    soft_vec,
                    base_vec,
                    bootstrap_resamples=boot_n,
                    permutation_resamples=perm_n,
                    seed=perm_seed,
                )
                comp["noise_rate"] = nr_key
                comp["baseline"] = baseline_id
                family_entries.append(comp)
                raw_p_values.append(comp["p_value"])

            sev_comp = summarize_paired_comparison(
                soft_vec,
                case_vectors[("severity_only", nr)][metric],
                bootstrap_resamples=boot_n,
                permutation_resamples=perm_n,
                seed=perm_seed,
            )
            sev_comp["noise_rate"] = nr_key
            sev_comp["baseline"] = "severity_only"
            sev_entries.append(sev_comp)

        holm_p_values = apply_holm_bonferroni(raw_p_values)
        for entry, holm_p in zip(family_entries, holm_p_values):
            entry["holm_p_value"] = holm_p
        paired_tests_by_metric[metric] = family_entries
        vs_severity_only_by_metric[metric] = sev_entries

        overall_paired_by_metric[metric] = {
            baseline_id: summarize_paired_comparison(
                overall_vectors[("soft_care_frozen", metric)],
                overall_vectors[(baseline_id, metric)],
                bootstrap_resamples=boot_n,
                permutation_resamples=perm_n,
                seed=perm_seed,
            )
            for baseline_id in ("care_blend_0", "plain_sbfl", "severity_only")
        }

    # Subgroups (fault type & category): average across the 6 noise rates.
    by_fault_type: dict[str, Any] = {}
    for ft in FAULT_TYPES:
        ft_ids = [r["case_id"] for r in single_root_rows if r["fault_type"] == ft]
        ft_obs = [cid for cid in ft_ids if cid not in unobservable_set]
        per_noise = {
            f"{nr:.2f}": {
                mid: _summarize_subset_metrics(indexed[(mid, nr)], ft_ids, ft_obs)
                for mid in ALL_METHODS
            }
            for nr in noise_levels
        }
        avg_over_noise = {
            mid: _average_metric_dicts(
                [per_noise[f"{nr:.2f}"][mid] for nr in noise_levels],
                ("r1", "r3", "r5", "mar"),
            )
            for mid in ALL_METHODS
        }
        by_fault_type[ft] = {"overall_avg": avg_over_noise, "by_noise": per_noise}

    by_category: dict[str, Any] = {}
    for cat in CATEGORIES:
        cat_ids = [r["case_id"] for r in single_root_rows if r["category"] == cat]
        cat_obs = [cid for cid in cat_ids if cid not in unobservable_set]
        per_noise = {
            f"{nr:.2f}": {
                mid: _summarize_subset_metrics(indexed[(mid, nr)], cat_ids, cat_obs)
                for mid in ALL_METHODS
            }
            for nr in noise_levels
        }
        avg_over_noise = {
            mid: _average_metric_dicts(
                [per_noise[f"{nr:.2f}"][mid] for nr in noise_levels],
                ("r1", "r3", "r5", "mar"),
            )
            for mid in ALL_METHODS
        }
        by_category[cat] = {"overall_avg": avg_over_noise, "by_noise": per_noise}

    double_root_by_noise = {
        f"{nr:.2f}": {
            mid: _summarize_double_root(indexed[(mid, nr)], double_root_ids)
            for mid in ALL_METHODS
        }
        for nr in noise_levels
    }
    double_root_overall = {
        mid: _average_metric_dicts(
            [double_root_by_noise[f"{nr:.2f}"][mid] for nr in noise_levels],
            ("r1", "r3", "r5", "fr2", "fr3", "fr5", "mar"),
        )
        for mid in ALL_METHODS
    }

    real_detector_summary: dict[str, Any] = {}
    for det_name in protocol["real_detector_conditions"]:
        methods_out: dict[str, Any] = {}
        for mid in ALL_METHODS:
            if mid == "severity_only":
                smap = sev_only_by_case
            else:
                slice_key = f"real_{det_name}__{mid}"
                smap = {row["case_id"]: row for row in slices_by_id[slice_key]["cases"]}
            sr_obs = [cid for cid in observable_ids if smap[cid]["worst_ranks"][0] is not None]
            methods_out[mid] = {
                "single_root": _summarize_subset_metrics([smap], single_root_ids, sr_obs),
                "double_root": _summarize_double_root([smap], double_root_ids),
            }
        real_detector_summary[det_name] = {
            "detector_stats": detector_stats.get(det_name, {}),
            "methods": methods_out,
        }

    side_by_side: list[dict[str, Any]] = []
    if authors_results is not None:
        a_noise = authors_results["single_root_main"]["by_noise"]
        a_overall = authors_results["single_root_main"]["overall_average"]
        a_dr_noise = authors_results["double_root"]["by_noise"]
        a_dr_overall = authors_results["double_root"]["overall_average"]
        a_real_paper = authors_results["real_detector"]["results"]["paper"]

        for nr in noise_levels:
            nk = f"{nr:.2f}"
            side_by_side.append(
                {
                    "condition": f"{int(round(nr * 100))}% noise",
                    "authors_care_r1": a_noise[nk]["care_blend_0"]["r1"]["mean"],
                    "paper_care_r1": main_by_noise[nk]["care_blend_0"]["r1"]["mean"],
                    "authors_soft_r1": a_noise[nk]["soft_care_frozen"]["r1"]["mean"],
                    "paper_soft_r1": main_by_noise[nk]["soft_care_frozen"]["r1"]["mean"],
                    "authors_sev_r1": a_noise[nk]["severity_only"]["r1"]["mean"],
                    "paper_sev_r1": main_by_noise[nk]["severity_only"]["r1"]["mean"],
                    "authors_care_mar": a_noise[nk]["care_blend_0"]["mar"]["mean"],
                    "paper_care_mar": main_by_noise[nk]["care_blend_0"]["mar"]["mean"],
                    "authors_soft_mar": a_noise[nk]["soft_care_frozen"]["mar"]["mean"],
                    "paper_soft_mar": main_by_noise[nk]["soft_care_frozen"]["mar"]["mean"],
                    "authors_sev_mar": a_noise[nk]["severity_only"]["mar"]["mean"],
                    "paper_sev_mar": main_by_noise[nk]["severity_only"]["mar"]["mean"],
                }
            )
        side_by_side.append(
            {
                "condition": "Avg (6 noise)",
                "authors_care_r1": a_overall["care_blend_0"]["r1"]["mean"],
                "paper_care_r1": main_overall["care_blend_0"]["r1"]["mean"],
                "authors_soft_r1": a_overall["soft_care_frozen"]["r1"]["mean"],
                "paper_soft_r1": main_overall["soft_care_frozen"]["r1"]["mean"],
                "authors_sev_r1": a_overall["severity_only"]["r1"]["mean"],
                "paper_sev_r1": main_overall["severity_only"]["r1"]["mean"],
                "authors_care_mar": a_overall["care_blend_0"]["mar"]["mean"],
                "paper_care_mar": main_overall["care_blend_0"]["mar"]["mean"],
                "authors_soft_mar": a_overall["soft_care_frozen"]["mar"]["mean"],
                "paper_soft_mar": main_overall["soft_care_frozen"]["mar"]["mean"],
                "authors_sev_mar": a_overall["severity_only"]["mar"]["mean"],
                "paper_sev_mar": main_overall["severity_only"]["mar"]["mean"],
            }
        )
        side_by_side.append(
            {
                "condition": "Real paper (SR)",
                "authors_care_r1": a_real_paper["care_blend_0"]["single_root"]["r1"],
                "paper_care_r1": real_detector_summary["paper"]["methods"]["care_blend_0"]["single_root"]["r1"],
                "authors_soft_r1": a_real_paper["soft_care_frozen"]["single_root"]["r1"],
                "paper_soft_r1": real_detector_summary["paper"]["methods"]["soft_care_frozen"]["single_root"]["r1"],
                "authors_sev_r1": a_overall["severity_only"]["r1"]["mean"],
                "paper_sev_r1": main_overall["severity_only"]["r1"]["mean"],
                "authors_care_mar": a_real_paper["care_blend_0"]["single_root"]["mar"],
                "paper_care_mar": real_detector_summary["paper"]["methods"]["care_blend_0"]["single_root"]["mar"],
                "authors_soft_mar": a_real_paper["soft_care_frozen"]["single_root"]["mar"],
                "paper_soft_mar": real_detector_summary["paper"]["methods"]["soft_care_frozen"]["single_root"]["mar"],
                "authors_sev_mar": a_overall["severity_only"]["mar"]["mean"],
                "paper_sev_mar": main_overall["severity_only"]["mar"]["mean"],
            }
        )
        side_by_side.append(
            {
                "condition": "Double-root Avg (8 cases, Any R@1)",
                "authors_care_r1": a_dr_overall["care_blend_0"]["r1"],
                "paper_care_r1": double_root_overall["care_blend_0"]["r1"],
                "authors_soft_r1": a_dr_overall["soft_care_frozen"]["r1"],
                "paper_soft_r1": double_root_overall["soft_care_frozen"]["r1"],
                "authors_sev_r1": a_dr_overall["severity_only"]["r1"],
                "paper_sev_r1": double_root_overall["severity_only"]["r1"],
                "authors_care_mar": a_dr_overall["care_blend_0"]["mar"],
                "paper_care_mar": double_root_overall["care_blend_0"]["mar"],
                "authors_soft_mar": a_dr_overall["soft_care_frozen"]["mar"],
                "paper_soft_mar": double_root_overall["soft_care_frozen"]["mar"],
                "authors_sev_mar": a_dr_overall["severity_only"]["mar"],
                "paper_sev_mar": double_root_overall["severity_only"]["mar"],
                "authors_dr_0pct_r1": a_dr_noise["0.00"]["care_blend_0"]["r1"],
                "paper_dr_0pct_r1": double_root_by_noise["0.00"]["care_blend_0"]["r1"],
            }
        )

    return {
        "protocol": protocol,
        "counts": {
            "total_heldout": len(single_root_ids) + len(double_root_ids),
            "single_root": len(single_root_ids),
            "observable_single_root": len(observable_ids),
            "double_root": len(double_root_ids),
        },
        "single_root_main": {
            "by_noise": main_by_noise,
            "overall_avg": main_overall,
            "paired_tests_by_metric": paired_tests_by_metric,
            "vs_severity_only_by_metric": vs_severity_only_by_metric,
            "overall_paired_by_metric": overall_paired_by_metric,
        },
        "by_fault_type": by_fault_type,
        "by_category": by_category,
        "double_root": {
            "by_noise": double_root_by_noise,
            "overall_avg": double_root_overall,
        },
        "real_detector": real_detector_summary,
        "authors_vs_paper_side_by_side": side_by_side,
    }


def format_posthoc_paper_markdown(summary: dict[str, Any]) -> str:
    """Format complete Markdown tables for the post-hoc paper-profile held-out run."""
    lines: list[str] = [
        "# Post-Hoc Paper-Profile Held-Out Results (`140` Previously Seen Cases)",
        "",
        "> **POST-HOC AND EXPLORATORY ONLY:** All `140` cases were previously seen in Parts 3–4, Part 6 v1, Part 8, and `posthoc_lat_http`. Frozen `authors`-profile Soft-CARE v1 (`results/part6_heldout_results.json`) remains the primary project result. The `paper` profile is used as currently implemented, before the archived Stage 1 comparison (`NewLabeld_alpha_final`); results may change after that comparison and would then be rerun.",
        "",
        "## 1. Single-Root (`132` Cases; `MAR` on `131` Observable) — `paper` Ranking Profile",
        "",
        "| Condition | Plain SBFL `R@1 / R@3 / R@5 / MAR` | CARE (`b=0`) `R@1 / R@3 / R@5 / MAR` | Soft-CARE (`b=0.25`) `R@1 / R@3 / R@5 / MAR` | Severity only (`b=1`) `R@1 / R@3 / R@5 / MAR` |",
        "| --- | --- | --- | --- | --- |",
    ]
    sr_noise = summary["single_root_main"]["by_noise"]
    for nk, methods in sr_noise.items():
        cells = []
        for mid in ALL_METHODS:
            m = methods[mid]
            cells.append(
                f"{m['r1']['mean']:.4f} / {m['r3']['mean']:.4f} / {m['r5']['mean']:.4f} / {m['mar']['mean']:.3f}"
            )
        lines.append(f"| `{float(nk)*100:.0f}% noise` | " + " | ".join(cells) + " |")

    ov = summary["single_root_main"]["overall_avg"]
    ov_cells = [
        f"{ov[mid]['r1']['mean']:.4f} / {ov[mid]['r3']['mean']:.4f} / {ov[mid]['r5']['mean']:.4f} / {ov[mid]['mar']['mean']:.3f}"
        for mid in ALL_METHODS
    ]
    lines.append("| **Avg (6 noise)** | " + " | ".join(ov_cells) + " |")

    for det_name in summary["protocol"]["real_detector_conditions"]:
        det_methods = summary["real_detector"][det_name]["methods"]
        det_cells = [
            f"{det_methods[mid]['single_root']['r1']:.4f} / {det_methods[mid]['single_root']['r3']:.4f} / {det_methods[mid]['single_root']['r5']:.4f} / {det_methods[mid]['single_root']['mar']:.3f}"
            for mid in ALL_METHODS
        ]
        lines.append(f"| `real_{det_name}` | " + " | ".join(det_cells) + " |")

    lines.extend(
        [
            "",
            "## 2. Paired Sign-Flip Permutation Tests (`Soft-CARE` vs. `CARE` and `Plain SBFL`, `12`-Test Holm Family per Metric)",
            "",
            "| Metric | Noise | vs CARE Δ [95% CI] | Holm `p` (CARE) | vs SBFL Δ [95% CI] | Holm `p` (SBFL) | vs SevOnly Δ [95% CI] | Raw `p` (SevOnly) |",
            "| --- | --- | --- | ---: | --- | ---: | --- | ---: |",
        ]
    )
    for metric in ("r1", "mar"):
        fam = summary["single_root_main"]["paired_tests_by_metric"][metric]
        sev_list = summary["single_root_main"]["vs_severity_only_by_metric"][metric]
        by_nr_base = {(row["noise_rate"], row["baseline"]): row for row in fam}
        by_nr_sev = {row["noise_rate"]: row for row in sev_list}
        for nr in summary["protocol"]["noise_levels"]:
            nk = f"{nr:.2f}"
            c_row = by_nr_base[(nk, "care_blend_0")]
            s_row = by_nr_base[(nk, "plain_sbfl")]
            v_row = by_nr_sev[nk]
            lines.append(
                f"| `{metric}` | `{nr*100:.0f}%` | {c_row['mean_difference']:+.4f} [{c_row['ci_low']:+.4f}, {c_row['ci_high']:+.4f}] | {c_row['holm_p_value']:.5f} | {s_row['mean_difference']:+.4f} [{s_row['ci_low']:+.4f}, {s_row['ci_high']:+.4f}] | {s_row['holm_p_value']:.5f} | {v_row['mean_difference']:+.4f} [{v_row['ci_low']:+.4f}, {v_row['ci_high']:+.4f}] | {v_row['p_value']:.5f} |"
            )
        ovp = summary["single_root_main"]["overall_paired_by_metric"][metric]
        lines.append(
            f"| `{metric}` | **Avg** | {ovp['care_blend_0']['mean_difference']:+.4f} [{ovp['care_blend_0']['ci_low']:+.4f}, {ovp['care_blend_0']['ci_high']:+.4f}] | raw {ovp['care_blend_0']['p_value']:.5f} | {ovp['plain_sbfl']['mean_difference']:+.4f} [{ovp['plain_sbfl']['ci_low']:+.4f}, {ovp['plain_sbfl']['ci_high']:+.4f}] | raw {ovp['plain_sbfl']['p_value']:.5f} | {ovp['severity_only']['mean_difference']:+.4f} [{ovp['severity_only']['ci_low']:+.4f}, {ovp['severity_only']['ci_high']:+.4f}] | {ovp['severity_only']['p_value']:.5f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Side-by-Side Comparison: `authors` Profile (Frozen v1) vs. `paper` Profile (Post-Hoc)",
            "",
            "> **No claim is made about which profile (`authors` vs. `paper`) is correct.** Frozen `authors` numbers come from [part6_heldout_results.json](results/part6_heldout_results.json).",
            "",
            "| Condition | CARE `R@1` (`authors` / `paper`) | Soft-CARE `R@1` (`authors` / `paper`) | SevOnly `R@1` (`authors` / `paper`) | CARE `MAR` (`authors` / `paper`) | Soft-CARE `MAR` (`authors` / `paper`) | SevOnly `MAR` (`authors` / `paper`) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in summary.get("authors_vs_paper_side_by_side", []):
        lines.append(
            f"| {row['condition']} | {row['authors_care_r1']:.4f} / {row['paper_care_r1']:.4f} | {row['authors_soft_r1']:.4f} / {row['paper_soft_r1']:.4f} | {row['authors_sev_r1']:.4f} / {row['paper_sev_r1']:.4f} | {row['authors_care_mar']:.3f} / {row['paper_care_mar']:.3f} | {row['authors_soft_mar']:.3f} / {row['paper_soft_mar']:.3f} | {row['authors_sev_mar']:.3f} / {row['paper_sev_mar']:.3f} |"
        )

    lines.extend(
        [
            "",
            "## 4. Double-Root Cases (`8` Cases, Reported Separately) — `paper` Profile",
            "",
            "| Condition | Plain SBFL `Any1 / FR2 / MAR` | CARE `Any1 / FR2 / MAR` | Soft-CARE `Any1 / FR2 / MAR` | SevOnly `Any1 / FR2 / MAR` |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for nk, methods in summary["double_root"]["by_noise"].items():
        cells = [
            f"{methods[mid]['r1']:.4f} / {methods[mid]['fr2']:.4f} / {methods[mid]['mar']:.3f}"
            for mid in ALL_METHODS
        ]
        lines.append(f"| `{float(nk)*100:.0f}% noise` | " + " | ".join(cells) + " |")
    dro = summary["double_root"]["overall_avg"]
    lines.append(
        "| **Avg (6 noise)** | "
        + " | ".join(f"{dro[mid]['r1']:.4f} / {dro[mid]['fr2']:.4f} / {dro[mid]['mar']:.3f}" for mid in ALL_METHODS)
        + " |"
    )
    for det_name in summary["protocol"]["real_detector_conditions"]:
        dm = summary["real_detector"][det_name]["methods"]
        lines.append(
            f"| `real_{det_name}` | "
            + " | ".join(
                f"{dm[mid]['double_root']['r1']:.4f} / {dm[mid]['double_root']['fr2']:.4f} / {dm[mid]['double_root']['mar']:.3f}"
                for mid in ALL_METHODS
            )
            + " |"
        )

    lines.extend(
        [
            "",
            "## 5. Stage 1 Detector Quality (`140` Evaluation Cases) & 6-Noise Subgroup Averages (`Single-Root`)",
            "",
        ]
    )
    for det_name, det_info in summary["real_detector"].items():
        st = det_info["detector_stats"]
        if st:
            lines.append(
                f"- **`{det_name}` detector:** flagged=`{st['flagged_fraction']*100:.2f}%`, precision=`{st['precision']:.4f}`, recall=`{st['recall']:.4f}`, all-flagged cases=`{st['all_flagged_cases']}`"
            )
    lines.extend(
        [
            "",
            "| Subgroup | Plain SBFL `R@1 / MAR` | CARE `R@1 / MAR` | Soft-CARE `R@1 / MAR` | SevOnly `R@1 / MAR` |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for grp_label, grp_dict in [("fault_type", summary["by_fault_type"]), ("category", summary["by_category"])]:
        for key_name, val in grp_dict.items():
            ov_s = val["overall_avg"]
            lines.append(
                f"| `{grp_label}={key_name}` | "
                + " | ".join(f"{ov_s[mid]['r1']:.4f} / {ov_s[mid]['mar']:.3f}" for mid in ALL_METHODS)
                + " |"
            )

    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for post-hoc paper-profile held-out evaluation."""
    parser = argparse.ArgumentParser(description="Run post-hoc paper-profile held-out evaluation.")
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/posthoc_paper_heldout_protocol.json"),
    )
    parser.add_argument("--uninjection-dir", type=Path, default=Path("data/raw/A/uninjection"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed/history_cache"))
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("results/posthoc_paper_heldout_checkpoints"),
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("results/posthoc_paper_heldout_results.json"),
    )
    parser.add_argument(
        "--output-md",
        type=Path,
        default=Path("results/posthoc_paper_heldout_tables.md"),
    )
    parser.add_argument("--workers", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    """Execute or resume all 58 slices and write aggregated results and side-by-side tables."""
    args = parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    all_specs = build_posthoc_paper_slices(protocol)
    existing = _load_slice_checkpoints(args.checkpoint_dir)
    detector_stats_path = args.checkpoint_dir / "detector_stats.json"

    pending = [spec for spec in all_specs if spec["slice_id"] not in existing]
    total_specs = len(all_specs)
    completed_count = total_specs - len(pending)
    print(
        f"Post-hoc paper-profile held-out sweep: {completed_count}/{total_specs} cached, "
        f"{len(pending)} pending (workers={args.workers})",
        flush=True,
    )

    wall_start = time.perf_counter()
    done_times: list[float] = []
    max_worker_peak = 0.0

    if pending or not detector_stats_path.is_file():
        if args.workers <= 1:
            state = _load_evaluation_state(args.protocol, args.uninjection_dir, args.cache_dir)
            if not detector_stats_path.is_file():
                _save_atomic_json(detector_stats_path, _compute_detector_quality_stats(state))
            for spec in pending:
                res = _evaluate_slice_with_state(state, spec)
                _save_atomic_json(args.checkpoint_dir / f"{spec['slice_id']}.json", res)
                completed_count += 1
                done_times.append(float(res["elapsed_seconds"]))
                max_worker_peak = max(max_worker_peak, float(res["worker_peak_memory_mb"]))
                avg_t = sum(done_times) / len(done_times)
                eta_m = ((total_specs - completed_count) * avg_t) / 60.0
                print(
                    f"[{completed_count}/{total_specs}] {spec['slice_id']} "
                    f"({res['elapsed_seconds']:.2f}s) | elapsed={(time.perf_counter()-wall_start)/60:.1f}m "
                    f"| ETA={eta_m:.1f}m | peak={res['worker_peak_memory_mb']:.2f}MB",
                    flush=True,
                )
        else:
            if not detector_stats_path.is_file():
                state = _load_evaluation_state(args.protocol, args.uninjection_dir, args.cache_dir)
                _save_atomic_json(detector_stats_path, _compute_detector_quality_stats(state))
                del state

            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(str(args.protocol), str(args.uninjection_dir), str(args.cache_dir)),
            ) as executor:
                future_to_spec = {
                    executor.submit(_worker_evaluate_slice, spec): spec for spec in pending
                }
                for future in as_completed(future_to_spec):
                    spec = future_to_spec[future]
                    res = future.result()
                    _save_atomic_json(args.checkpoint_dir / f"{spec['slice_id']}.json", res)
                    completed_count += 1
                    done_times.append(float(res["elapsed_seconds"]))
                    max_worker_peak = max(max_worker_peak, float(res["worker_peak_memory_mb"]))
                    elapsed_wall = time.perf_counter() - wall_start
                    rate = len(done_times) / elapsed_wall if elapsed_wall > 0 else 0.0
                    eta_m = ((total_specs - completed_count) / rate) / 60.0 if rate > 0 else 0.0
                    print(
                        f"[{completed_count}/{total_specs}] {spec['slice_id']} "
                        f"({res['elapsed_seconds']:.2f}s CPU) | elapsed={elapsed_wall/60:.1f}m "
                        f"| ETA={eta_m:.1f}m | peak={res['worker_peak_memory_mb']:.2f}MB",
                        flush=True,
                    )

    all_slices = _load_slice_checkpoints(args.checkpoint_dir)
    detector_stats = json.loads(detector_stats_path.read_text(encoding="utf-8"))
    authors_path = Path(protocol["authors_reference_results_path"])
    authors_results = json.loads(authors_path.read_text(encoding="utf-8")) if authors_path.is_file() else None

    summary = aggregate_posthoc_paper_results(protocol, all_slices, detector_stats, authors_results)
    summary["runtime_meta"] = {
        "total_slices": len(all_specs),
        "wall_seconds": round(time.perf_counter() - wall_start, 2),
        "parent_peak_memory_mb": round(_get_peak_memory_mb(), 2),
        "max_worker_peak_memory_mb": round(max_worker_peak, 2),
    }
    _save_atomic_json(args.output_json, summary)
    args.output_md.write_text(format_posthoc_paper_markdown(summary), encoding="utf-8")
    print(f"Saved results to {args.output_json} and {args.output_md}", flush=True)


if __name__ == "__main__":
    main()
