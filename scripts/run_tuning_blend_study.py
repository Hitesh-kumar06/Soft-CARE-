"""Descriptive tuning-only blend/midpoint/steepness study on the 60 tuning cases."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import psutil

from care_rca.config import get_profile
from care_rca.data_loader import load_fault_case
from care_rca.evaluation import CaseEvaluation, evaluate_case
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.noise import flip_trace_labels
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE
from care_rca.soft_care import (
    PreparedSoftCareCase,
    SeverityMode,
    SeveritySource,
    SoftCareParams,
    prepare_soft_care_case,
    run_soft_care_from_prepared,
)
from care_rca.split import load_dataset_split
from care_rca.statistics import compute_paired_bootstrap_ci

_WORKER_STATE: dict[str, Any] = {}


def _get_peak_memory_mb() -> float:
    """Return peak working set memory in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _hit_at_k(worst_rank: int | None, cutoff: int) -> float:
    """Return 1.0 when worst_rank <= cutoff, counting None as a miss."""
    return 1.0 if (worst_rank is not None and worst_rank <= cutoff) else 0.0


def _collect_condition_ranks(evals: list[CaseEvaluation]) -> dict[str, Any]:
    """Extract compact per-case single-root and double-root worst-case ranks."""
    sr_ranks: dict[str, int | None] = {}
    dr_ranks: dict[str, list[int | None]] = {}
    for ev in evals:
        ranks = [match.worst_case_rank for match in ev.root_cause_matches]
        if ev.is_double_root:
            dr_ranks[ev.case_id] = ranks
        else:
            sr_ranks[ev.case_id] = ranks[0]
    return {"single_root": sr_ranks, "double_root": dr_ranks}


def _summarize_one_slice(
    condition_ranks: dict[str, Any],
    sr_ids: list[str],
    sr_observable_ids: list[str],
    dr_ids: list[str],
) -> dict[str, float]:
    """Compute Top-1 and MAR for one (noise, seed) or detector run."""
    sr_map = condition_ranks["single_root"]
    dr_map = condition_ranks["double_root"]
    sr_r1 = sum(_hit_at_k(sr_map[cid], 1) for cid in sr_ids) / len(sr_ids)
    sr_obs_vals = [float(sr_map[cid]) for cid in sr_observable_ids if sr_map[cid] is not None]
    sr_mar = sum(sr_obs_vals) / len(sr_obs_vals) if sr_obs_vals else math.nan

    dr_r1 = (
        sum(1.0 for cid in dr_ids if any(r is not None and r <= 1 for r in dr_map[cid])) / len(dr_ids)
        if dr_ids
        else 0.0
    )
    dr_mar_vals = [
        sum(float(r) for r in dr_map[cid]) / len(dr_map[cid])
        for cid in dr_ids
        if all(r is not None for r in dr_map[cid])
    ]
    dr_mar = sum(dr_mar_vals) / len(dr_mar_vals) if dr_mar_vals else math.nan
    return {"sr_r1": sr_r1, "sr_mar": sr_mar, "dr_r1": dr_r1, "dr_mar": dr_mar}


def _load_tuning_state(
    protocol_path: Path,
    uninjection_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    """Load and prepare the 60 tuning cases only (explicitly rejecting evaluation cases)."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    split = load_dataset_split(Path(protocol["split_path"]))
    eval_ids = {entry.case_id for entry in split.evaluation}
    noise_levels = [float(x) for x in protocol["noise_levels"]]
    seeds = [int(s) for s in protocol["seeds"]]

    authors_profile = get_profile("authors")
    paper_profile = get_profile("paper")
    lat_http_profile = get_profile("diagnostic_lat_http")
    history_caches = load_or_build_all_history_caches(uninjection_dir, cache_dir)

    prepared_cases: list[PreparedSoftCareCase] = []
    for entry in split.tuning:
        if entry.case_id in eval_ids:
            raise AssertionError(f"Evaluation case leaked into tuning loader: {entry.case_id}")
        loaded = load_fault_case(entry.relative_path, entry.category)
        hist = history_caches[infer_layout_for_metrics(loaded.summary.metrics)]
        prepared_cases.append(
            prepare_soft_care_case(
                loaded,
                hist,
                ranking_profiles=(authors_profile, paper_profile, lat_http_profile),
                evidence_sources=("paper",),
            )
        )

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
        "noise_levels": noise_levels,
        "seeds": seeds,
        "prepared_cases": prepared_cases,
        "flipped_cache": flipped_cache,
    }


def _init_worker(protocol_path: str, uninjection_dir: str, cache_dir: str) -> None:
    """Initialize process-local tuning state once per worker process."""
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        _load_tuning_state(Path(protocol_path), Path(uninjection_dir), Path(cache_dir))
    )


def _evaluate_setting_with_state(
    state: dict[str, Any],
    setting_spec: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one protocol setting across synthetic noise and/or detector label variants."""
    t0 = time.perf_counter()
    prepared_cases: list[PreparedSoftCareCase] = state["prepared_cases"]
    noise_levels: list[float] = state["noise_levels"]
    seeds: list[int] = state["seeds"]
    flipped_cache: dict[tuple[float, int, str], dict[str, int]] = state["flipped_cache"]

    profile = get_profile(setting_spec["ranking_profile"])
    ev_src: SeveritySource = setting_spec["evidence_source"]
    sev_mode: SeverityMode = setting_spec["severity_mode"]
    tie_tol = float(setting_spec["tie_tolerance"])
    blend = float(setting_spec["blend"])
    params = SoftCareParams(
        blend=blend,
        midpoint=float(setting_spec["midpoint"]),
        steepness=float(setting_spec["steepness"]),
        evidence_severity_source=ev_src,
        severity_mode=sev_mode,
    )

    noisy_results: dict[str, dict[str, Any]] = {}
    detector_results: dict[str, Any] = {}

    if blend == 1.0:
        # Severity-only ignores labels completely, so one pass suffices for all conditions.
        evals: list[CaseEvaluation] = []
        for prep in prepared_cases:
            res = run_soft_care_from_prepared(
                prep, profile, params, custom_trace_labels=prep.dataset_labels_by_trace, tie_tolerance=tie_tol
            )
            evals.append(evaluate_case(prep.summary, res.ranked_services))
        detector_results["constant"] = _collect_condition_ranks(evals)
    else:
        for noise_rate in noise_levels:
            noise_key = f"{noise_rate:.2f}"
            active_seeds = [seeds[0]] if noise_rate == 0.0 else seeds
            seed_map: dict[str, Any] = {}
            for seed in active_seeds:
                evals = []
                for prep in prepared_cases:
                    labels = flipped_cache[(noise_rate, seed, prep.summary.case_id)]
                    res = run_soft_care_from_prepared(
                        prep, profile, params, custom_trace_labels=labels, tie_tolerance=tie_tol
                    )
                    evals.append(evaluate_case(prep.summary, res.ranked_services))
                seed_map[str(seed)] = _collect_condition_ranks(evals)
            if noise_rate == 0.0:
                base_ranks = seed_map[str(seeds[0])]
                for seed in seeds[1:]:
                    seed_map[str(seed)] = base_ranks
            noisy_results[noise_key] = seed_map

        for det_name in setting_spec["detectors"]:
            evals = []
            for prep in prepared_cases:
                det_labels = prep.detector_labels_by_profile[det_name]
                res = run_soft_care_from_prepared(
                    prep, profile, params, custom_trace_labels=det_labels, tie_tolerance=tie_tol
                )
                evals.append(evaluate_case(prep.summary, res.ranked_services))
            detector_results[det_name] = _collect_condition_ranks(evals)

    elapsed = time.perf_counter() - t0
    return {
        **setting_spec,
        "noisy": noisy_results,
        "detectors": detector_results,
        "elapsed_seconds": round(elapsed, 2),
        "worker_peak_memory_mb": round(_get_peak_memory_mb(), 2),
    }


def _worker_evaluate_setting(setting_spec: dict[str, Any]) -> dict[str, Any]:
    """Worker wrapper reading process-local _WORKER_STATE."""
    return _evaluate_setting_with_state(_WORKER_STATE, setting_spec)


def build_setting_specs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    """Build priority-ordered setting descriptors for the paper main grid and authors run."""
    main_cfg = protocol["main_grid"]
    auth_cfg = protocol["authors_comparison_run"]
    blends = [float(b) for b in protocol["blend_values"]]
    non_extreme_blends = [b for b in blends if b not in (0.0, 1.0)]

    ms_pairs: list[tuple[float, float]] = [
        (float(m), float(s))
        for m, s in product(main_cfg["midpoint_values"], main_cfg["steepness_values"])
    ]
    for anchor in main_cfg.get("anchors", []):
        pair = (float(anchor["midpoint"]), float(anchor["steepness"]))
        if pair not in ms_pairs:
            ms_pairs.append(pair)

    def _make_spec(cfg: dict[str, Any], prefix: str, group: str, b_val: float, m_val: float, s_val: float) -> dict[str, Any]:
        if b_val == 0.0:
            sid = f"{prefix}__care_b0.0"
        elif b_val == 1.0:
            sid = f"{prefix}__sev_b1.0_m{m_val}_s{s_val}"
        else:
            sid = f"{prefix}__b{b_val}_m{m_val}_s{s_val}"
        return {
            "setting_id": sid,
            "group": group,
            "blend": b_val,
            "midpoint": m_val,
            "steepness": s_val,
            "ranking_profile": cfg["ranking_profile"],
            "evidence_source": cfg["evidence_severity_source"],
            "severity_mode": cfg["severity_mode"],
            "tie_tolerance": cfg["tie_tolerance"],
            "detectors": list(cfg["detectors"]),
        }

    auth_m = float(auth_cfg["midpoint"])
    auth_s = float(auth_cfg["steepness"])
    specs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _add(spec: dict[str, Any]) -> None:
        if spec["setting_id"] not in seen_ids:
            seen_ids.add(spec["setting_id"])
            specs.append(spec)

    # 1. CARE (b=0) and Severity only (fast diagnostic & baselines first).
    _add(_make_spec(main_cfg, "paper", "paper_main", 0.0, 3.5, 2.0))
    _add(_make_spec(auth_cfg, "authors", "authors_v1_comparison", 0.0, auth_m, auth_s))
    _add(_make_spec(main_cfg, "paper", "paper_main", 1.0, 3.5, 2.0))
    _add(_make_spec(main_cfg, "paper", "paper_main", 1.0, 2.5, 1.0))
    for m_val, s_val in ms_pairs:
        _add(_make_spec(main_cfg, "paper", "paper_main", 1.0, m_val, s_val))
    _add(_make_spec(auth_cfg, "authors", "authors_v1_comparison", 1.0, auth_m, auth_s))

    # 2. v1 anchor (blend 0.25/0.5/0.75 at midpoint=3.5, steepness=2.0): paper first, then authors.
    for b_val in (0.25, 0.5, 0.75):
        if b_val in non_extreme_blends:
            _add(_make_spec(main_cfg, "paper", "paper_main", b_val, 3.5, 2.0))
    for b_val in (0.25, 0.5, 0.75):
        if b_val in non_extreme_blends:
            _add(_make_spec(auth_cfg, "authors", "authors_v1_comparison", b_val, auth_m, auth_s))

    # 3. Interior point (midpoint=2.5, steepness=1.0) for all blends under paper.
    for b_val in non_extreme_blends:
        _add(_make_spec(main_cfg, "paper", "paper_main", b_val, 2.5, 1.0))

    # 4. Remaining blends at anchor/authors, then all remaining paper grid cells.
    for b_val in non_extreme_blends:
        _add(_make_spec(main_cfg, "paper", "paper_main", b_val, 3.5, 2.0))
    for b_val in [float(b) for b in auth_cfg["blend_values"] if float(b) not in (0.0, 1.0)]:
        _add(_make_spec(auth_cfg, "authors", "authors_v1_comparison", b_val, auth_m, auth_s))
    for m_val, s_val in ms_pairs:
        for b_val in non_extreme_blends:
            _add(_make_spec(main_cfg, "paper", "paper_main", b_val, m_val, s_val))

    return specs


def _save_checkpoint(checkpoint_dir: Path, payload: dict[str, Any]) -> None:
    """Persist one completed checkpoint atomically."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / f"{payload['setting_id']}.json"
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload), encoding="utf-8")
    tmp_path.replace(target)


def _load_checkpoints(checkpoint_dir: Path) -> dict[str, dict[str, Any]]:
    """Load saved checkpoint payloads keyed by setting_id."""
    loaded: dict[str, dict[str, Any]] = {}
    if not checkpoint_dir.is_dir():
        return loaded
    for file_path in sorted(checkpoint_dir.glob("*.json")):
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        loaded[str(payload["setting_id"])] = payload
    return loaded


def _case_vectors_for_condition(
    checkpoint: dict[str, Any],
    condition_id: str,
    seeds: list[int],
    sr_ids: list[str],
    sr_obs_ids: list[str],
    dr_ids: list[str],
) -> dict[str, Any]:
    """Compute per-case seed-averaged R@1/MAR vectors and across-seed spread for one condition."""
    blend = float(checkpoint["blend"])
    if blend == 1.0:
        cond_ranks = checkpoint["detectors"]["constant"]
        seed_slices = [cond_ranks]
    elif condition_id.startswith("noise_"):
        noise_key = condition_id.replace("noise_", "")
        seed_map = checkpoint["noisy"][noise_key]
        seed_slices = [seed_map[str(seed)] for seed in seeds]
    else:
        cond_ranks = checkpoint["detectors"][condition_id]
        seed_slices = [cond_ranks]

    seed_summaries = [
        _summarize_one_slice(slc, sr_ids, sr_obs_ids, dr_ids) for slc in seed_slices
    ]
    sr_r1_by_seed = [s["sr_r1"] for s in seed_summaries]
    sr_mar_by_seed = [s["sr_mar"] for s in seed_summaries]
    dr_r1_by_seed = [s["dr_r1"] for s in seed_summaries]

    sr_r1_case_vec = [
        sum(_hit_at_k(slc["single_root"][cid], 1) for slc in seed_slices) / len(seed_slices)
        for cid in sr_ids
    ]
    sr_mar_case_vec = [
        sum(float(slc["single_root"][cid]) for slc in seed_slices) / len(seed_slices)
        for cid in sr_obs_ids
        if all(slc["single_root"][cid] is not None for slc in seed_slices)
    ]
    return {
        "sr_r1_case_vec": sr_r1_case_vec,
        "sr_mar_case_vec": sr_mar_case_vec,
        "sr_r1_mean": sum(sr_r1_by_seed) / len(sr_r1_by_seed),
        "sr_r1_seed_min": min(sr_r1_by_seed),
        "sr_r1_seed_max": max(sr_r1_by_seed),
        "sr_r1_seed_std": float(np.std(sr_r1_by_seed)),
        "sr_mar_mean": sum(sr_mar_by_seed) / len(sr_mar_by_seed),
        "sr_mar_seed_min": min(sr_mar_by_seed),
        "sr_mar_seed_max": max(sr_mar_by_seed),
        "sr_mar_seed_std": float(np.std(sr_mar_by_seed)),
        "dr_r1_mean": sum(dr_r1_by_seed) / len(dr_r1_by_seed),
        "dr_mar_mean": sum(s["dr_mar"] for s in seed_summaries) / len(seed_summaries),
    }


def evaluate_beat_both_criterion(
    soft_r1_vec: list[float],
    care_r1_vec: list[float],
    sev_r1_vec: list[float],
    soft_mar_vec: list[float],
    care_mar_vec: list[float],
    sev_mar_vec: list[float],
    bootstrap_resamples: int = 10_000,
    bootstrap_seed: int = 2026,
) -> dict[str, Any]:
    """Check whether blended Soft-CARE strictly beats both CARE and Severity only per protocol."""
    vs_care_r1 = compute_paired_bootstrap_ci(
        [a - b for a, b in zip(soft_r1_vec, care_r1_vec, strict=True)],
        num_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    vs_sev_r1 = compute_paired_bootstrap_ci(
        [a - b for a, b in zip(soft_r1_vec, sev_r1_vec, strict=True)],
        num_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    vs_care_mar = compute_paired_bootstrap_ci(
        [a - b for a, b in zip(soft_mar_vec, care_mar_vec, strict=True)],
        num_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )
    vs_sev_mar = compute_paired_bootstrap_ci(
        [a - b for a, b in zip(soft_mar_vec, sev_mar_vec, strict=True)],
        num_resamples=bootstrap_resamples,
        seed=bootstrap_seed,
    )

    beats_care_r1 = (vs_care_r1["mean"] > 0.0) and (
        vs_care_r1["ci_low"] > 0.0 or vs_care_r1["mean"] >= 0.05
    )
    beats_sev_r1 = (vs_sev_r1["mean"] > 0.0) and (
        vs_sev_r1["ci_low"] > 0.0 or vs_sev_r1["mean"] >= 0.05
    )
    beats_both_r1 = beats_care_r1 and beats_sev_r1
    beats_both_mar_ci = (vs_care_mar["mean"] < 0.0 and vs_care_mar["ci_high"] < 0.0) and (
        vs_sev_mar["mean"] < 0.0 and vs_sev_mar["ci_high"] < 0.0
    )
    raw_beats_both_r1 = (vs_care_r1["mean"] > 0.0) and (vs_sev_r1["mean"] > 0.0)
    return {
        "beats_both_r1": beats_both_r1,
        "raw_beats_both_r1": raw_beats_both_r1,
        "beats_both_mar_ci": beats_both_mar_ci,
        "vs_care_r1": vs_care_r1,
        "vs_sev_r1": vs_sev_r1,
        "vs_care_mar": vs_care_mar,
        "vs_sev_mar": vs_sev_mar,
    }


def aggregate_study_results(
    protocol: dict[str, Any],
    checkpoints: dict[str, dict[str, Any]],
    sr_ids: list[str],
    sr_obs_ids: list[str],
    dr_ids: list[str],
) -> dict[str, Any]:
    """Summarize cell means, seed spreads, bootstrap CIs, and beat-both regions."""
    seeds = [int(s) for s in protocol["seeds"]]
    stat_cfg = protocol["statistics"]
    resamples = int(stat_cfg["bootstrap_resamples"])
    bseed = int(stat_cfg["bootstrap_seed"])
    noise_conditions = [f"noise_{float(nr):.2f}" for nr in protocol["noise_levels"]]

    def _summarize_slice_group(
        prefix: str,
        ms_pairs: list[tuple[float, float]],
        detectors: list[str],
    ) -> dict[str, Any]:
        conditions = noise_conditions + detectors
        care_cp = checkpoints[f"{prefix}__care_b0.0"]
        care_by_cond = {
            cond: _case_vectors_for_condition(care_cp, cond, seeds, sr_ids, sr_obs_ids, dr_ids)
            for cond in conditions
        }
        care_summary = {
            cond: {
                "sr_r1": {
                    **compute_paired_bootstrap_ci(vals["sr_r1_case_vec"], resamples, seed=bseed),
                    "seed_min": vals["sr_r1_seed_min"],
                    "seed_max": vals["sr_r1_seed_max"],
                    "seed_std": vals["sr_r1_seed_std"],
                },
                "sr_mar": {
                    **compute_paired_bootstrap_ci(vals["sr_mar_case_vec"], resamples, seed=bseed),
                    "seed_min": vals["sr_mar_seed_min"],
                    "seed_max": vals["sr_mar_seed_max"],
                    "seed_std": vals["sr_mar_seed_std"],
                },
                "dr_r1_mean": vals["dr_r1_mean"],
                "dr_mar_mean": vals["dr_mar_mean"],
            }
            for cond, vals in care_by_cond.items()
        }

        by_ms: dict[str, Any] = {}
        beat_both_cells: list[dict[str, Any]] = []
        raw_beat_both_cells: list[dict[str, Any]] = []

        for m_val, s_val in ms_pairs:
            ms_key = f"m{m_val}_s{s_val}"
            sev_cp = checkpoints[f"{prefix}__sev_b1.0_{ms_key}"]
            sev_vecs = _case_vectors_for_condition(sev_cp, "constant", seeds, sr_ids, sr_obs_ids, dr_ids)
            sev_r1_ci = compute_paired_bootstrap_ci(sev_vecs["sr_r1_case_vec"], resamples, seed=bseed)
            sev_mar_ci = compute_paired_bootstrap_ci(sev_vecs["sr_mar_case_vec"], resamples, seed=bseed)

            blends_out: dict[str, Any] = {}
            for b_val in [float(b) for b in protocol["blend_values"]]:
                b_key = f"{b_val:.2f}"
                if b_val == 0.0:
                    blends_out[b_key] = care_summary
                    continue
                if b_val == 1.0:
                    blends_out[b_key] = {
                        cond: {
                            "sr_r1": {**sev_r1_ci, "seed_min": sev_r1_ci["mean"], "seed_max": sev_r1_ci["mean"], "seed_std": 0.0},
                            "sr_mar": {**sev_mar_ci, "seed_min": sev_mar_ci["mean"], "seed_max": sev_mar_ci["mean"], "seed_std": 0.0},
                            "dr_r1_mean": sev_vecs["dr_r1_mean"],
                            "dr_mar_mean": sev_vecs["dr_mar_mean"],
                        }
                        for cond in conditions
                    }
                    continue

                cp = checkpoints[f"{prefix}__b{b_val}_{ms_key}"]
                cond_rows: dict[str, Any] = {}
                for cond in conditions:
                    vals = _case_vectors_for_condition(cp, cond, seeds, sr_ids, sr_obs_ids, dr_ids)
                    r1_ci = compute_paired_bootstrap_ci(vals["sr_r1_case_vec"], resamples, seed=bseed)
                    mar_ci = compute_paired_bootstrap_ci(vals["sr_mar_case_vec"], resamples, seed=bseed)
                    bb = evaluate_beat_both_criterion(
                        vals["sr_r1_case_vec"],
                        care_by_cond[cond]["sr_r1_case_vec"],
                        sev_vecs["sr_r1_case_vec"],
                        vals["sr_mar_case_vec"],
                        care_by_cond[cond]["sr_mar_case_vec"],
                        sev_vecs["sr_mar_case_vec"],
                        resamples,
                        bseed,
                    )
                    cond_rows[cond] = {
                        "sr_r1": {
                            **r1_ci,
                            "seed_min": vals["sr_r1_seed_min"],
                            "seed_max": vals["sr_r1_seed_max"],
                            "seed_std": vals["sr_r1_seed_std"],
                        },
                        "sr_mar": {
                            **mar_ci,
                            "seed_min": vals["sr_mar_seed_min"],
                            "seed_max": vals["sr_mar_seed_max"],
                            "seed_std": vals["sr_mar_seed_std"],
                        },
                        "dr_r1_mean": vals["dr_r1_mean"],
                        "dr_mar_mean": vals["dr_mar_mean"],
                        "beat_both": bb,
                    }
                    cell_ref = {
                        "group": prefix,
                        "ms_key": ms_key,
                        "blend": b_val,
                        "condition": cond,
                        "sr_r1": r1_ci["mean"],
                        "care_r1": care_by_cond[cond]["sr_r1_mean"],
                        "sev_r1": sev_vecs["sr_r1_mean"],
                        "vs_care_diff": bb["vs_care_r1"]["mean"],
                        "vs_care_ci": [bb["vs_care_r1"]["ci_low"], bb["vs_care_r1"]["ci_high"]],
                        "vs_sev_diff": bb["vs_sev_r1"]["mean"],
                        "vs_sev_ci": [bb["vs_sev_r1"]["ci_low"], bb["vs_sev_r1"]["ci_high"]],
                    }
                    if bb["beats_both_r1"]:
                        beat_both_cells.append(cell_ref)
                    if bb["raw_beats_both_r1"]:
                        raw_beat_both_cells.append(cell_ref)

                blends_out[b_key] = cond_rows

            by_ms[ms_key] = {
                "midpoint": m_val,
                "steepness": s_val,
                "is_v1_anchor": (m_val == 3.5 and s_val == 2.0),
                "by_blend": blends_out,
            }

        return {
            "conditions": conditions,
            "by_midpoint_steepness": by_ms,
            "beat_both_cells_strict": beat_both_cells,
            "beat_both_cells_raw": raw_beat_both_cells,
        }

    main_cfg = protocol["main_grid"]
    main_ms = [
        (float(m), float(s))
        for m, s in product(main_cfg["midpoint_values"], main_cfg["steepness_values"])
    ]
    for anchor in main_cfg.get("anchors", []):
        pair = (float(anchor["midpoint"]), float(anchor["steepness"]))
        if pair not in main_ms:
            main_ms.append(pair)

    auth_cfg = protocol["authors_comparison_run"]
    auth_ms = [(float(auth_cfg["midpoint"]), float(auth_cfg["steepness"]))]

    return {
        "protocol": protocol,
        "counts": {
            "tuning_total": len(sr_ids) + len(dr_ids),
            "single_root": len(sr_ids),
            "single_root_observable": len(sr_obs_ids),
            "double_root": len(dr_ids),
        },
        "paper_main_grid": _summarize_slice_group("paper", main_ms, list(main_cfg["detectors"])),
        "authors_v1_comparison": _summarize_slice_group(
            "authors", auth_ms, list(auth_cfg["detectors"])
        ),
    }


def format_markdown_tables(results: dict[str, Any]) -> str:
    """Render concise descriptive tables highlighting beat-both cells and CIs."""
    lines = [
        "# Descriptive Tuning-Only Blend & Sensitivity Study (`60` Tuning Cases Only)",
        "",
        "> **DESCRIPTIVE TUNING STUDY ONLY:** Evaluates `60` tuning cases (`57` single-root, `3` double-root) over `5` seeds. Held-out cases (`140`) were untouched, frozen Soft-CARE v1 remains primary, and because v1 (`b=0.25, m=3.5, s=2.0`) was tuned on these cases, v1 comparisons here are optimistic. The `paper` profile is used as currently implemented, before the archived Stage 1 comparison.",
        "",
    ]

    for title, group_key, ms_key in (
        ("Paper Profile (`m=3.5, s=2.0` Anchor, Single-Root `R@1` & `MAR`)", "paper_main_grid", "m3.5_s2.0"),
        ("Authors Profile (`m=3.5, s=2.0` Comparison with v1, Single-Root `R@1` & `MAR`)", "authors_v1_comparison", "m3.5_s2.0"),
    ):
        grp = results[group_key]
        conds = grp["conditions"]
        ms_block = grp["by_midpoint_steepness"][ms_key]["by_blend"]
        lines.extend([f"## {title}", ""])
        header = "| Blend | " + " | ".join(conds) + " |"
        sep = "| ---: | " + " | ".join(["---:"] * len(conds)) + " |"
        lines.extend([header, sep])
        for b_key in [f"{float(b):.2f}" for b in results["protocol"]["blend_values"]]:
            cells = []
            for cond in conds:
                cell = ms_block[b_key][cond]
                r1 = cell["sr_r1"]
                mar = cell["sr_mar"]
                mark = " **" if cell.get("beat_both", {}).get("beats_both_r1") else ""
                endm = "**" if mark else ""
                cells.append(f"{mark}{r1['mean']:.3f} [{r1['ci_low']:.2f},{r1['ci_high']:.2f}] / {mar['mean']:.2f}{endm}")
            lines.append(f"| `{b_key}` | " + " | ".join(cells) + " |")
        lines.append("")

    for label, group_key in (
        ("Paper Main Grid (`10` (m,s) pairs)", "paper_main_grid"),
        ("Authors Comparison (`m=3.5, s=2.0`)", "authors_v1_comparison"),
    ):
        strict_cells = results[group_key]["beat_both_cells_strict"]
        raw_cells = results[group_key]["beat_both_cells_raw"]
        lines.append(f"### Beat-Both Summary — {label}")
        lines.append(f"- Strict (`mean > both` AND [`CI excludes 0` OR `>= +0.05 R@1`]): **{len(strict_cells)}** cells (raw `mean > both`: **{len(raw_cells)}** cells)")
        for c in strict_cells[:25]:
            lines.append(
                f"  - `{c['ms_key']}`, `b={c['blend']}`, `{c['condition']}`: `{c['sr_r1']:.4f}` vs CARE `{c['care_r1']:.4f}` (`{c['vs_care_diff']:+.4f}`) & SevOnly `{c['sev_r1']:.4f}` (`{c['vs_sev_diff']:+.4f}`)"
            )
        lines.append("")

    return "\n".join(lines) + "\n"


def _spec_bucket(spec: dict[str, Any]) -> str:
    """Classify setting runtime bucket for accurate ETA estimation."""
    blend = float(spec["blend"])
    if blend == 0.0:
        return "care"
    if blend == 1.0:
        return "sev"
    return "blended"


def _estimate_remaining_minutes(
    pending_specs: list[dict[str, Any]],
    completed_ids: set[str],
    checkpoints: dict[str, dict[str, Any]],
    workers: int,
) -> float:
    """Estimate wall-clock minutes left using observed CPU times per setting bucket."""
    defaults = {"care": 189.0, "sev": 11.0, "blended": 522.0}
    times_by_bucket: dict[str, list[float]] = {"care": [], "sev": [], "blended": []}
    for cp in checkpoints.values():
        bkt = _spec_bucket(cp)
        times_by_bucket[bkt].append(float(cp["elapsed_seconds"]))
    avg_by_bucket = {
        bkt: (sum(vals) / len(vals) if vals else defaults[bkt])
        for bkt, vals in times_by_bucket.items()
    }
    remaining_cpu = sum(
        avg_by_bucket[_spec_bucket(spec)]
        for spec in pending_specs
        if spec["setting_id"] not in completed_ids
    )
    return remaining_cpu / max(1, workers) / 60.0


def main() -> None:
    """Run checkpointed tuning blend study and save results."""
    parser = argparse.ArgumentParser(description="Descriptive tuning blend study on 60 tuning cases.")
    parser.add_argument("--protocol", type=Path, default=Path("configs/tuning_blend_study_protocol.json"))
    parser.add_argument("--uninjection-dir", type=Path, default=Path("data/raw/A/uninjection"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed/history_cache"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("results/tuning_blend_study_checkpoints"))
    parser.add_argument("--out-json", type=Path, default=Path("results/tuning_blend_study_results.json"))
    parser.add_argument("--out-md", type=Path, default=Path("results/tuning_blend_study_tables.md"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-new", type=int, default=None, help="Stop after running this many new settings (for timing check).")
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    all_specs = build_setting_specs(protocol)
    checkpoints = _load_checkpoints(args.checkpoint_dir)
    pending = [spec for spec in all_specs if spec["setting_id"] not in checkpoints]
    print(f"Total specs: {len(all_specs)} | cached: {len(checkpoints)} | pending: {len(pending)}", flush=True)

    if args.max_new is not None:
        pending = pending[: args.max_new]

    t_start = time.perf_counter()
    if pending:
        workers = max(1, min(args.workers, len(pending)))
        completed_ids: set[str] = set()
        if workers == 1:
            state = _load_tuning_state(args.protocol, args.uninjection_dir, args.cache_dir)
            for idx, spec in enumerate(pending, 1):
                res = _evaluate_setting_with_state(state, spec)
                _save_checkpoint(args.checkpoint_dir, res)
                checkpoints[res["setting_id"]] = res
                completed_ids.add(res["setting_id"])
                elapsed_wall = time.perf_counter() - t_start
                eta_min = _estimate_remaining_minutes(pending, completed_ids, checkpoints, workers)
                print(
                    f"[{idx}/{len(pending)}] {res['setting_id']} ({res['elapsed_seconds']}s CPU) | elapsed={elapsed_wall/60:.1f}m | ETA={eta_min:.1f}m | peak={res['worker_peak_memory_mb']}MB",
                    flush=True,
                )
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=_init_worker,
                initargs=(str(args.protocol), str(args.uninjection_dir), str(args.cache_dir)),
            ) as executor:
                futures = {executor.submit(_worker_evaluate_setting, spec): spec["setting_id"] for spec in pending}
                done_cnt = 0
                for fut in as_completed(futures):
                    res = fut.result()
                    done_cnt += 1
                    _save_checkpoint(args.checkpoint_dir, res)
                    checkpoints[res["setting_id"]] = res
                    completed_ids.add(res["setting_id"])
                    elapsed_wall = time.perf_counter() - t_start
                    eta_min = _estimate_remaining_minutes(pending, completed_ids, checkpoints, workers)
                    print(
                        f"[{done_cnt}/{len(pending)}] {res['setting_id']} ({res['elapsed_seconds']}s CPU) | elapsed={elapsed_wall/60:.1f}m | ETA={eta_min:.1f}m | peak={res['worker_peak_memory_mb']}MB",
                        flush=True,
                    )

    if len(checkpoints) < len(all_specs):
        print(f"Partial run saved ({len(checkpoints)}/{len(all_specs)}). Skipping final aggregation until all specs finish.", flush=True)
        return

    # Aggregate using case metadata from split.tuning only.
    split = load_dataset_split(Path(protocol["split_path"]))
    sr_ids: list[str] = []
    sr_obs_ids: list[str] = []
    dr_ids: list[str] = []
    for entry in split.tuning:
        loaded = load_fault_case(entry.relative_path, entry.category)
        if len(loaded.summary.true_root_causes) > 1:
            dr_ids.append(loaded.summary.case_id)
        else:
            sr_ids.append(loaded.summary.case_id)
            if loaded.summary.abnormal_trace_count > 0:
                sr_obs_ids.append(loaded.summary.case_id)

    aggregated = aggregate_study_results(protocol, checkpoints, sr_ids, sr_obs_ids, dr_ids)
    aggregated["runtime"] = {
        "total_wall_seconds": round(time.perf_counter() - t_start, 2),
        "parent_peak_memory_mb": round(_get_peak_memory_mb(), 2),
        "sum_checkpoint_seconds": round(sum(float(c["elapsed_seconds"]) for c in checkpoints.values()), 2),
        "max_worker_peak_memory_mb": round(max(float(c["worker_peak_memory_mb"]) for c in checkpoints.values()), 2),
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(aggregated, indent=2), encoding="utf-8")
    args.out_md.write_text(format_markdown_tables(aggregated), encoding="utf-8")
    print(f"Saved {args.out_json} and {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
