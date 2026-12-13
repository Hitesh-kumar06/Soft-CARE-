"""Part 6 tuning sweep on the 60 tuning cases only (never touches the 140 held-out cases)."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import json
import math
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
    SeverityMode,
    SeveritySource,
    SoftCareParams,
    prepare_soft_care_case,
    run_soft_care_from_prepared,
)
from care_rca.split import load_dataset_split

# Global worker state initialized once per process to avoid re-pickling 60 DataFrames per task.
_WORKER_STATE: dict[str, Any] = {}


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


def _load_tuning_state(
    protocol_path: Path,
    uninjection_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    """Load and prepare the 60 tuning cases and identical noise flips once per process."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    split = load_dataset_split(Path(protocol["split_path"]))
    eval_ids = {entry.case_id for entry in split.evaluation}
    noise_levels: list[float] = [float(x) for x in protocol["noise_levels"]]
    seeds: list[int] = [int(s) for s in protocol["seeds"]]

    authors_profile = get_profile("authors")
    paper_profile = get_profile("paper")
    history_caches = load_or_build_all_history_caches(uninjection_dir, cache_dir)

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
    """Initialize process-local prepared Stage 1 cache for worker processes."""
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        _load_tuning_state(Path(protocol_path), Path(uninjection_dir), Path(cache_dir))
    )


def _evaluate_setting_with_state(
    state: dict[str, Any],
    setting_spec: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate one protocol setting (CARE, Plain SBFL, blended, severity_only, or ablation)."""
    t0 = time.perf_counter()
    kind = setting_spec["kind"]
    prepared_cases: list[PreparedSoftCareCase] = state["prepared_cases"]
    noise_levels: list[float] = state["noise_levels"]
    seeds: list[int] = state["seeds"]
    flipped_cache: dict[tuple[float, int, str], dict[str, int]] = state["flipped_cache"]

    if kind == "plain_sbfl":
        per_noise_seed: dict[float, list[dict[str, Any]]] = {}
        for noise_rate in noise_levels:
            active_seeds = [seeds[0]] if noise_rate == 0.0 else seeds
            seed_rows: list[dict[str, Any]] = []
            for seed in active_seeds:
                evals: list[CaseEvaluation] = []
                for prep in prepared_cases:
                    ann = prep.annotated_by_profile["authors"]
                    labels = flipped_cache[(noise_rate, seed, prep.summary.case_id)]
                    abn_ids = {tid for tid, lbl in labels.items() if lbl == 1}
                    spec = compute_trace_spectrum(ann, abn_ids)
                    evals.append(evaluate_case(prep.summary, rank_services(spec, DEFAULT_TIE_TOLERANCE)))
                seed_rows.append(_extract_slice_metrics(summarize_evaluations(evals)))
            per_noise_seed[noise_rate] = (
                [seed_rows[0] for _ in seeds] if noise_rate == 0.0 else seed_rows
            )
        result: dict[str, Any] = _aggregate_noise_curve(per_noise_seed, noise_levels)
    elif kind == "severity_only":
        profile = get_profile(setting_spec["ranking_profile"])
        params = SoftCareParams(
            blend=1.0,
            midpoint=float(setting_spec["midpoint"]),
            steepness=float(setting_spec["steepness"]),
            evidence_severity_source=setting_spec["evidence_source"],
            severity_mode=setting_spec["severity_mode"],
        )
        evals = []
        for prep in prepared_cases:
            res = run_soft_care_from_prepared(
                prep,
                profile,
                params,
                custom_trace_labels=prep.dataset_labels_by_trace,
                tie_tolerance=DEFAULT_TIE_TOLERANCE,
            )
            evals.append(evaluate_case(prep.summary, res.ranked_services))
        result = {"metrics": _extract_slice_metrics(summarize_evaluations(evals))}
    else:
        profile = get_profile(setting_spec["ranking_profile"])
        ev_src: SeveritySource = setting_spec["evidence_source"]
        sev_mode: SeverityMode = setting_spec["severity_mode"]
        params = SoftCareParams(
            blend=float(setting_spec["blend"]),
            midpoint=float(setting_spec["midpoint"]),
            steepness=float(setting_spec["steepness"]),
            evidence_severity_source=ev_src,
            severity_mode=sev_mode,
        )
        per_noise_seed = {}
        for noise_rate in noise_levels:
            active_seeds = [seeds[0]] if noise_rate == 0.0 else seeds
            seed_rows = []
            for seed in active_seeds:
                evals = []
                for prep in prepared_cases:
                    labels = flipped_cache[(noise_rate, seed, prep.summary.case_id)]
                    res = run_soft_care_from_prepared(
                        prep, profile, params, custom_trace_labels=labels, tie_tolerance=DEFAULT_TIE_TOLERANCE
                    )
                    evals.append(evaluate_case(prep.summary, res.ranked_services))
                seed_rows.append(_extract_slice_metrics(summarize_evaluations(evals)))
            per_noise_seed[noise_rate] = (
                [seed_rows[0] for _ in seeds] if noise_rate == 0.0 else seed_rows
            )
        result = _aggregate_noise_curve(per_noise_seed, noise_levels)

    elapsed = time.perf_counter() - t0
    return {
        **setting_spec,
        **result,
        "elapsed_seconds": round(elapsed, 2),
        "worker_peak_memory_mb": round(_get_peak_memory_mb(), 2),
    }


def _worker_evaluate_setting(setting_spec: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint using pre-initialized _WORKER_STATE."""
    return _evaluate_setting_with_state(_WORKER_STATE, setting_spec)


def _save_checkpoint(checkpoint_dir: Path, payload: dict[str, Any]) -> Path:
    """Atomically persist one completed setting result as JSON."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    target = checkpoint_dir / f"{payload['setting_id']}.json"
    tmp_path = checkpoint_dir / f"{payload['setting_id']}.json.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(target)
    return target


def _load_existing_checkpoints(checkpoint_dir: Path) -> dict[str, dict[str, Any]]:
    """Load any previously saved setting results so restarts skip completed work."""
    loaded: dict[str, dict[str, Any]] = {}
    if not checkpoint_dir.is_dir():
        return loaded
    for file_path in sorted(checkpoint_dir.glob("*.json")):
        data = json.loads(file_path.read_text(encoding="utf-8"))
        loaded[str(data["setting_id"])] = data
    return loaded


def _build_main_setting_specs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    """Build deterministic setting descriptors for baselines, blended grid, and severity-only."""
    specs: list[dict[str, Any]] = [
        {"setting_id": "plain_sbfl", "kind": "plain_sbfl"},
        {
            "setting_id": "care_blend_0",
            "kind": "blended",
            "blend": 0.0,
            "midpoint": 2.5,
            "steepness": 1.0,
            "ranking_profile": "authors",
            "evidence_source": "paper",
            "severity_mode": "full_double_count",
        },
    ]

    grid = protocol["blended_grid"]
    for blend, midpoint, steepness in product(grid["blend"], grid["midpoint"], grid["steepness"]):
        specs.append(
            {
                "setting_id": f"soft_b{blend:.2f}_m{midpoint:.1f}_s{steepness:.1f}",
                "kind": "blended",
                "blend": float(blend),
                "midpoint": float(midpoint),
                "steepness": float(steepness),
                "ranking_profile": "authors",
                "evidence_source": "paper",
                "severity_mode": "full_double_count",
            }
        )

    sev_grid = protocol["severity_only_grid"]
    for midpoint, steepness in product(sev_grid["midpoint"], sev_grid["steepness"]):
        specs.append(
            {
                "setting_id": f"sev_only_m{midpoint:.1f}_s{steepness:.1f}",
                "kind": "severity_only",
                "blend": 1.0,
                "midpoint": float(midpoint),
                "steepness": float(steepness),
                "ranking_profile": "authors",
                "evidence_source": "paper",
                "severity_mode": "full_double_count",
            }
        )
    return specs


def _build_ablation_specs(chosen: dict[str, Any]) -> list[dict[str, Any]]:
    """Build the 3 separate ablation specs at the frozen winning blended configuration."""
    b = float(chosen["blend"])
    m = float(chosen["midpoint"])
    s = float(chosen["steepness"])
    return [
        {
            "setting_id": "ablation_severity_once",
            "kind": "ablation",
            "blend": b,
            "midpoint": m,
            "steepness": s,
            "ranking_profile": "authors",
            "evidence_source": "paper",
            "severity_mode": "severity_once",
        },
        {
            "setting_id": "ablation_authors_evidence",
            "kind": "ablation",
            "blend": b,
            "midpoint": m,
            "steepness": s,
            "ranking_profile": "authors",
            "evidence_source": "authors",
            "severity_mode": "full_double_count",
        },
        {
            "setting_id": "ablation_paper_ranking",
            "kind": "ablation",
            "blend": b,
            "midpoint": m,
            "steepness": s,
            "ranking_profile": "paper",
            "evidence_source": "paper",
            "severity_mode": "full_double_count",
        },
    ]


def _run_batch(
    specs: list[dict[str, Any]],
    completed: dict[str, dict[str, Any]],
    checkpoint_dir: Path,
    workers: int,
    protocol_path: Path,
    uninjection_dir: Path,
    cache_dir: Path,
    single_state: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Execute any missing settings using 1 or 2 workers and checkpoint immediately."""
    pending = [spec for spec in specs if spec["setting_id"] not in completed]
    skipped = len(specs) - len(pending)
    if skipped:
        print(f"Skipping {skipped} already-checkpointed settings.", flush=True)
    if not pending:
        return completed

    total = len(specs)
    done_count = skipped

    if workers <= 1:
        state = single_state or _load_tuning_state(protocol_path, uninjection_dir, cache_dir)
        for spec in pending:
            res = _evaluate_setting_with_state(state, spec)
            _save_checkpoint(checkpoint_dir, res)
            completed[res["setting_id"]] = res
            done_count += 1
            _print_setting_progress(done_count, total, res)
        return completed

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(protocol_path), str(uninjection_dir), str(cache_dir)),
    ) as executor:
        future_to_id = {
            executor.submit(_worker_evaluate_setting, spec): spec["setting_id"]
            for spec in pending
        }
        for future in as_completed(future_to_id):
            res = future.result()
            _save_checkpoint(checkpoint_dir, res)
            completed[res["setting_id"]] = res
            done_count += 1
            _print_setting_progress(done_count, total, res)
    return completed


def _print_setting_progress(done_count: int, total: int, res: dict[str, Any]) -> None:
    """Print flushed progress line with timing and primary metric for one setting."""
    metrics = res["metrics"] if res["kind"] == "severity_only" else res["overall_mean"]
    print(
        f"[{done_count:02d}/{total:02d}] {res['setting_id']:28s} "
        f"time={res['elapsed_seconds']:6.2f}s mem={res['worker_peak_memory_mb']:6.1f}MB | "
        f"R@1={metrics['single_worst_r1']:.4f} R@5={metrics['single_worst_r5']:.4f} "
        f"MAR={metrics['single_worst_mar']:.3f}",
        flush=True,
    )


def _assert_single_vs_two_worker_equivalence(
    protocol_path: Path,
    uninjection_dir: Path,
    cache_dir: Path,
    checkpoint_dir: Path,
) -> tuple[float, float]:
    """Run one full setting on 1 worker and 2 workers, asserting exact <= 1e-12 equivalence."""
    test_spec = {
        "setting_id": "soft_b0.50_m2.5_s1.0",
        "kind": "blended",
        "blend": 0.50,
        "midpoint": 2.5,
        "steepness": 1.0,
        "ranking_profile": "authors",
        "evidence_source": "paper",
        "severity_mode": "full_double_count",
    }
    print("Benchmarking 1 setting on 1 worker...", flush=True)
    t_prep0 = time.perf_counter()
    state = _load_tuning_state(protocol_path, uninjection_dir, cache_dir)
    prep_sec = time.perf_counter() - t_prep0
    single_res = _evaluate_setting_with_state(state, test_spec)
    one_setting_sec = float(single_res["elapsed_seconds"])
    print(
        f"Single-worker benchmark: prepare={prep_sec:.2f}s, one_setting={one_setting_sec:.2f}s, "
        f"peak_wset={single_res['worker_peak_memory_mb']:.2f} MB | "
        f"R@1={single_res['overall_mean']['single_worst_r1']:.4f}, MAR={single_res['overall_mean']['single_worst_mar']:.3f}",
        flush=True,
    )

    print("Verifying identical output with 2 worker processes...", flush=True)
    with ProcessPoolExecutor(
        max_workers=2,
        initializer=_init_worker,
        initargs=(str(protocol_path), str(uninjection_dir), str(cache_dir)),
    ) as executor:
        worker_res = executor.submit(_worker_evaluate_setting, test_spec).result()

    for key, val in single_res["overall_mean"].items():
        wval = worker_res["overall_mean"][key]
        if not math.isclose(val, wval, abs_tol=1e-12):
            raise AssertionError(f"1-worker vs 2-worker mismatch on {key}: {val} != {wval}")
    for nr, row in single_res["by_noise"].items():
        for key, val in row.items():
            wval = worker_res["by_noise"][nr][key]
            if not math.isclose(val, wval, abs_tol=1e-12):
                raise AssertionError(f"1-worker vs 2-worker mismatch at {nr}/{key}: {val} != {wval}")

    _save_checkpoint(checkpoint_dir, worker_res)
    print(
        f"2-worker verification PASSED and checkpoint saved (max diff <= 1e-12; worker peak_wset={worker_res['worker_peak_memory_mb']:.2f} MB).",
        flush=True,
    )
    est_total_hours = (prep_sec + (30 * one_setting_sec) / 2.0) / 3600.0
    print(
        f"Estimated total runtime with 2 workers (~30 remaining multi-slice settings + 9 sev_only): "
        f"{est_total_hours * 60.0:.1f} min ({est_total_hours:.2f} hours)",
        flush=True,
    )
    return one_setting_sec, est_total_hours


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Part 6 5-seed Soft-CARE tuning on 60 tuning cases.")
    parser.add_argument("--protocol-path", type=Path, default=Path("configs/part6_tuning_protocol.json"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--uninjection-dir", type=Path, default=Path("data/raw/A/uninjection"))
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("results/part6_checkpoints"))
    parser.add_argument("--output-path", type=Path, default=Path("results/part6_tuning_results.json"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--benchmark-only", action="store_true")
    parser.add_argument("--verify-workers", action="store_true")
    args = parser.parse_args()

    t_wall0 = time.perf_counter()
    if args.benchmark_only or args.verify_workers:
        _, est_hours = _assert_single_vs_two_worker_equivalence(
            args.protocol_path, args.uninjection_dir, args.cache_dir, args.checkpoint_dir
        )
        if args.benchmark_only:
            return
        if est_hours > 3.0:
            raise RuntimeError(
                f"Estimated runtime {est_hours:.2f}h exceeds 3.0h limit; aborting full sweep."
            )

    protocol = json.loads(args.protocol_path.read_text(encoding="utf-8"))
    main_specs = _build_main_setting_specs(protocol)
    completed = _load_existing_checkpoints(args.checkpoint_dir)

    completed = _run_batch(
        specs=main_specs,
        completed=completed,
        checkpoint_dir=args.checkpoint_dir,
        workers=args.workers,
        protocol_path=args.protocol_path,
        uninjection_dir=args.uninjection_dir,
        cache_dir=args.cache_dir,
    )

    blended_results = [
        completed[s["setting_id"]]
        for s in main_specs
        if s["kind"] == "blended" and s["blend"] > 0.0
    ]
    ranked_blended = sorted(
        blended_results,
        key=lambda row: (
            -row["overall_mean"]["single_worst_r1"],
            row["overall_mean"]["single_worst_mar"],
        ),
    )
    chosen = ranked_blended[0]

    severity_only_results = [
        completed[s["setting_id"]] for s in main_specs if s["kind"] == "severity_only"
    ]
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

    ablation_specs = _build_ablation_specs(chosen)
    completed = _run_batch(
        specs=ablation_specs,
        completed=completed,
        checkpoint_dir=args.checkpoint_dir,
        workers=args.workers,
        protocol_path=args.protocol_path,
        uninjection_dir=args.uninjection_dir,
        cache_dir=args.cache_dir,
    )
    ablations = {spec["setting_id"]: completed[spec["setting_id"]] for spec in ablation_specs}

    peak_mb = _get_peak_memory_mb()
    max_worker_peak = max(
        (float(item.get("worker_peak_memory_mb", 0.0)) for item in completed.values()),
        default=0.0,
    )
    total_seconds = time.perf_counter() - t_wall0

    payload = {
        "metadata": {
            "partition": "tuning_only (60 cases; 140 held-out cases untouched)",
            "seeds": protocol["seeds"],
            "noise_levels": protocol["noise_levels"],
            "workers": args.workers,
            "total_seconds": round(total_seconds, 2),
            "parent_peak_memory_mb": round(peak_mb, 2),
            "max_worker_peak_memory_mb": round(max_worker_peak, 2),
        },
        "baselines": {
            "plain_sbfl": completed["plain_sbfl"],
            "care_blend_0": completed["care_blend_0"],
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

    print("\n=== Part 6 Tuning Summary (60 tuning cases, 5 seeds) ===", flush=True)
    print(
        f"Chosen Blended Soft-CARE: blend={chosen['blend']}, midpoint={chosen['midpoint']}, "
        f"steepness={chosen['steepness']} | mean worst R@1={chosen['overall_mean']['single_worst_r1']:.4f}, "
        f"MAR={chosen['overall_mean']['single_worst_mar']:.3f}",
        flush=True,
    )
    print(
        f"Best Severity-Only (blend=1.0): midpoint={best_sev_only['midpoint']}, "
        f"steepness={best_sev_only['steepness']} | R@1={best_sev_only['metrics']['single_worst_r1']:.4f}, "
        f"MAR={best_sev_only['metrics']['single_worst_mar']:.3f} | beats_blended={severity_only_wins_overall}",
        flush=True,
    )
    for ab_name, ab_res in ablations.items():
        om = ab_res["overall_mean"]
        print(
            f"Ablation {ab_name:26s}: mean worst R@1={om['single_worst_r1']:.4f}, "
            f"R@5={om['single_worst_r5']:.4f}, MAR={om['single_worst_mar']:.3f}",
            flush=True,
        )
    print(
        f"Saved results to: {args.output_path} "
        f"(elapsed={total_seconds:.2f}s, parent_peak={peak_mb:.2f}MB, worker_peak={max_worker_peak:.2f}MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
