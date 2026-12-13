"""Run Part 6 held-out evaluation on the 140 untouched evaluation cases with checkpoints."""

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
    build_heldout_slice_specs,
    extract_fault_type,
    format_heldout_markdown_tables,
    summarize_heldout_checkpoints,
)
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

# Process-local state initialized once per worker so 140 DataFrames are never re-pickled per slice.
_WORKER_STATE: dict[str, Any] = {}


def _get_peak_memory_mb() -> float:
    """Return peak process working set memory in megabytes."""
    memory_info = psutil.Process().memory_info()
    peak_bytes = getattr(memory_info, "peak_wset", memory_info.rss)
    return peak_bytes / (1024 * 1024)


def _load_heldout_state(
    protocol_path: Path,
    uninjection_dir: Path,
    cache_dir: Path,
) -> dict[str, Any]:
    """Load the 140 held-out evaluation cases once and precompute Stage 1 + deterministic flips."""
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    split = load_dataset_split(Path(protocol["split_path"]))
    tuning_ids = {entry.case_id for entry in split.tuning}
    if len(split.evaluation) != int(protocol["held_out_case_count"]):
        raise ValueError(
            f"Expected {protocol['held_out_case_count']} evaluation cases, got {len(split.evaluation)}"
        )

    authors_profile = get_profile("authors")
    paper_profile = get_profile("paper")
    history_caches = load_or_build_all_history_caches(uninjection_dir, cache_dir)

    prepared_cases: list[PreparedSoftCareCase] = []
    fault_types_by_case: dict[str, str] = {}
    for entry in sorted(split.evaluation, key=lambda item: item.case_id):
        assert entry.case_id not in tuning_ids
        loaded = load_fault_case(entry.relative_path, entry.category)
        hist = history_caches[infer_layout_for_metrics(loaded.summary.metrics)]
        prepared_cases.append(
            prepare_soft_care_case(
                loaded,
                hist,
                ranking_profiles=(authors_profile, paper_profile),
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
    """Initialize process-local held-out state inside a worker process."""
    _WORKER_STATE.clear()
    _WORKER_STATE.update(
        _load_heldout_state(Path(protocol_path), Path(uninjection_dir), Path(cache_dir))
    )


def _compute_detector_quality_stats(state: dict[str, Any]) -> dict[str, Any]:
    """Compute held-out Stage 1 detector precision, recall, flagged rate, and fallback rate."""
    prepared_cases: list[PreparedSoftCareCase] = state["prepared_cases"]
    stats_by_detector: dict[str, Any] = {}
    for det_name in state["protocol"]["real_detector_condition"]["detectors"]:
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
    """Evaluate one protocol slice on all 140 held-out cases."""
    t0 = time.perf_counter()
    prepared_cases: list[PreparedSoftCareCase] = state["prepared_cases"]
    fault_types: dict[str, str] = state["fault_types_by_case"]
    flipped_cache: dict[tuple[float, int, str], dict[str, int]] = state["flipped_cache"]

    group = slice_spec["group"]
    method_id = slice_spec["method_id"]
    profile = get_profile(slice_spec["ranking_profile"])
    ev_src: SeveritySource = slice_spec["evidence_source"]
    sev_mode: SeverityMode = slice_spec["severity_mode"]
    params = SoftCareParams(
        blend=float(slice_spec["blend"]),
        midpoint=float(slice_spec["midpoint"]),
        steepness=float(slice_spec["steepness"]),
        evidence_severity_source=ev_src,
        severity_mode=sev_mode,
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

        if method_id == "plain_sbfl":
            ann = prep.annotated_by_profile["authors"]
            abnormal_ids = {tid for tid, lbl in labels.items() if lbl == 1}
            spectrum = compute_trace_spectrum(ann, abnormal_ids)
            ranked_services = rank_services(spectrum, DEFAULT_TIE_TOLERANCE)
        else:
            res = run_soft_care_from_prepared(
                prep,
                profile,
                params,
                custom_trace_labels=labels,
                tie_tolerance=DEFAULT_TIE_TOLERANCE,
            )
            ranked_services = res.ranked_services

        ev = evaluate_case(prep.summary, ranked_services)
        case_rows.append(
            {
                "case_id": ev.case_id,
                "category": ev.category,
                "fault_type": fault_types[ev.case_id],
                "is_double_root": ev.is_double_root,
                "worst_ranks": [m.worst_case_rank for m in ev.root_cause_matches],
                "dense_ranks": [m.dense_rank for m in ev.root_cause_matches],
                "tied_counts": [m.tied_service_count for m in ev.root_cause_matches],
            }
        )

    elapsed = time.perf_counter() - t0
    return {
        **slice_spec,
        "cases": case_rows,
        "elapsed_seconds": round(elapsed, 2),
        "worker_peak_memory_mb": round(_get_peak_memory_mb(), 2),
    }


def _worker_evaluate_slice(slice_spec: dict[str, Any]) -> dict[str, Any]:
    """Worker entrypoint executing a slice using preloaded _WORKER_STATE."""
    return _evaluate_slice_with_state(_WORKER_STATE, slice_spec)


def _save_atomic_json(target: Path, payload: dict[str, Any]) -> None:
    """Persist JSON atomically via temporary file replacement."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp_path.replace(target)


def _load_slice_checkpoints(checkpoint_dir: Path) -> dict[str, dict[str, Any]]:
    """Load saved per-slice held-out checkpoints skipping non-slice metadata files."""
    loaded: dict[str, dict[str, Any]] = {}
    if not checkpoint_dir.is_dir():
        return loaded
    for path in sorted(checkpoint_dir.glob("*.json")):
        if path.name == "detector_stats.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        loaded[str(payload["slice_id"])] = payload
    return loaded


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Part 6 held-out evaluation."""
    parser = argparse.ArgumentParser(description="Run Part 6 held-out evaluation.")
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/part6_heldout_protocol.json"),
    )
    parser.add_argument(
        "--uninjection-dir",
        type=Path,
        default=Path("data/raw/A/uninjection"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("data/processed/history_cache"),
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("results/part6_heldout_checkpoints"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/part6_heldout_results.json"),
    )
    parser.add_argument(
        "--tables-output",
        type=Path,
        default=Path("results/part6_heldout_tables.md"),
    )
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Execute or resume held-out slices with checkpoints, then compute CIs, tests, and tables."""
    args = parse_args()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    all_specs = build_heldout_slice_specs(protocol)
    saved_slices = _load_slice_checkpoints(args.checkpoint_dir)
    detector_stats_path = args.checkpoint_dir / "detector_stats.json"
    detector_stats: dict[str, Any] | None = (
        json.loads(detector_stats_path.read_text(encoding="utf-8"))
        if detector_stats_path.is_file()
        else None
    )

    pending_specs = [spec for spec in all_specs if spec["slice_id"] not in saved_slices]
    print(
        f"Part 6 held-out slices: total={len(all_specs)}, cached={len(saved_slices)}, pending={len(pending_specs)}",
        flush=True,
    )

    if not args.summarize_only and (pending_specs or detector_stats is None):
        t_start = time.perf_counter()
        if detector_stats is None or args.workers <= 1:
            print("Loading held-out Stage 1 state in main process...", flush=True)
            main_state = _load_heldout_state(args.protocol, args.uninjection_dir, args.cache_dir)
            if detector_stats is None:
                detector_stats = _compute_detector_quality_stats(main_state)
                _save_atomic_json(detector_stats_path, detector_stats)
                print("Saved detector_stats.json checkpoint.", flush=True)
            if args.workers <= 1:
                for idx, spec in enumerate(pending_specs, start=1):
                    res = _evaluate_slice_with_state(main_state, spec)
                    _save_atomic_json(args.checkpoint_dir / f"{res['slice_id']}.json", res)
                    saved_slices[res["slice_id"]] = res
                    elapsed_total = time.perf_counter() - t_start
                    print(
                        f"[{idx}/{len(pending_specs)}] {res['slice_id']} done in {res['elapsed_seconds']}s "
                        f"(peak={res['worker_peak_memory_mb']} MB, wall={elapsed_total:.1f}s)",
                        flush=True,
                    )
                pending_specs = []
            else:
                del main_state

        if pending_specs and args.workers > 1:
            print(f"Launching {args.workers} workers for {len(pending_specs)} pending slices...", flush=True)
            with ProcessPoolExecutor(
                max_workers=args.workers,
                initializer=_init_worker,
                initargs=(str(args.protocol), str(args.uninjection_dir), str(args.cache_dir)),
            ) as executor:
                future_map = {
                    executor.submit(_worker_evaluate_slice, spec): spec["slice_id"]
                    for spec in pending_specs
                }
                for idx, future in enumerate(as_completed(future_map), start=1):
                    res = future.result()
                    _save_atomic_json(args.checkpoint_dir / f"{res['slice_id']}.json", res)
                    saved_slices[res["slice_id"]] = res
                    elapsed_total = time.perf_counter() - t_start
                    rate = elapsed_total / idx
                    eta_sec = rate * (len(pending_specs) - idx)
                    print(
                        f"[{idx}/{len(pending_specs)}] {res['slice_id']} done in {res['elapsed_seconds']}s "
                        f"(peak={res['worker_peak_memory_mb']} MB, wall={elapsed_total:.1f}s, eta={eta_sec/60:.1f}m)",
                        flush=True,
                    )

    print("Computing 10,000-resample 95% CIs and 100,000-draw paired permutation tests...", flush=True)
    summary = summarize_heldout_checkpoints(protocol, saved_slices, detector_stats=detector_stats)
    summary["runtime_meta"] = {
        "total_slices": len(saved_slices),
        "max_worker_peak_memory_mb": max(
            (s.get("worker_peak_memory_mb", 0.0) for s in saved_slices.values()),
            default=0.0,
        ),
        "sum_slice_seconds": round(
            sum(float(s.get("elapsed_seconds", 0.0)) for s in saved_slices.values()), 2
        ),
    }
    _save_atomic_json(args.output, summary)
    tables_md = format_heldout_markdown_tables(summary)
    args.tables_output.parent.mkdir(parents=True, exist_ok=True)
    args.tables_output.write_text(tables_md, encoding="utf-8")
    print(f"Saved {args.output} and {args.tables_output}", flush=True)


if __name__ == "__main__":
    main()
