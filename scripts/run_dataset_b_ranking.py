"""Dataset B out-of-sample localization ranking runner (primary + secondary runs)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import psutil

from care_rca.config import CareProfile, get_profile
from care_rca.data_loader import FaultCaseSummary
from care_rca.evaluation import CaseEvaluation, evaluate_case, summarize_evaluations
from care_rca.history_cache import EdgeMetricStats
from care_rca.sbfl import RankedService, compute_trace_spectrum, rank_services
from care_rca.soft_care import (
    SoftCareParams,
    prepare_soft_care_case,
    run_soft_care_detailed_from_prepared,
)
from care_rca.statistics import compute_paired_bootstrap_ci
from care_rca.weighted_spectrum import run_care_case

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.dataset_b_loader import (
    ClusterMode,
    load_dataset_b_case_from_zip,
    load_or_build_dataset_b_history_cache,
    parse_dataset_b_root_causes,
    validate_history_cache_payload,
)

TWO_CLUSTER_CASES: frozenset[str] = frozenset(
    {
        "15docker_001",
        "16docker_007",
        "17docker_006",
        "18docker_001",
        "19docker_001",
        "20docker_002",
        "21docker_001",
        "22docker_008",
        "23docker_004",
        "24docker_008",
        "25docker_002",
    }
)
RUN_MODES: tuple[tuple[str, ClusterMode], ...] = (
    ("primary_full", "all"),
    ("cluster_1_only_15_to_25", "cluster_1"),
    ("cluster_2_only_15_to_25", "cluster_2"),
)
METHOD_ORDER: tuple[str, ...] = (
    "plain_sbfl",
    "care_blend_0",
    "soft_care_frozen",
    "severity_only",
)
MISS_AND_BOOTSTRAP_RULE = (
    "Matches Dataset A (heldout_eval.py and evaluation.py): R@1, R@3, R@5 and their 95% "
    "bootstrap CIs resample over all N cases (25 primary or 33 total), counting absent root causes "
    "and failed cases (rank=None) as misses (0.0). MAR and its 95% bootstrap CI resample only over "
    "observable cases where the true root cause received a non-null rank."
)


def _sha256_file(path: Path) -> str:
    """Return SHA-256 hex digest of a file streamed in 4 MB chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _md5_file(path: Path) -> str:
    """Return MD5 hex digest of a file streamed in 4 MB chunks."""
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _get_git_metadata(repo_root: Path) -> tuple[str, bool]:
    """Return (HEAD commit hash, is_dirty) from git, or ('unknown', True) outside git."""
    try:
        commit_hash = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status_out = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=repo_root,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return commit_hash, bool(status_out)
    except (subprocess.SubprocessError, OSError):
        return "unknown", True


def compute_code_digest(repo_root: Path = _REPO_ROOT) -> str:
    """Hash core source, loader, and runner files so uncommitted code edits invalidate checkpoints."""
    tracked_paths = sorted((repo_root / "src" / "care_rca").glob("*.py")) + [
        repo_root / "scripts" / "dataset_b_loader.py",
        repo_root / "scripts" / "run_dataset_b_ranking.py",
    ]
    digest = hashlib.sha256()
    for path in tracked_paths:
        if path.is_file():
            digest.update(path.name.encode("utf-8"))
            digest.update(path.read_bytes())
    return digest.hexdigest()


def build_checkpoint_key(
    git_commit: str,
    protocol_sha256: str,
    code_digest: str,
    history_cache_sha256: str,
) -> str:
    """Create a deterministic checkpoint namespace tied to commit, protocol, code, and cache."""
    return (
        f"g{git_commit[:12]}_p{protocol_sha256[:12]}_"
        f"c{code_digest[:12]}_h{history_cache_sha256[:12]}"
    )


def _get_peak_memory_mb() -> float:
    """Return peak working set memory in megabytes."""
    info = psutil.Process().memory_info()
    peak_bytes = getattr(info, "peak_wset", info.rss)
    return peak_bytes / (1024.0 * 1024.0)


def _enforce_memory_guard(max_ram_gb: float, stage_label: str) -> float:
    """Raise MemoryError if process peak working set exceeds the protocol ceiling."""
    peak_mb = _get_peak_memory_mb()
    if peak_mb > max_ram_gb * 1024.0:
        raise MemoryError(
            f"Peak memory {peak_mb:.1f} MB exceeded {max_ram_gb:.2f} GB limit at {stage_label}."
        )
    return peak_mb


def assert_care_blend_zero_parity(
    care_ranked: list[RankedService],
    blend0_ranked: list[RankedService],
    case_id: str,
    profile_name: str,
    tie_tolerance: float = 1e-12,
) -> None:
    """Assert that Soft-CARE with blend=0 matches CARE on every score, order, and rank."""
    if len(care_ranked) != len(blend0_ranked):
        raise AssertionError(
            f"CARE vs blend=0 length mismatch for {case_id} ({profile_name}): "
            f"{len(care_ranked)} vs {len(blend0_ranked)}"
        )
    for idx, (c_item, b_item) in enumerate(zip(care_ranked, blend0_ranked)):
        if c_item.service != b_item.service:
            raise AssertionError(
                f"CARE vs blend=0 service order mismatch at index {idx} for {case_id} "
                f"({profile_name}): {c_item.service} vs {b_item.service}"
            )
        if not math.isclose(
            c_item.suspiciousness_score,
            b_item.suspiciousness_score,
            rel_tol=0.0,
            abs_tol=tie_tolerance,
        ):
            raise AssertionError(
                f"CARE vs blend=0 score mismatch on {c_item.service} for {case_id} "
                f"({profile_name}): {c_item.suspiciousness_score} vs {b_item.suspiciousness_score}"
            )
        if (
            c_item.worst_case_rank != b_item.worst_case_rank
            or c_item.dense_rank != b_item.dense_rank
            or c_item.tied_service_count != b_item.tied_service_count
        ):
            raise AssertionError(
                f"CARE vs blend=0 rank mismatch on {c_item.service} for {case_id} "
                f"({profile_name}): {(c_item.worst_case_rank, c_item.dense_rank, c_item.tied_service_count)} "
                f"vs {(b_item.worst_case_rank, b_item.dense_rank, b_item.tied_service_count)}"
            )


def _profile_from_protocol(protocol_section: dict[str, Any], name: str) -> CareProfile:
    """Resolve CareProfile from src/care_rca/config and assert frozen protocol fields match."""
    base = get_profile(name)
    checks = {
        "baseline_mode": base.baseline_mode,
        "std_floor_mode": base.std_floor_mode,
        "community_heuristic_traversal": base.community_heuristic_traversal,
        "normal_edge_weight_mode": base.normal_edge_weight_mode,
        "spectrum_counting_mode": base.spectrum_non_coverage_mode,
        "th1": base.th1,
        "th2": base.th2,
    }
    for key, actual_val in checks.items():
        if protocol_section[key] != actual_val:
            raise ValueError(
                f"Frozen protocol mismatch for {name}.{key}: protocol={protocol_section[key]} vs {actual_val}"
            )
    return base


def _soft_care_params_for_method(
    method_id: str,
    prof_cfg: dict[str, Any],
) -> SoftCareParams:
    """Build frozen SoftCareParams matching protocol config without altering calibration."""
    if method_id == "care_blend_0":
        blend_val = 0.0
    elif method_id == "soft_care_frozen":
        blend_val = float(prof_cfg["blend"])
    elif method_id == "severity_only":
        blend_val = 1.0
    else:
        raise ValueError(f"Unsupported Soft-CARE method_id: {method_id}")

    return SoftCareParams(
        blend=blend_val,
        midpoint=float(prof_cfg["midpoint"]),
        steepness=float(prof_cfg["steepness"]),
        evidence_severity_source=prof_cfg["evidence_severity_source"],
        severity_mode=prof_cfg["severity_mode"],
    )


def _serialize_case_evaluation(
    ev: CaseEvaluation,
    cluster_mode: str,
    status: str,
    miss_reason: str | None,
    detector_abnormal_traces: int | None,
    care_blend0_parity: bool | None,
) -> dict[str, Any]:
    """Convert CaseEvaluation and diagnostic metadata into JSON-safe checkpoint dict."""
    return {
        "case_id": ev.case_id,
        "cluster_mode": cluster_mode,
        "status": status,
        "miss_reason": miss_reason,
        "is_double_root": ev.is_double_root,
        "trace_count": ev.trace_count,
        "detector_abnormal_traces": detector_abnormal_traces,
        "service_count": ev.service_count,
        "true_root_causes": list(ev.true_root_causes),
        "missing_root_causes": list(ev.missing_root_causes),
        "root_cause_matches": [asdict(match) for match in ev.root_cause_matches],
        "care_blend0_parity_verified": care_blend0_parity,
        "ranked_services": [
            {
                "service": r.service,
                "suspiciousness_score": r.suspiciousness_score,
                "worst_case_rank": r.worst_case_rank,
                "dense_rank": r.dense_rank,
                "tied_service_count": r.tied_service_count,
            }
            for r in ev.ranked_services
        ],
    }


def _reconstruct_case_evaluation(record: dict[str, Any]) -> CaseEvaluation:
    """Reconstruct CaseEvaluation from a saved case record for summarize_evaluations."""
    from care_rca.evaluation import RootCauseMatch

    matches = tuple(RootCauseMatch(**m) for m in record["root_cause_matches"])
    ranked = tuple(
        RankedService(
            service=r["service"],
            suspiciousness_score=r["suspiciousness_score"],
            worst_case_rank=r["worst_case_rank"],
            dense_rank=r["dense_rank"],
            tied_service_count=r["tied_service_count"],
            spectrum=None,
        )
        for r in record["ranked_services"]
    )
    return CaseEvaluation(
        case_id=record["case_id"],
        category="dataset_b",
        is_double_root=bool(record["is_double_root"]),
        trace_count=int(record["trace_count"]),
        abnormal_trace_count=0,
        service_count=int(record["service_count"]),
        true_root_causes=tuple(record["true_root_causes"]),
        missing_root_causes=tuple(record["missing_root_causes"]),
        root_cause_matches=matches,
        ranked_services=ranked,
    )


def evaluate_single_dataset_b_case(
    zip_path: Path,
    case_id: str,
    case_zip_prefix: str,
    cluster_mode: ClusterMode,
    history_stats: dict[tuple[str, str], dict[str, EdgeMetricStats]],
    profiles: dict[str, CareProfile],
    profile_configs: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Run all 4 methods x 2 profiles on one Dataset B case using src/care_rca functions."""
    t_case = time.perf_counter()
    results_by_profile: dict[str, dict[str, Any]] = {}

    try:
        loaded_case = load_dataset_b_case_from_zip(
            zip_path,
            case_id,
            case_zip_prefix=case_zip_prefix,
            cluster_mode=cluster_mode,
        )
        root_cause_present = all(
            rc in loaded_case.summary.services for rc in loaded_case.summary.true_root_causes
        )
        prepared = prepare_soft_care_case(
            loaded_case,
            history_stats=history_stats,
            ranking_profiles=(profiles["authors"], profiles["paper"]),
            evidence_sources=("paper",),
        )

        for profile_name, profile in profiles.items():
            prof_cfg = profile_configs[profile_name]
            tie_tol = float(prof_cfg["tie_tolerance"])
            risk_factor = str(prof_cfg["risk_factor"])
            det_abn_ids = frozenset(
                tid
                for tid, lbl in prepared.detector_labels_by_profile[profile_name].items()
                if lbl == 1
            )
            det_abn_count = len(det_abn_ids)

            care_res = run_care_case(
                loaded_case,
                history_stats=history_stats,
                profile=profile,
                risk_factor=risk_factor,  # type: ignore[arg-type]
                trace_label_source="detector",
                tie_tolerance=tie_tol,
            )
            sbfl_spec = compute_trace_spectrum(loaded_case.invocations, set(det_abn_ids))
            sbfl_ranked = rank_services(sbfl_spec, tie_tolerance=tie_tol)

            blend0_res = run_soft_care_detailed_from_prepared(
                prepared,
                ranking_profile=profile,
                params=_soft_care_params_for_method("care_blend_0", prof_cfg),
                risk_factor=risk_factor,  # type: ignore[arg-type]
                trace_label_source="detector",
                tie_tolerance=tie_tol,
            )
            # Required invariant: Soft-CARE blend=0 must match CARE scores and ranks identically.
            assert_care_blend_zero_parity(
                care_res.ranked_services,
                blend0_res.case_result.ranked_services,
                case_id=case_id,
                profile_name=profile_name,
                tie_tolerance=tie_tol,
            )

            soft_res = run_soft_care_detailed_from_prepared(
                prepared,
                ranking_profile=profile,
                params=_soft_care_params_for_method("soft_care_frozen", prof_cfg),
                risk_factor=risk_factor,  # type: ignore[arg-type]
                trace_label_source="detector",
                tie_tolerance=tie_tol,
            )
            sev_res = run_soft_care_detailed_from_prepared(
                prepared,
                ranking_profile=profile,
                params=_soft_care_params_for_method("severity_only", prof_cfg),
                risk_factor=risk_factor,  # type: ignore[arg-type]
                trace_label_source="detector",
                tie_tolerance=tie_tol,
            )

            method_rankings = {
                "plain_sbfl": sbfl_ranked,
                "care_blend_0": blend0_res.case_result.ranked_services,
                "soft_care_frozen": soft_res.case_result.ranked_services,
                "severity_only": sev_res.case_result.ranked_services,
            }

            profile_records: dict[str, Any] = {}
            for method_id, ranked_list in method_rankings.items():
                ev = evaluate_case(loaded_case.summary, ranked_list)
                miss_reason = None
                status = "ok"
                if ev.missing_root_causes:
                    status = "miss"
                    miss_reason = (
                        "root_cause_absent_from_services"
                        if not root_cause_present
                        else "root_cause_absent_from_ranked_services"
                    )
                profile_records[method_id] = _serialize_case_evaluation(
                    ev=ev,
                    cluster_mode=cluster_mode,
                    status=status,
                    miss_reason=miss_reason,
                    detector_abnormal_traces=det_abn_count,
                    care_blend0_parity=True if method_id == "care_blend_0" else None,
                )
            results_by_profile[profile_name] = profile_records

        return {
            "case_id": case_id,
            "cluster_mode": cluster_mode,
            "status": "ok",
            "failure_reason": None,
            "runtime_seconds": round(time.perf_counter() - t_case, 3),
            "profiles": results_by_profile,
        }
    except (AssertionError, MemoryError):
        raise
    except Exception as exc:
        failure_msg = f"case_execution_error: {type(exc).__name__}: {exc}"
        fallback_summary = FaultCaseSummary(
            case_id=case_id,
            category="dataset_b",
            trace_count=0,
            abnormal_trace_count=0,
            services=(),
            metrics=("latency",),
            true_root_causes=parse_dataset_b_root_causes(case_id),
        )
        failed_eval = evaluate_case(fallback_summary, [])
        for profile_name in profiles:
            results_by_profile[profile_name] = {
                method_id: _serialize_case_evaluation(
                    ev=failed_eval,
                    cluster_mode=cluster_mode,
                    status="failed",
                    miss_reason=failure_msg,
                    detector_abnormal_traces=None,
                    care_blend0_parity=None,
                )
                for method_id in METHOD_ORDER
            }
        return {
            "case_id": case_id,
            "cluster_mode": cluster_mode,
            "status": "failed",
            "failure_reason": failure_msg,
            "runtime_seconds": round(time.perf_counter() - t_case, 3),
            "profiles": results_by_profile,
        }
    finally:
        gc.collect()


def _aggregate_subset(
    case_payloads: list[dict[str, Any]],
    profile_name: str,
    method_id: str,
) -> dict[str, Any]:
    """Compute R@K, MAR, hit counts, and 95% bootstrap CIs matching Dataset A."""
    evals: list[CaseEvaluation] = []
    miss_details: list[dict[str, Any]] = []
    for payload in case_payloads:
        rec = payload["profiles"][profile_name][method_id]
        ev = _reconstruct_case_evaluation(rec)
        evals.append(ev)
        if rec["status"] != "ok":
            miss_details.append(
                {
                    "case_id": rec["case_id"],
                    "status": rec["status"],
                    "reason": rec["miss_reason"],
                }
            )

    summary = summarize_evaluations(evals)["single_root"]
    out: dict[str, Any] = {
        "n_cases": len(evals),
        "failed_or_missing_cases": miss_details,
    }
    for rank_key, rank_field in (("worst_case", "worst_case_rank"), ("dense", "dense_rank")):
        metrics_block = summary[rank_key]
        r1_vec: list[float] = []
        r3_vec: list[float] = []
        r5_vec: list[float] = []
        mar_vec: list[float] = []
        for ev in evals:
            match = ev.root_cause_matches[0]
            rank_val = match.worst_case_rank if rank_field == "worst_case_rank" else match.dense_rank
            r1_vec.append(1.0 if (rank_val is not None and rank_val <= 1) else 0.0)
            r3_vec.append(1.0 if (rank_val is not None and rank_val <= 3) else 0.0)
            r5_vec.append(1.0 if (rank_val is not None and rank_val <= 5) else 0.0)
            if rank_val is not None:
                mar_vec.append(float(rank_val))

        ci_block = {
            "recall_at_1": compute_paired_bootstrap_ci(r1_vec, num_resamples=10_000, seed=2026),
            "recall_at_3": compute_paired_bootstrap_ci(r3_vec, num_resamples=10_000, seed=2026),
            "recall_at_5": compute_paired_bootstrap_ci(r5_vec, num_resamples=10_000, seed=2026),
            "mar": (
                compute_paired_bootstrap_ci(mar_vec, num_resamples=10_000, seed=2026)
                if mar_vec
                else None
            ),
        }
        out[rank_key] = {
            **metrics_block,
            "hits": {
                "at_1": int(sum(r1_vec)),
                "at_3": int(sum(r3_vec)),
                "at_5": int(sum(r5_vec)),
            },
            "bootstrap_95_ci": ci_block,
        }
    return out


def _build_run_summary(
    run_id: str,
    case_payloads_by_id: dict[str, dict[str, Any]],
    primary_ids: list[str],
    all_ids: list[str],
) -> dict[str, Any]:
    """Build N=25 primary and N=33 separate aggregate tables for one run."""
    sets_out: dict[str, Any] = {}
    for set_label, subset_ids in (("n25_primary", primary_ids), ("n33_all", all_ids)):
        subset_payloads = [case_payloads_by_id[cid] for cid in subset_ids]
        by_profile: dict[str, Any] = {}
        for profile_name in ("authors", "paper"):
            by_profile[profile_name] = {
                method_id: _aggregate_subset(subset_payloads, profile_name, method_id)
                for method_id in METHOD_ORDER
            }
        sets_out[set_label] = by_profile

    per_case_summary = {
        cid: {
            "status": case_payloads_by_id[cid]["status"],
            "cluster_mode": case_payloads_by_id[cid]["cluster_mode"],
            "failure_reason": case_payloads_by_id[cid]["failure_reason"],
            "profiles": case_payloads_by_id[cid]["profiles"],
        }
        for cid in all_ids
    }
    return {"run_id": run_id, "aggregates": sets_out, "cases": per_case_summary}


def _format_markdown_report(
    metadata: dict[str, Any],
    primary_run: dict[str, Any],
    secondary_runs: dict[str, dict[str, Any]],
) -> str:
    """Format primary and secondary Dataset B ranking results into markdown tables."""
    lines = [
        "# Dataset B Out-of-Sample Localization Report",
        "",
        f"- **Git commit:** `{metadata['git_commit']}` (`dirty={metadata['git_dirty']}`)",
        f"- **Protocol:** `{metadata['protocol_path']}` (SHA-256 `{metadata['protocol_sha256']}`)",
        f"- **Archive MD5 (`B.zip`):** `{metadata['archive_md5']}`",
        f"- **History cache:** `{metadata['history_cache_path']}` (`edge_count={metadata['history_cache_edge_count']}`, `rebuilt={metadata['history_cache_rebuilt']}`)",
        f"- **Miss & bootstrap rule:** {metadata['miss_and_bootstrap_rule']}",
        f"- **Peak RAM:** `{metadata['peak_memory_mb']:.2f} MB` | **Runtime:** `{metadata['runtime_seconds']:.2f}s`",
        "",
    ]

    all_runs = [("primary_full", primary_run)] + [
        (run_id, secondary_runs[run_id])
        for run_id in ("cluster_1_only_15_to_25", "cluster_2_only_15_to_25")
    ]
    for run_id, run_block in all_runs:
        lines.append(f"## Run: `{run_id}`")
        lines.append("")
        for set_label in ("n25_primary", "n33_all"):
            lines.append(f"### Set `{set_label}`")
            lines.append("")
            lines.append(
                "| Profile | Method | Hits@1 (R@1 [95% CI]) | R@3 [95% CI] | R@5 [95% CI] | MAR [95% CI] (Obs) | Dense R@1 |"
            )
            lines.append("| --- | --- | --- | --- | --- | --- | ---: |")
            for profile_name in ("authors", "paper"):
                for method_id in METHOD_ORDER:
                    agg = run_block["aggregates"][set_label][profile_name][method_id]
                    wc = agg["worst_case"]
                    dn = agg["dense"]
                    ci = wc["bootstrap_95_ci"]
                    mar_str = (
                        f"{wc['observable_only']['mar']:.3f} [{ci['mar']['ci_low']:.3f}, {ci['mar']['ci_high']:.3f}]"
                        if wc["observable_only"]["mar"] is not None and ci["mar"] is not None
                        else "None"
                    )
                    lines.append(
                        f"| `{profile_name}` | `{method_id}` | "
                        f"{wc['hits']['at_1']}/{agg['n_cases']} ({wc['all_cases']['recall_at_1']*100:.1f}% "
                        f"[{ci['recall_at_1']['ci_low']*100:.1f}%, {ci['recall_at_1']['ci_high']*100:.1f}%]) | "
                        f"{wc['all_cases']['recall_at_3']*100:.1f}% [{ci['recall_at_3']['ci_low']*100:.1f}%, {ci['recall_at_3']['ci_high']*100:.1f}%] | "
                        f"{wc['all_cases']['recall_at_5']*100:.1f}% [{ci['recall_at_5']['ci_low']*100:.1f}%, {ci['recall_at_5']['ci_high']*100:.1f}%] | "
                        f"{mar_str} ({wc['observable_cases']}/{wc['total_cases']}) | "
                        f"{dn['all_cases']['recall_at_1']*100:.1f}% |"
                    )
            lines.append("")
    return "\n".join(lines)


def run_dataset_b_ranking_pipeline(
    protocol_path: Path,
    output_primary_json: Path,
    output_secondary_json: Path,
    output_report_md: Path,
    checkpoint_root: Path,
    expected_edge_count: int | None = 34,
    force_rebuild_cache: bool = False,
    archive_path_override: Path | None = None,
    cache_path_override: Path | None = None,
    expected_md5_override: str | None = None,
    git_commit_override: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Execute the Dataset B primary and secondary ranking runs with versioned checkpoints."""
    t0 = time.perf_counter()
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    protocol_sha256 = _sha256_file(protocol_path)

    zip_path = archive_path_override or Path(protocol["archive_path"])
    case_prefix = str(protocol["case_zip_prefix"])
    hist_entry = str(protocol["historical_zip_entry"])
    cache_path = cache_path_override or Path(
        protocol["memory_and_streaming_constraints"]["history_cache_path"]
    )
    max_ram_gb = float(protocol["memory_and_streaming_constraints"]["max_peak_ram_gb"])

    actual_md5 = _md5_file(zip_path)
    expected_md5 = expected_md5_override if expected_md5_override is not None else str(protocol["archive_md5"])
    if expected_md5 and actual_md5 != expected_md5:
        raise ValueError(f"Archive MD5 mismatch for {zip_path}: got {actual_md5}, expected {expected_md5}")

    rebuilt_cache = force_rebuild_cache or not cache_path.is_file()
    if cache_path.is_file() and not force_rebuild_cache:
        existing_payload = json.loads(cache_path.read_text(encoding="utf-8"))
        valid_cache, _ = validate_history_cache_payload(
            existing_payload, expected_edge_count=expected_edge_count
        )
        if not valid_cache:
            rebuilt_cache = True

    history_stats = load_or_build_dataset_b_history_cache(
        zip_path=zip_path,
        cache_path=cache_path,
        historical_entry=hist_entry,
        expected_edge_count=expected_edge_count,
        force_rebuild=force_rebuild_cache,
    )
    cache_sha256 = _sha256_file(cache_path)

    git_commit, git_dirty = _get_git_metadata(_REPO_ROOT)
    if git_commit_override is not None:
        git_commit = git_commit_override
    code_digest = compute_code_digest(_REPO_ROOT)
    checkpoint_key = build_checkpoint_key(
        git_commit=git_commit,
        protocol_sha256=protocol_sha256,
        code_digest=code_digest,
        history_cache_sha256=cache_sha256,
    )
    active_checkpoint_dir = checkpoint_root / checkpoint_key
    active_checkpoint_dir.mkdir(parents=True, exist_ok=True)

    profiles = {
        "authors": _profile_from_protocol(protocol["frozen_profiles"]["authors"], "authors"),
        "paper": _profile_from_protocol(protocol["frozen_profiles"]["paper"], "paper"),
    }
    profile_configs = {
        "authors": protocol["frozen_profiles"]["authors"],
        "paper": protocol["frozen_profiles"]["paper"],
    }

    primary_ids = list(protocol["primary_case_ids_n25"])
    remaining_ids = list(protocol["remaining_case_ids_n8"])
    all_ids = primary_ids + remaining_ids

    all_run_payloads: dict[str, dict[str, dict[str, Any]]] = {}
    for run_id, cluster_mode in RUN_MODES:
        run_case_map: dict[str, dict[str, Any]] = {}
        run_ckpt_dir = active_checkpoint_dir / run_id
        run_ckpt_dir.mkdir(parents=True, exist_ok=True)

        for idx, case_id in enumerate(all_ids, start=1):
            if cluster_mode != "all" and case_id not in TWO_CLUSTER_CASES:
                # Re-use unchanged primary result directly for single-cluster cases.
                run_case_map[case_id] = all_run_payloads["primary_full"][case_id]
                continue

            ckpt_file = run_ckpt_dir / f"{case_id}.json"
            if ckpt_file.is_file():
                cached_case = json.loads(ckpt_file.read_text(encoding="utf-8"))
                if (
                    cached_case.get("checkpoint_key") == checkpoint_key
                    and cached_case.get("case_id") == case_id
                    and cached_case.get("cluster_mode") == cluster_mode
                ):
                    run_case_map[case_id] = cached_case["payload"]
                    continue

            case_payload = evaluate_single_dataset_b_case(
                zip_path=zip_path,
                case_id=case_id,
                case_zip_prefix=case_prefix,
                cluster_mode=cluster_mode,
                history_stats=history_stats,
                profiles=profiles,
                profile_configs=profile_configs,
            )
            tmp_ckpt = ckpt_file.with_suffix(".json.tmp")
            tmp_ckpt.write_text(
                json.dumps(
                    {
                        "checkpoint_key": checkpoint_key,
                        "git_commit": git_commit,
                        "protocol_sha256": protocol_sha256,
                        "case_id": case_id,
                        "cluster_mode": cluster_mode,
                        "payload": case_payload,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            tmp_ckpt.replace(ckpt_file)
            run_case_map[case_id] = case_payload

            peak_mb = _enforce_memory_guard(max_ram_gb, f"{run_id}/{case_id}")
            print(
                f"[{run_id}] {idx}/{len(all_ids)} {case_id} ({case_payload['status']}, "
                f"{case_payload['runtime_seconds']:.2f}s, peak={peak_mb:.1f}MB)",
                flush=True,
            )
        all_run_payloads[run_id] = run_case_map

    peak_final_mb = _enforce_memory_guard(max_ram_gb, "final")
    metadata = {
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "code_digest": code_digest,
        "checkpoint_key": checkpoint_key,
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "archive_path": str(zip_path),
        "archive_md5": actual_md5,
        "history_cache_path": str(cache_path),
        "history_cache_sha256": cache_sha256,
        "history_cache_edge_count": len(history_stats),
        "history_cache_built_by_verified": True,
        "history_cache_rebuilt": rebuilt_cache,
        "miss_and_bootstrap_rule": MISS_AND_BOOTSTRAP_RULE,
        "runtime_seconds": round(time.perf_counter() - t0, 2),
        "peak_memory_mb": round(peak_final_mb, 2),
    }

    primary_summary = _build_run_summary(
        "primary_full", all_run_payloads["primary_full"], primary_ids, all_ids
    )
    secondary_summaries = {
        run_id: _build_run_summary(run_id, all_run_payloads[run_id], primary_ids, all_ids)
        for run_id in ("cluster_1_only_15_to_25", "cluster_2_only_15_to_25")
    }

    primary_output = {"metadata": metadata, **primary_summary}
    secondary_output = {"metadata": metadata, "secondary_runs": secondary_summaries}

    for target_path, obj in ((output_primary_json, primary_output), (output_secondary_json, secondary_output)):
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
        tmp_path.replace(target_path)

    output_report_md.parent.mkdir(parents=True, exist_ok=True)
    output_report_md.write_text(
        _format_markdown_report(metadata, primary_summary, secondary_summaries),
        encoding="utf-8",
    )
    return primary_output, secondary_output


def parse_args() -> argparse.Namespace:
    """Parse CLI options for the Dataset B ranking runner."""
    parser = argparse.ArgumentParser(description="Run Dataset B primary and secondary rankings.")
    parser.add_argument("--protocol", type=Path, default=Path("configs/dataset_b_protocol.json"))
    parser.add_argument(
        "--output-primary-json",
        type=Path,
        default=Path("results/dataset_b_ranking_primary.json"),
    )
    parser.add_argument(
        "--output-secondary-json",
        type=Path,
        default=Path("results/dataset_b_ranking_secondary.json"),
    )
    parser.add_argument(
        "--output-report-md",
        type=Path,
        default=Path("results/dataset_b_ranking_report.md"),
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("data/processed/dataset_b_ranking_checkpoints"),
    )
    parser.add_argument("--rebuild-history-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for Dataset B localization ranking."""
    args = parse_args()
    run_dataset_b_ranking_pipeline(
        protocol_path=args.protocol,
        output_primary_json=args.output_primary_json,
        output_secondary_json=args.output_secondary_json,
        output_report_md=args.output_report_md,
        checkpoint_root=args.checkpoint_root,
        force_rebuild_cache=args.rebuild_history_cache,
    )


if __name__ == "__main__":
    main()
