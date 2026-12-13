"""Export blind per-incident dashboard payloads from saved held-out evaluation cases."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
import pandas as pd
import psutil

from care_rca.config import get_profile
from care_rca.dashboard_data import compute_top_k_agreement, format_rank_change
from care_rca.data_loader import load_fault_case
from care_rca.evaluation import evaluate_case
from care_rca.heldout_eval import extract_fault_type
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.noise import flip_trace_labels
from care_rca.sbfl import DEFAULT_TIE_TOLERANCE
from care_rca.soft_care import (
    PreparedSoftCareCase,
    SoftCareDetailedResult,
    SoftCareParams,
    compute_logistic_evidence,
    prepare_soft_care_case,
    run_soft_care_detailed_from_prepared,
)
from care_rca.split import load_dataset_split

DASHBOARD_CONDITIONS: tuple[dict[str, Any], ...] = (
    {
        "condition_id": "clean_0",
        "title": "0% noise (clean dataset labels)",
        "label_description": "Clean dataset_label (0% synthetic flips; NOT a real detector)",
        "is_real_detector": False,
        "noise_rate": 0.0,
        "seed": 101,
    },
    {
        "condition_id": "noise_10",
        "title": "10% label noise (seed 101)",
        "label_description": "dataset_label with 10% synthetic random flips (seed 101; NOT a real detector)",
        "is_real_detector": False,
        "noise_rate": 0.10,
        "seed": 101,
    },
    {
        "condition_id": "noise_20",
        "title": "20% label noise (seed 101)",
        "label_description": "dataset_label with 20% synthetic random flips (seed 101; NOT a real detector)",
        "is_real_detector": False,
        "noise_rate": 0.20,
        "seed": 101,
    },
    {
        "condition_id": "noise_30",
        "title": "30% label noise (seed 101)",
        "label_description": "dataset_label with 30% synthetic random flips (seed 101; NOT a real detector)",
        "is_real_detector": False,
        "noise_rate": 0.30,
        "seed": 101,
    },
    {
        "condition_id": "real_authors",
        "title": "Real Stage 1 detector (authors)",
        "label_description": "Real Stage 1 detector_label (authors profile)",
        "is_real_detector": True,
        "noise_rate": None,
        "seed": None,
    },
)


def _get_peak_memory_mb() -> float:
    """Return process peak working set in MB."""
    info = psutil.Process().memory_info()
    return getattr(info, "peak_wset", info.rss) / (1024 * 1024)


def _save_atomic_json(target: Path, payload: dict[str, Any], compact: bool = False) -> None:
    """Write JSON atomically via temp file replacement."""
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(".json.tmp")
    text = (
        json.dumps(payload, separators=(",", ":"))
        if compact
        else json.dumps(payload, indent=2)
    )
    tmp_path.write_text(text, encoding="utf-8")
    tmp_path.replace(target)


def _rank_dominant_metrics(
    annotated: pd.DataFrame,
    metric_names: tuple[str, ...],
    labels_by_trace: dict[str, int],
) -> list[str]:
    """Identify telemetry metrics showing the largest shift on flagged vs unflagged traces."""
    if annotated.empty or not metric_names:
        return []
    trace_flags = annotated["trace_id"].astype(str).map(labels_by_trace).fillna(0).to_numpy(dtype=int)
    abn_mask = trace_flags == 1
    norm_mask = trace_flags == 0
    if not abn_mask.any() or not norm_mask.any():
        return []

    metric_shifts: list[tuple[float, str]] = []
    for metric_name in metric_names:
        if metric_name not in annotated.columns:
            continue
        values = pd.to_numeric(annotated[metric_name], errors="coerce").to_numpy(dtype=float)
        abn_vals = values[abn_mask & np.isfinite(values)]
        norm_vals = values[norm_mask & np.isfinite(values)]
        if abn_vals.size == 0 or norm_vals.size == 0:
            continue
        norm_std = max(float(np.std(norm_vals)), 1e-6)
        shift = abs(float(np.mean(abn_vals)) - float(np.mean(norm_vals))) / norm_std
        if shift > 0.25:
            metric_shifts.append((shift, metric_name))

    metric_shifts.sort(key=lambda pair: (-pair[0], pair[1]))
    return [name for _, name in metric_shifts[:4]]


def _summarize_trace_evidence(
    annotated: pd.DataFrame,
    metric_names: tuple[str, ...],
    labels_by_trace: dict[str, int],
    soft_detail: SoftCareDetailedResult,
    midpoint: float,
    steepness: float,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Build blind incident overview stats and top anomalous trace evidence rows."""
    ev_severities = soft_detail.evidence_mean_severity_by_trace
    trace_weights = soft_detail.case_result.trace_abnormal_weights

    unique_traces = list(labels_by_trace.keys())
    all_ev_scores = [
        compute_logistic_evidence(ev_severities.get(tid, 1.0), midpoint, steepness)
        for tid in unique_traces
    ]
    sev_values = [float(ev_severities.get(tid, 1.0)) for tid in unique_traces]
    hist_counts, _ = np.histogram(all_ev_scores, bins=np.linspace(0.0, 1.0, 11))

    # Identify top observed edge by anomaly severity without exposing any filename/case metadata.
    max_edge_row = None
    if not annotated.empty and "anomaly_severity" in annotated.columns:
        best_idx = int(annotated["anomaly_severity"].idxmax())
        row = annotated.loc[best_idx]
        max_edge_row = {
            "source": str(row["source"]),
            "target": str(row["target"]),
            "max_severity": round(float(row["anomaly_severity"]), 3),
        }

    dominant_metrics = _rank_dominant_metrics(annotated, metric_names, labels_by_trace)

    # Build top-8 trace samples ordered by descending Soft-CARE evidence & severity.
    trace_groups: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"hops": 0, "best_sev": -1.0, "best_edge": ""}
    )
    for tid_raw, src_raw, dst_raw, sev_raw in annotated[
        ["trace_id", "source", "target", "anomaly_severity"]
    ].itertuples(index=False, name=None):
        tid = str(tid_raw)
        entry = trace_groups[tid]
        entry["hops"] += 1
        sev_f = float(sev_raw)
        if sev_f > entry["best_sev"]:
            entry["best_sev"] = sev_f
            entry["best_edge"] = f"{src_raw} -> {dst_raw}"

    ranked_tids = sorted(
        unique_traces,
        key=lambda tid: (-float(ev_severities.get(tid, 1.0)), -float(trace_weights.get(tid, 0.0)), tid),
    )
    trace_samples: list[dict[str, Any]] = []
    for idx, tid in enumerate(ranked_tids[:8], start=1):
        mean_sev = float(ev_severities.get(tid, 1.0))
        trace_samples.append(
            {
                "trace_label": f"Trace #{idx}",
                "hop_count": int(trace_groups[tid]["hops"]),
                "input_label": int(labels_by_trace[tid]),
                "mean_severity": round(mean_sev, 3),
                "evidence_score": round(compute_logistic_evidence(mean_sev, midpoint, steepness), 4),
                "soft_weight": round(float(trace_weights.get(tid, 0.0)), 4),
                "top_edge": trace_groups[tid]["best_edge"],
            }
        )

    overview = {
        "total_traces": len(unique_traces),
        "flagged_traces": int(sum(1 for lbl in labels_by_trace.values() if lbl == 1)),
        "invocation_count": int(len(annotated)),
        "observed_service_count": int(
            len(set(annotated["source"].astype(str)) | set(annotated["target"].astype(str)))
        ),
        "observed_edge_count": int(len(annotated[["source", "target"]].drop_duplicates())),
        "dominant_metrics": dominant_metrics,
        "median_severity": round(float(np.median(sev_values)), 3) if sev_values else 1.0,
        "p90_severity": round(float(np.quantile(sev_values, 0.90)), 3) if sev_values else 1.0,
        "max_severity": round(float(max(sev_values)), 3) if sev_values else 1.0,
        "evidence_histogram": [int(c) for c in hist_counts.tolist()],
        "top_anomalous_link": max_edge_row,
    }
    return overview, trace_samples


def _build_ranking_rows(
    detail: SoftCareDetailedResult,
    care_ranks_lookup: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """Convert detailed Soft-CARE/CARE outputs to compact JSON ranking rows."""
    rows: list[dict[str, Any]] = []
    for ranked in detail.case_result.ranked_services:
        spec = ranked.spectrum
        row: dict[str, Any] = {
            "service": ranked.service,
            "worst_case_rank": int(ranked.worst_case_rank),
            "dense_rank": int(ranked.dense_rank),
            "tied_service_count": int(ranked.tied_service_count),
            "score": round(float(ranked.suspiciousness_score), 6),
            "o_ef": round(float(spec.o_ef), 4),
            "o_nf": round(float(spec.o_nf), 4),
            "o_ep": round(float(spec.o_ep), 4),
            "o_np": round(float(spec.o_np), 4),
            "abnormal_importance": round(float(detail.abnormal_node_scores.get(ranked.service, 0.0)), 6),
            "normal_importance": round(float(detail.normal_node_scores.get(ranked.service, 0.0)), 6),
        }
        if care_ranks_lookup is not None:
            row["rank_change_vs_care"] = format_rank_change(
                care_ranks_lookup.get(ranked.service), int(ranked.worst_case_rank)
            )
        rows.append(row)
    return rows


def _build_graph_payload(
    annotated: pd.DataFrame,
    care_detail: SoftCareDetailedResult,
    soft_detail: SoftCareDetailedResult,
) -> dict[str, Any]:
    """Extract combined directed call graph nodes and edges for CARE and Soft-CARE."""
    care_lookup = {entry.service: entry for entry in care_detail.case_result.ranked_services}
    soft_lookup = {entry.service: entry for entry in soft_detail.case_result.ranked_services}
    all_services = sorted(set(care_lookup.keys()) | set(soft_lookup.keys()))

    nodes = [
        {
            "service": svc,
            "care_rank": int(care_lookup[svc].worst_case_rank) if svc in care_lookup else None,
            "soft_rank": int(soft_lookup[svc].worst_case_rank) if svc in soft_lookup else None,
            "care_score": round(float(care_lookup[svc].suspiciousness_score), 6) if svc in care_lookup else 0.0,
            "soft_score": round(float(soft_lookup[svc].suspiciousness_score), 6) if svc in soft_lookup else 0.0,
            "care_abn_importance": round(float(care_detail.abnormal_node_scores.get(svc, 0.0)), 6),
            "soft_abn_importance": round(float(soft_detail.abnormal_node_scores.get(svc, 0.0)), 6),
        }
        for svc in all_services
    ]

    edge_agg: dict[tuple[str, str], dict[str, Any]] = {}
    for src_raw, dst_raw, sev_raw in annotated[
        ["source", "target", "anomaly_severity"]
    ].itertuples(index=False, name=None):
        pair = (str(src_raw), str(dst_raw))
        rec = edge_agg.setdefault(pair, {"calls": 0, "max_sev": 0.0})
        rec["calls"] += 1
        rec["max_sev"] = max(rec["max_sev"], float(sev_raw))

    def _edge_weight(scg: Any, src: str, dst: str) -> float:
        if scg.has_edge(src, dst):
            return round(float(scg[src][dst].get("weight", 0.0)), 4)
        return 0.0

    edges = [
        {
            "source": src,
            "target": dst,
            "raw_calls": rec["calls"],
            "max_severity": round(rec["max_sev"], 3),
            "care_abn_weight": _edge_weight(care_detail.graphs.abnormal_scg, src, dst),
            "soft_abn_weight": _edge_weight(soft_detail.graphs.abnormal_scg, src, dst),
            "care_norm_weight": _edge_weight(care_detail.graphs.normal_scg, src, dst),
            "soft_norm_weight": _edge_weight(soft_detail.graphs.normal_scg, src, dst),
        }
        for (src, dst), rec in sorted(edge_agg.items())
    ]
    return {"nodes": nodes, "edges": edges}


def export_one_incident(
    prepared: PreparedSoftCareCase,
    incident_id: str,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    """Run CARE and frozen Soft-CARE across the 5 dashboard conditions for one held-out case."""
    frozen = protocol["frozen_soft_care_config"]
    profile = get_profile(frozen["ranking_profile"])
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

    annotated = prepared.annotated_by_profile[profile.name]
    conditions_out: dict[str, Any] = {}

    for cond in DASHBOARD_CONDITIONS:
        cid = prepared.summary.case_id
        if cond["is_real_detector"]:
            labels = prepared.detector_labels_by_profile[profile.name]
        else:
            labels = flip_trace_labels(
                prepared.dataset_labels_by_trace,
                float(cond["noise_rate"]),
                int(cond["seed"]),
                cid,
            )

        care_detail = run_soft_care_detailed_from_prepared(
            prepared,
            profile,
            care_params,
            risk_factor=frozen["risk_factor"],
            custom_trace_labels=labels,
            tie_tolerance=DEFAULT_TIE_TOLERANCE,
        )
        soft_detail = run_soft_care_detailed_from_prepared(
            prepared,
            profile,
            soft_params,
            risk_factor=frozen["risk_factor"],
            custom_trace_labels=labels,
            tie_tolerance=DEFAULT_TIE_TOLERANCE,
        )

        care_rows = _build_ranking_rows(care_detail)
        care_rank_lookup = {row["service"]: row["worst_case_rank"] for row in care_rows}
        soft_rows = _build_ranking_rows(soft_detail, care_ranks_lookup=care_rank_lookup)
        overview, trace_samples = _summarize_trace_evidence(
            annotated,
            prepared.summary.metrics,
            labels,
            soft_detail,
            float(frozen["midpoint"]),
            float(frozen["steepness"]),
        )
        graph_payload = _build_graph_payload(annotated, care_detail, soft_detail)
        agreement = compute_top_k_agreement(care_rows, soft_rows, cutoff=3)

        conditions_out[cond["condition_id"]] = {
            **cond,
            "overview": overview,
            "agreement": agreement,
            "trace_samples": trace_samples,
            "ranking_care": care_rows,
            "ranking_soft_care": soft_rows,
            "graph": graph_payload,
        }

    return {"incident_id": incident_id, "conditions": conditions_out}


def main() -> None:
    """Stream all 140 held-out cases once and write blinded dashboard JSON artifacts."""
    parser = argparse.ArgumentParser(description="Export blinded dashboard data for Part 7.")
    parser.add_argument("--protocol", type=Path, default=Path("configs/part6_heldout_protocol.json"))
    parser.add_argument("--uninjection-dir", type=Path, default=Path("data/raw/A/uninjection"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/processed/history_cache"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/dashboard"))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    split = load_dataset_split(Path(protocol["split_path"]))
    eval_entries = sorted(split.evaluation, key=lambda entry: entry.case_id)

    # Shuffle deterministically so INC-001..INC-140 order cannot leak alphabetical root-cause hints.
    shuffled_indices = list(range(len(eval_entries)))
    random.Random(42).shuffle(shuffled_indices)

    profile = get_profile(protocol["frozen_soft_care_config"]["ranking_profile"])
    evidence_profile_name = protocol["frozen_soft_care_config"]["evidence_severity_source"]
    history_caches = load_or_build_all_history_caches(args.uninjection_dir, args.cache_dir)

    incident_index_rows: list[dict[str, Any]] = []
    reveal_secrets: dict[str, Any] = {}

    for seq_idx, entry_idx in enumerate(shuffled_indices, start=1):
        entry = eval_entries[entry_idx]
        incident_id = f"INC-{seq_idx:03d}"
        loaded = load_fault_case(entry.relative_path, entry.category)
        incident_path = args.output_dir / "incidents" / f"{incident_id}.json"

        if args.overwrite or not incident_path.is_file():
            hist = history_caches[infer_layout_for_metrics(loaded.summary.metrics)]
            prepared = prepare_soft_care_case(
                loaded,
                hist,
                ranking_profiles=(profile,),
                evidence_sources=(evidence_profile_name,),
            )
            payload = export_one_incident(prepared, incident_id, protocol)
            _save_atomic_json(incident_path, payload, compact=True)

        # Keep blind index strictly free of case_id, file paths, observables, and root-cause counts.
        incident_index_rows.append({"incident_id": incident_id})

        clean_ev = evaluate_case(loaded.summary, [])
        reveal_secrets[incident_id] = {
            "case_id": loaded.summary.case_id,
            "relative_path": Path(entry.relative_path).as_posix(),
            "category": loaded.summary.category,
            "fault_type": extract_fault_type(loaded.summary.case_id),
            "is_double_root": clean_ev.is_double_root,
            "true_root_causes": list(loaded.summary.true_root_causes),
            "is_observable": loaded.summary.case_id not in set(protocol["unobservable_single_root_cases"]),
        }

        if seq_idx % 20 == 0 or seq_idx == len(shuffled_indices):
            print(
                f"[{seq_idx}/{len(shuffled_indices)}] Exported {incident_id} "
                f"(wall={time.perf_counter()-t0:.1f}s, peak={_get_peak_memory_mb():.1f} MB)",
                flush=True,
            )

    _save_atomic_json(
        args.output_dir / "incident_index.json",
        {
            "conditions": list(DASHBOARD_CONDITIONS),
            "default_condition_id": "clean_0",
            "incidents": incident_index_rows,
        },
    )
    _save_atomic_json(args.output_dir / "reveal_secrets.json", reveal_secrets)

    total_bytes = sum(p.stat().st_size for p in args.output_dir.rglob("*") if p.is_file())
    total_mb = total_bytes / (1024 * 1024)
    print(f"Export complete: {len(incident_index_rows)} incidents, total size = {total_mb:.2f} MB", flush=True)


if __name__ == "__main__":
    main()
