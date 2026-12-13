"""Export per-suspect blind evidence and select 20 blind Part 8 test incidents."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import pandas as pd

from care_rca.config import get_profile
from care_rca.dashboard_data import (
    compute_top_k_agreement,
    format_plain_metric_list,
    normalize_display_service_name,
)
from care_rca.data_loader import load_fault_case
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.noise import flip_trace_labels
from care_rca.anomaly_detection import detect_and_score_invocations

DASHBOARD_DIR = Path("results/dashboard")
HISTORY_UNINJ_DIR = Path("data/raw/A/uninjection")
HISTORY_CACHE_DIR = Path("data/processed/history_cache")
SUSPECT_EVIDENCE_PATH = DASHBOARD_DIR / "suspect_evidence.json"
EVAL_INCIDENTS_CONFIG_PATH = Path("configs/part8_eval_incidents.json")
HUMAN_SCORING_SHEET_PATH = Path("results/part8_human_scoring_sheet.csv")


def _compute_service_link_signals(
    svc_rows: pd.DataFrame,
    metric_names: tuple[str, ...],
    labels_by_trace: dict[str, int],
    edge_history_lookup: dict[tuple[str, str], dict[str, Any]],
) -> tuple[list[str], list[str]]:
    """Compute plain shifted signal names and zero-variance history flags for one suspect."""
    if svc_rows.empty or not metric_names:
        return [], []

    trace_flags = svc_rows["trace_id"].astype(str).map(labels_by_trace).fillna(0).to_numpy(dtype=int)
    abn_mask = trace_flags == 1
    norm_mask = trace_flags == 0

    shifted_raw: list[tuple[float, str]] = []
    if abn_mask.any() and norm_mask.any():
        for metric_name in metric_names:
            if metric_name not in svc_rows.columns:
                continue
            vals = pd.to_numeric(svc_rows[metric_name], errors="coerce").to_numpy(dtype=float)
            abn_vals = vals[abn_mask & np.isfinite(vals)]
            norm_vals = vals[norm_mask & np.isfinite(vals)]
            if abn_vals.size == 0 or norm_vals.size == 0:
                continue
            norm_std = max(float(np.std(norm_vals)), 1e-6)
            shift = abs(float(np.mean(abn_vals)) - float(np.mean(norm_vals))) / norm_std
            if shift > 0.25:
                shifted_raw.append((shift, metric_name))

    shifted_raw.sort(key=lambda item: (-item[0], item[1]))
    shifted_metric_names = [name for _, name in shifted_raw]

    # Check if any observed edge touching this service had zero-variance uninjection history on shifted metrics.
    zero_var_metrics: list[str] = []
    edge_pairs = {
        (str(s), str(t))
        for s, t in svc_rows[["source", "target"]].drop_duplicates().itertuples(index=False, name=None)
    }
    for metric_name in shifted_metric_names:
        for ekey in edge_pairs:
            eh = edge_history_lookup.get(ekey, {})
            stat = eh.get(metric_name)
            if stat is not None and stat.std == 0.0:
                zero_var_metrics.append(metric_name)
                break

    return (
        format_plain_metric_list(shifted_metric_names),
        format_plain_metric_list(zero_var_metrics),
    )


def export_suspect_evidence() -> dict[str, Any]:
    """Build per-(incident, condition) evidence for Soft-CARE top 3 without altering existing results."""
    index_data = json.loads((DASHBOARD_DIR / "incident_index.json").read_text(encoding="utf-8"))
    secrets = json.loads((DASHBOARD_DIR / "reveal_secrets.json").read_text(encoding="utf-8"))
    history_caches = load_or_build_all_history_caches(HISTORY_UNINJ_DIR, HISTORY_CACHE_DIR)
    authors_profile = get_profile("authors")

    evidence_out: dict[str, Any] = {}
    for seq_idx, row in enumerate(index_data["incidents"], start=1):
        inc_id = row["incident_id"]
        sec = secrets[inc_id]
        inc_payload = json.loads((DASHBOARD_DIR / "incidents" / f"{inc_id}.json").read_text(encoding="utf-8"))

        loaded = load_fault_case(Path(sec["relative_path"]), sec["category"])
        inv = loaded.invocations
        hist = history_caches[infer_layout_for_metrics(loaded.summary.metrics)]
        feat = select_affected_metrics(inv, loaded.summary.metrics, hist, th1=authors_profile.th1)
        det = detect_and_score_invocations(
            inv,
            feat.affected_metrics_by_edge,
            history_stats=hist,
            baseline_mode=authors_profile.baseline_mode,
            th2=authors_profile.th2,
            std_floor_mode=authors_profile.std_floor_mode,
        )
        ann = det.annotated_invocations.copy()
        ann["trace_id"] = ann["trace_id"].astype(str)
        ann["source_str"] = ann["source"].astype(str)
        ann["target_str"] = ann["target"].astype(str)

        dataset_labels = {
            str(tid): int(lbl)
            for tid, lbl in ann[["trace_id", "dataset_label"]].itertuples(index=False, name=None)
        }
        detector_labels = {
            str(tid): int(lbl)
            for tid, lbl in ann[["trace_id", "trace_detector_label"]].itertuples(index=False, name=None)
        }

        inc_entry: dict[str, Any] = {}
        for cond in index_data["conditions"]:
            cond_id = cond["condition_id"]
            if cond["is_real_detector"]:
                labels_by_trace = detector_labels
            else:
                labels_by_trace = flip_trace_labels(
                    dataset_labels, float(cond["noise_rate"]), int(cond["seed"]), sec["case_id"]
                )

            cond_json = inc_payload["conditions"][cond_id]
            care_rows = cond_json["ranking_care"]
            soft_rows = cond_json["ranking_soft_care"]
            care_rank_map = {str(r["service"]): int(r["worst_case_rank"]) for r in care_rows}
            soft_top3 = soft_rows[:3]
            care_top1_raw = str(care_rows[0]["service"]) if care_rows else ""
            care_agrees = bool(soft_top3 and care_top1_raw and str(soft_top3[0]["service"]) == care_top1_raw)

            # Determine zero-variance signals across the whole incident's observed edges too.
            all_edges = {
                (s, t)
                for s, t in ann[["source_str", "target_str"]].drop_duplicates().itertuples(index=False, name=None)
            }
            incident_zero_var_raw = [
                m
                for m in cond_json["overview"].get("dominant_metrics", [])
                if any((m in hist.get(ek, {})) and hist[ek][m].std == 0.0 for ek in all_edges)
            ]

            suspect_cards: list[dict[str, Any]] = []
            for srow in soft_top3:
                raw_svc = str(srow["service"])
                svc_mask = (ann["source_str"] == raw_svc) | (ann["target_str"] == raw_svc)
                svc_df = ann.loc[svc_mask]
                svc_tids = set(svc_df["trace_id"].unique())
                flagged_cnt = sum(1 for tid in svc_tids if labels_by_trace.get(tid, 0) == 1)
                normal_cnt = sum(1 for tid in svc_tids if labels_by_trace.get(tid, 0) == 0)
                shifted_plain, zero_var_plain = _compute_service_link_signals(
                    svc_df, loaded.summary.metrics, labels_by_trace, hist
                )

                # Top 2 edges touching this suspect using uniform display names.
                norm_edges = [
                    e
                    for e in cond_json["graph"]["edges"]
                    if str(e["source"]) == raw_svc or str(e["target"]) == raw_svc
                ]
                norm_edges.sort(key=lambda e: (-float(e.get("soft_abn_weight", 0.0)), -int(e.get("raw_calls", 0))))
                top_links = [
                    f"{normalize_display_service_name(str(e['source']))} → "
                    f"{normalize_display_service_name(str(e['target']))} "
                    f"(calls={int(e['raw_calls'])}, abnormal_weight={float(e['soft_abn_weight']):.1f})"
                    for e in norm_edges[:2]
                ]

                suspect_cards.append(
                    {
                        "service": normalize_display_service_name(raw_svc),
                        "soft_care_rank": int(srow["worst_case_rank"]),
                        "soft_care_score": round(float(srow["score"]), 4),
                        "care_rank": care_rank_map.get(raw_svc),
                        "rank_move": str(srow.get("rank_change_vs_care", "— same")),
                        "calls": int(len(svc_df)),
                        "flagged_requests": int(flagged_cnt),
                        "normal_requests": int(normal_cnt),
                        "shifted_signals": shifted_plain,
                        "zero_variance_history_signals": zero_var_plain,
                        "top_links": top_links,
                    }
                )

            overview = cond_json["overview"]
            strongly_abn = int(sum(overview["evidence_histogram"][7:]))
            inc_entry[cond_id] = {
                "condition_title": str(cond["title"]),
                "is_real_detector": bool(cond["is_real_detector"]),
                "total_requests": int(overview["total_traces"]),
                "flagged_requests": int(overview["flagged_traces"]),
                "strongly_abnormal_requests": strongly_abn,
                "care_top1": normalize_display_service_name(care_top1_raw) if care_top1_raw else None,
                "care_agrees_top1": care_agrees,
                "agreement_summary": compute_top_k_agreement(
                    [{"service": normalize_display_service_name(str(r["service"]))} for r in care_rows],
                    [{"service": normalize_display_service_name(str(r["service"]))} for r in soft_rows],
                    cutoff=3,
                )["summary"],
                "incident_shifted_signals": format_plain_metric_list(overview.get("dominant_metrics", [])),
                "incident_zero_variance_signals": format_plain_metric_list(incident_zero_var_raw),
                "soft_care_top3": suspect_cards,
            }

        evidence_out[inc_id] = inc_entry
        if seq_idx % 35 == 0 or seq_idx == len(index_data["incidents"]):
            print(f"[{seq_idx}/{len(index_data['incidents'])}] Exported suspect evidence for {inc_id}", flush=True)

    SUSPECT_EVIDENCE_PATH.write_text(json.dumps(evidence_out, separators=(",", ":")), encoding="utf-8")
    return evidence_out


def select_20_blind_eval_incidents(suspect_evidence: dict[str, Any]) -> dict[str, Any]:
    """Select 20 stratified evaluation pairs strictly from blind telemetry counts (zero secret reads)."""
    rng = random.Random(2026)
    all_ids = sorted(suspect_evidence.keys())
    used_ids: set[str] = set()
    chosen: list[dict[str, Any]] = []

    def _pick(pool: list[str], count: int, stratum_name: str, cond_id: str) -> None:
        avail = [iid for iid in pool if iid not in used_ids]
        rng.shuffle(avail)
        for iid in avail[:count]:
            used_ids.add(iid)
            ev = suspect_evidence[iid][cond_id]
            chosen.append(
                {
                    "incident_id": iid,
                    "condition_id": cond_id,
                    "stratum": stratum_name,
                    "flagged_requests": ev["flagged_requests"],
                    "strongly_abnormal_requests": ev["strongly_abnormal_requests"],
                    "care_agrees_top1": ev["care_agrees_top1"],
                }
            )

    # Stratum A: zero or lowest flagged traces in clean_0 (pick lowest counts first cleanly).
    weak_clean = sorted(
        (iid for iid in all_ids if suspect_evidence[iid]["clean_0"]["flagged_requests"] < 15),
        key=lambda iid: (suspect_evidence[iid]["clean_0"]["flagged_requests"], iid),
    )
    for iid in weak_clean[:3]:
        used_ids.add(iid)
        ev = suspect_evidence[iid]["clean_0"]
        chosen.append(
            {
                "incident_id": iid,
                "condition_id": "clean_0",
                "stratum": "clean_weak_flags",
                "flagged_requests": ev["flagged_requests"],
                "strongly_abnormal_requests": ev["strongly_abnormal_requests"],
                "care_agrees_top1": ev["care_agrees_top1"],
            }
        )

    # Stratum B: CARE and Soft-CARE #1 disagree (3 clean_0, 2 noise_20).
    disagree_clean = [iid for iid in all_ids if not suspect_evidence[iid]["clean_0"]["care_agrees_top1"]]
    _pick(disagree_clean, 3, "clean_method_disagree", "clean_0")
    disagree_n20 = [iid for iid in all_ids if not suspect_evidence[iid]["noise_20"]["care_agrees_top1"]]
    _pick(disagree_n20, 2, "noise20_method_disagree", "noise_20")

    # Stratum C: strong flags + CARE/Soft-CARE agree (3 clean_0, 2 noise_20).
    agree_strong_clean = [
        iid
        for iid in all_ids
        if suspect_evidence[iid]["clean_0"]["care_agrees_top1"]
        and suspect_evidence[iid]["clean_0"]["strongly_abnormal_requests"] >= 10
    ]
    _pick(agree_strong_clean, 3, "clean_strong_agree", "clean_0")
    agree_strong_n20 = [
        iid
        for iid in all_ids
        if suspect_evidence[iid]["noise_20"]["care_agrees_top1"]
        and suspect_evidence[iid]["noise_20"]["flagged_requests"] >= 5
    ]
    _pick(agree_strong_n20, 2, "noise20_strong_agree", "noise_20")

    # Stratum D: 30% label noise (4 cases).
    n30_pool = [iid for iid in all_ids if suspect_evidence[iid]["noise_30"]["flagged_requests"] >= 5]
    _pick(n30_pool, 4, "noise30_stress", "noise_30")

    # Stratum E: real Stage 1 detector (3 cases).
    real_pool = [iid for iid in all_ids if suspect_evidence[iid]["real_authors"]["flagged_requests"] > 0]
    _pick(real_pool, 3, "real_stage1_detector", "real_authors")

    assert len(chosen) == 20, f"Expected 20 incidents, got {len(chosen)}"

    payload = {
        "selection_seed": 2026,
        "selection_rule": (
            "Stratified strictly by blind observable telemetry and method agreement without reading "
            "reveal_secrets.json, case_id, category, fault_type, or true_root_causes: "
            "3 clean_weak_flags (<15 flagged, lowest counts first), 5 method_disagree (3 clean_0 + 2 noise_20), "
            "5 strong_agree (3 clean_0 + 2 noise_20), 4 noise30_stress, and 3 real_stage1_detector."
        ),
        "total_incidents": len(chosen),
        "incidents": chosen,
    }
    EVAL_INCIDENTS_CONFIG_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write blank human scoring sheet (one row per incident, blank columns for user grading).
    with HUMAN_SCORING_SHEET_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "incident_id",
                "condition_id",
                "stratum",
                "soft_care_top3",
                "care_agrees_top1",
                "auto_audit_status",
                "auto_unsupported_claims",
                "correct",
                "unsupported_claim",
                "useful_next_step",
                "notes",
            ]
        )
        for item in chosen:
            ev = suspect_evidence[item["incident_id"]][item["condition_id"]]
            top3_str = "; ".join(f"#{c['soft_care_rank']} {c['service']}" for c in ev["soft_care_top3"])
            writer.writerow(
                [
                    item["incident_id"],
                    item["condition_id"],
                    item["stratum"],
                    top3_str,
                    ev["care_agrees_top1"],
                    "pending_live_run",
                    "",
                    "",
                    "",
                    "",
                    "",
                ]
            )
    return payload


def main() -> None:
    """Export suspect evidence and generate committed 20-incident config + blank human sheet."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--select-only", action="store_true")
    args = parser.parse_args()

    if args.select_only and SUSPECT_EVIDENCE_PATH.is_file():
        evidence = json.loads(SUSPECT_EVIDENCE_PATH.read_text(encoding="utf-8"))
    else:
        evidence = export_suspect_evidence()
    selection = select_20_blind_eval_incidents(evidence)
    size_mb = SUSPECT_EVIDENCE_PATH.stat().st_size / (1024 * 1024)
    print(f"Saved {SUSPECT_EVIDENCE_PATH} ({size_mb:.2f} MB) and {selection['total_incidents']} eval IDs.", flush=True)


if __name__ == "__main__":
    main()
