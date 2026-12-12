"""Unit and 200-case equivalence tests for Part 5 Soft-CARE and dataset split."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from care_rca.config import get_profile
from care_rca.data_loader import FaultCaseSummary, LoadedFaultCase, discover_fault_cases, iter_fault_cases
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.soft_care import (
    SoftCareParams,
    compute_logistic_evidence,
    compute_trace_soft_weights,
    run_soft_care_case,
)
from care_rca.split import load_dataset_split
from care_rca.weighted_spectrum import run_care_case

DATASET_ROOT = Path("data/raw/A")
CACHE_DIR = Path("data/processed")


def test_dataset_split_integrity_and_stratification() -> None:
    """Verify fixed-seed 30/70 split is stratified, disjoint, and preserves user_delay_0430 in eval."""
    split = load_dataset_split()
    assert split.seed == 42
    assert len(split.tuning) == 60
    assert len(split.evaluation) == 140

    tuning_ids = {entry.case_id for entry in split.tuning}
    eval_ids = {entry.case_id for entry in split.evaluation}
    assert len(tuning_ids & eval_ids) == 0
    assert len(tuning_ids | eval_ids) == 200

    assert split.counts == {
        "api": {"total": 14, "tuning": 4, "evaluation": 10},
        "container": {"total": 10, "tuning": 3, "evaluation": 7},
        "double_roots": {"total": 11, "tuning": 3, "evaluation": 8},
        "microservice": {"total": 165, "tuning": 50, "evaluation": 115},
    }
    assert "user_delay_0430" in eval_ids


def test_logistic_evidence_and_zero_weight_exclusion() -> None:
    """Verify logistic evidence bounds and that zero-weight traces are excluded from each side."""
    assert compute_logistic_evidence(math.exp(2.0), midpoint=2.0, steepness=3.0) == pytest.approx(0.5)
    assert compute_logistic_evidence(1e50, midpoint=1.0, steepness=10.0) == 1.0
    assert compute_logistic_evidence(1.0, midpoint=100.0, steepness=10.0) == 0.0

    params = SoftCareParams(blend=0.5, midpoint=1.0, steepness=2.0)
    weights = compute_trace_soft_weights(
        detector_labels_by_trace={"T1": 1, "T2": 0},
        evidence_mean_severity_by_trace={"T1": math.exp(1.0), "T2": math.exp(1.0)},
        params=params,
    )
    assert weights["T1"] == pytest.approx(0.75)
    assert weights["T2"] == pytest.approx(0.25)

    # At blend=0, T1 gets p=1 (excluded from normal) and T2 gets p=0 (excluded from abnormal).
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "dataset_label": 1, "source": "gw", "target": "abn_only", "latency": 100.0},
            {"trace_id": "T2", "dataset_label": 0, "source": "gw", "target": "norm_only", "latency": 10.0},
        ]
    )
    summary = FaultCaseSummary(
        case_id="synthetic_zero_weight",
        category="microservice",
        trace_count=2,
        abnormal_trace_count=1,
        services=("abn_only", "gw", "norm_only"),
        metrics=("latency",),
        true_root_causes=("abn_only",),
    )
    loaded = LoadedFaultCase(summary=summary, invocations=invocations)
    history = {
        ("gw", "abn_only"): {},
        ("gw", "norm_only"): {},
    }
    authors = get_profile("authors")
    res_hard = run_soft_care_case(
        loaded,
        history,
        authors,
        SoftCareParams(blend=0.0, midpoint=1.0, steepness=1.0, evidence_severity_source="authors"),
        trace_label_source="dataset_label",
    )
    assert res_hard.weighted_spectrum["abn_only"].in_normal_graph is False
    assert res_hard.weighted_spectrum["norm_only"].in_abnormal_graph is False


def test_fractional_weights_threshold_and_ablation_behavior() -> None:
    """Verify fractional p does not crash community detection and exposes weight > 1.0 cutoff."""
    # Single-trace edge gw -> rare gets weight p=0.4 <= 1.0 (isolated singleton community),
    # while multi-trace edge gw -> busy traversed by 4 traces gets weight 4*0.4 = 1.6 > 1.0 (merged).
    rows = [
        {"trace_id": "T_rare", "dataset_label": 0, "source": "gw", "target": "rare", "latency": 10.0},
    ]
    for idx in range(4):
        rows.append(
            {
                "trace_id": f"T_busy_{idx}",
                "dataset_label": 0,
                "source": "gw",
                "target": "busy",
                "latency": 10.0,
            }
        )
    summary = FaultCaseSummary(
        case_id="synthetic_fractional",
        category="microservice",
        trace_count=5,
        abnormal_trace_count=0,
        services=("busy", "gw", "rare"),
        metrics=("latency",),
        true_root_causes=("rare",),
    )
    loaded = LoadedFaultCase(summary=summary, invocations=pd.DataFrame(rows))
    authors = get_profile("authors")

    # With midpoint=0.0 and steepness=1.0, log(1.0)=0 => evidence=0.5; blend=0.8 => p=0.4 on normal traces.
    res_full = run_soft_care_case(
        loaded,
        {},
        authors,
        SoftCareParams(
            blend=0.8,
            midpoint=0.0,
            steepness=1.0,
            evidence_severity_source="authors",
            severity_mode="severity_once",
        ),
        trace_label_source="dataset_label",
    )
    stats = res_full.edge_threshold_stats
    # Abnormal SCG: gw->rare has 0.4 <= 1.0 (truncated), gw->busy has 1.6 > 1.0 (merged):
    # {gw, busy} form 1 community and {rare} stays a singleton => 2 abnormal communities.
    assert stats.abnormal_total_edges == 2
    assert stats.abnormal_edges_gt_threshold == 1
    assert stats.abnormal_edges_le_threshold == 1
    assert stats.abnormal_communities == 2
    for entry in res_full.ranked_services:
        assert math.isfinite(entry.suspiciousness_score)


def test_blend_zero_matches_care_scores_and_ranks_on_all_200_cases() -> None:
    """At blend=0, Soft-CARE must match CARE scores (<= 1e-12) and exact ranks on all 200 cases."""
    if not DATASET_ROOT.is_dir():
        pytest.skip("data/raw/A/ is absent (excluded from Git); skipping 200-case equivalence test.")

    authors = get_profile("authors")
    paper = get_profile("paper")
    history_caches = load_or_build_all_history_caches(DATASET_ROOT / "uninjection", CACHE_DIR)
    fault_cases = discover_fault_cases(DATASET_ROOT)
    assert len(fault_cases) == 200

    params_authors_zero = SoftCareParams(
        blend=0.0,
        midpoint=0.5,
        steepness=1.0,
        evidence_severity_source="paper",
        severity_mode="full_double_count",
    )
    params_paper_zero = SoftCareParams(
        blend=0.0,
        midpoint=2.0,
        steepness=1.0,
        evidence_severity_source="authors",
        severity_mode="full_double_count",
    )

    cases_verified = 0
    for loaded_case in iter_fault_cases(fault_cases):
        history = history_caches[infer_layout_for_metrics(loaded_case.summary.metrics)]

        for profile, trace_src, soft_params in (
            (authors, "dataset_label", params_authors_zero),
            (paper, "detector", params_paper_zero),
        ):
            care_res = run_care_case(
                loaded_case, history, profile, risk_factor="ochiai", trace_label_source=trace_src
            )
            soft_res = run_soft_care_case(
                loaded_case,
                history,
                profile,
                soft_params,
                risk_factor="ochiai",
                trace_label_source=trace_src,
            )

            assert len(soft_res.ranked_services) == len(care_res.ranked_services)
            for s_entry, c_entry in zip(soft_res.ranked_services, care_res.ranked_services):
                assert s_entry.service == c_entry.service
                assert s_entry.suspiciousness_score == pytest.approx(
                    c_entry.suspiciousness_score, abs=1e-12
                )
                assert s_entry.worst_case_rank == c_entry.worst_case_rank
                assert s_entry.dense_rank == c_entry.dense_rank
                assert s_entry.tied_service_count == c_entry.tied_service_count
        cases_verified += 1

    assert cases_verified == 200
