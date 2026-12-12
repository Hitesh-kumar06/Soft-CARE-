"""Unit tests for Plain SBFL (Ochiai) baseline, ties, and evaluation metrics."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from care_rca.data_loader import FaultCaseSummary
from care_rca.evaluation import evaluate_case, summarize_evaluations
from care_rca.sbfl import ServiceSpectrum, compute_trace_spectrum, rank_services, score_ochiai


def test_hand_worked_four_trace_example() -> None:
    """Verify Oef, Onf, Oep, Onp, Ochiai, and ranks against hand calculation."""
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "S_gateway", "target": "S_order", "dataset_label": 1},
            {"trace_id": "T1", "source": "S_order", "target": "S_db", "dataset_label": 1},
            {"trace_id": "T2", "source": "S_gateway", "target": "S_db", "dataset_label": 1},
            {"trace_id": "T3", "source": "S_gateway", "target": "S_order", "dataset_label": 0},
            {"trace_id": "T4", "source": "S_gateway", "target": "S_gateway", "dataset_label": 0},
        ]
    )
    abnormal_trace_ids = {"T1", "T2"}

    spectrum = compute_trace_spectrum(invocations, abnormal_trace_ids)
    assert spectrum["S_db"] == ServiceSpectrum("S_db", o_ef=2, o_nf=0, o_ep=0, o_np=2)
    assert spectrum["S_gateway"] == ServiceSpectrum("S_gateway", o_ef=2, o_nf=0, o_ep=2, o_np=0)
    assert spectrum["S_order"] == ServiceSpectrum("S_order", o_ef=1, o_nf=1, o_ep=1, o_np=1)

    ranked = rank_services(spectrum)
    by_service = {entry.service: entry for entry in ranked}

    assert by_service["S_db"].suspiciousness_score == pytest.approx(1.0)
    assert by_service["S_db"].worst_case_rank == 1
    assert by_service["S_db"].dense_rank == 1
    assert by_service["S_db"].tied_service_count == 0

    assert by_service["S_gateway"].suspiciousness_score == pytest.approx(1.0 / math.sqrt(2.0))
    assert by_service["S_gateway"].worst_case_rank == 2
    assert by_service["S_gateway"].dense_rank == 2
    assert by_service["S_gateway"].tied_service_count == 0

    assert by_service["S_order"].suspiciousness_score == pytest.approx(0.5)
    assert by_service["S_order"].worst_case_rank == 3
    assert by_service["S_order"].dense_rank == 3
    assert by_service["S_order"].tied_service_count == 0


def test_three_way_tie_uses_worst_case_and_dense_ranks_within_tolerance() -> None:
    """A three-way tie for first must get worst_case_rank=3 and dense_rank=1."""
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "svc_a", "target": "svc_b"},
            {"trace_id": "T1", "source": "svc_b", "target": "svc_c"},
            {"trace_id": "T2", "source": "svc_a", "target": "svc_d"},
        ]
    )
    # T1 is abnormal, T2 is normal: svc_b and svc_c cover only T1 -> score 1.0.
    # Add a third service svc_e in T1 so svc_b, svc_c, svc_e tie for first at 1.0.
    invocations = pd.concat(
        [
            invocations,
            pd.DataFrame([{"trace_id": "T1", "source": "svc_c", "target": "svc_e"}]),
        ],
        ignore_index=True,
    )
    spectrum = compute_trace_spectrum(invocations, abnormal_trace_ids={"T1"})
    ranked = rank_services(spectrum, tie_tolerance=1e-12)
    by_service = {entry.service: entry for entry in ranked}

    for top_service in ("svc_b", "svc_c", "svc_e"):
        assert by_service[top_service].suspiciousness_score == pytest.approx(1.0)
        assert by_service[top_service].worst_case_rank == 3
        assert by_service[top_service].dense_rank == 1
        assert by_service[top_service].tied_service_count == 2

    # svc_a covers T1 and T2 -> Ochiai = 1 / sqrt(1 * 2) = 0.7071 -> 4th overall, dense_rank 2.
    assert by_service["svc_a"].worst_case_rank == 4
    assert by_service["svc_a"].dense_rank == 2
    assert by_service["svc_a"].tied_service_count == 0


def test_tolerance_boundary_separates_near_ties() -> None:
    """Scores within 1e-12 tie, while scores differing by more than 1e-12 do not."""
    spectrum = {
        "svc_exact": ServiceSpectrum("svc_exact", o_ef=1_000_000_000_000, o_nf=0, o_ep=0, o_np=0),
        # Differs from 1.0 by ~5e-13 (<= 1e-12): must tie with svc_exact.
        "svc_within_tol": ServiceSpectrum("svc_within_tol", o_ef=1_000_000_000_000, o_nf=0, o_ep=1, o_np=0),
        # Differs from 1.0 by ~1.5e-12 (> 1e-12): must rank strictly below the tie.
        "svc_outside_tol": ServiceSpectrum("svc_outside_tol", o_ef=1_000_000_000_000, o_nf=0, o_ep=3, o_np=0),
        "svc_zero": ServiceSpectrum("svc_zero", o_ef=0, o_nf=0, o_ep=1, o_np=0),
    }
    assert score_ochiai(spectrum["svc_zero"]) == 0.0
    ranked = rank_services(spectrum, tie_tolerance=1e-12)
    by_service = {entry.service: entry for entry in ranked}

    assert by_service["svc_exact"].worst_case_rank == 2
    assert by_service["svc_within_tol"].worst_case_rank == 2
    assert by_service["svc_exact"].dense_rank == 1
    assert by_service["svc_within_tol"].dense_rank == 1
    assert by_service["svc_outside_tol"].worst_case_rank == 3
    assert by_service["svc_outside_tol"].dense_rank == 2
    assert by_service["svc_zero"].worst_case_rank == 4
    assert by_service["svc_zero"].dense_rank == 3


def test_zero_abnormal_traces_and_missing_root_cause_metrics() -> None:
    """Missing root cause gets rank=None, misses in all_cases Recall, and is excluded from MAR."""
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "svc_a", "target": "svc_b"},
            {"trace_id": "T2", "source": "svc_a", "target": "svc_b"},
        ]
    )
    spectrum = compute_trace_spectrum(invocations, abnormal_trace_ids=set())
    ranked = rank_services(spectrum)
    assert all(entry.suspiciousness_score == 0.0 for entry in ranked)
    assert all(entry.worst_case_rank == 2 for entry in ranked)
    assert all(entry.dense_rank == 1 for entry in ranked)

    missing_case_summary = FaultCaseSummary(
        case_id="user_delay_0430",
        category="container",
        trace_count=2,
        abnormal_trace_count=0,
        services=("svc_a", "svc_b"),
        metrics=("latency", "http_status"),
        true_root_causes=("user",),
    )
    observable_case_summary = FaultCaseSummary(
        case_id="svc_b_delay",
        category="container",
        trace_count=2,
        abnormal_trace_count=1,
        services=("svc_a", "svc_b"),
        metrics=("latency", "http_status"),
        true_root_causes=("svc_b",),
    )
    obs_spectrum = compute_trace_spectrum(invocations.iloc[[0]], abnormal_trace_ids={"T1"})
    obs_ranked = rank_services(obs_spectrum)

    eval_missing = evaluate_case(missing_case_summary, ranked)
    eval_obs = evaluate_case(observable_case_summary, obs_ranked)
    assert eval_missing.missing_root_causes == ("user",)
    assert eval_missing.root_cause_matches[0].worst_case_rank is None

    summary = summarize_evaluations([eval_missing, eval_obs])
    worst = summary["single_root"]["worst_case"]
    dense = summary["single_root"]["dense"]

    assert worst["total_cases"] == 2
    assert worst["observable_cases"] == 1
    assert worst["unranked_cases"] == ["user_delay_0430"]
    # observable case has svc_a and svc_b tied for 1st -> worst_case_rank=2, dense_rank=1.
    assert worst["all_cases"]["recall_at_1"] == pytest.approx(0.0)
    assert worst["all_cases"]["recall_at_3"] == pytest.approx(0.5)
    assert worst["observable_only"]["recall_at_1"] == pytest.approx(0.0)
    assert worst["observable_only"]["mar"] == pytest.approx(2.0)
    assert dense["observable_only"]["recall_at_1"] == pytest.approx(1.0)
    assert dense["observable_only"]["mar"] == pytest.approx(1.0)


def test_double_root_evaluation_reports_any_both_and_mar() -> None:
    """Double-root summary reports at-least-one R@K, both-found FR@K, and averaged MAR."""
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "svc_gw", "target": "svc_r1"},
            {"trace_id": "T2", "source": "svc_gw", "target": "svc_r2"},
            {"trace_id": "T3", "source": "svc_gw", "target": "svc_other"},
        ]
    )
    # T1 and T2 are abnormal; T3 is normal.
    # svc_gw scores 2/sqrt(6) ≈ 0.8165 (rank 1); svc_r1 and svc_r2 tie at 1/sqrt(2) ≈ 0.7071.
    spectrum = compute_trace_spectrum(invocations, abnormal_trace_ids={"T1", "T2"})
    ranked = rank_services(spectrum)
    by_service = {entry.service: entry for entry in ranked}

    assert by_service["svc_gw"].worst_case_rank == 1
    assert by_service["svc_r1"].worst_case_rank == 3
    assert by_service["svc_r2"].worst_case_rank == 3
    assert by_service["svc_r1"].dense_rank == 2
    assert by_service["svc_r2"].dense_rank == 2

    case_summary = FaultCaseSummary(
        case_id="r1+r2_cpu_1001",
        category="double_roots",
        trace_count=3,
        abnormal_trace_count=2,
        services=("svc_gw", "svc_other", "svc_r1", "svc_r2"),
        metrics=("latency",),
        true_root_causes=("svc_r1", "svc_r2"),
    )
    case_eval = evaluate_case(case_summary, ranked)
    summary = summarize_evaluations([case_eval])

    worst = summary["double_root"]["worst_case"]
    dense = summary["double_root"]["dense"]

    assert worst["at_least_one_found"]["recall_at_1"] == pytest.approx(0.0)
    assert worst["at_least_one_found"]["recall_at_3"] == pytest.approx(1.0)
    assert worst["both_found"]["full_recall_at_2"] == pytest.approx(0.0)
    assert worst["both_found"]["full_recall_at_3"] == pytest.approx(1.0)
    assert worst["mar"] == pytest.approx(3.0)

    assert dense["both_found"]["full_recall_at_2"] == pytest.approx(1.0)
    assert dense["mar"] == pytest.approx(2.0)


def test_explicit_abnormal_trace_ids_not_coupled_to_dataset_label() -> None:
    """Changing abnormal_trace_ids input changes spectrum even when dataset_label is fixed."""
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "svc_a", "target": "svc_b", "dataset_label": 1},
            {"trace_id": "T2", "source": "svc_a", "target": "svc_c", "dataset_label": 0},
        ]
    )
    spectrum_t1 = compute_trace_spectrum(invocations, abnormal_trace_ids={"T1"})
    spectrum_t2 = compute_trace_spectrum(invocations, abnormal_trace_ids={"T2"})
    assert spectrum_t1["svc_b"].o_ef == 1
    assert spectrum_t2["svc_b"].o_ef == 0
    assert spectrum_t2["svc_c"].o_ef == 1
