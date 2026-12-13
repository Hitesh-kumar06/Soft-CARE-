"""Unit tests for Part 6 held-out statistical tests, population rules, and protocol."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from care_rca.heldout_eval import (
    build_heldout_slice_specs,
    extract_fault_type,
    format_heldout_markdown_tables,
    summarize_heldout_checkpoints,
)
from care_rca.statistics import (
    apply_holm_bonferroni,
    compute_paired_bootstrap_ci,
    sign_flip_permutation_test,
)


def test_part6_heldout_protocol_matches_frozen_rules_and_population() -> None:
    """Verify frozen parameters, 132/131 metric rules, and 12-test Holm specification."""
    protocol = json.loads(Path("configs/part6_heldout_protocol.json").read_text(encoding="utf-8"))
    assert protocol["partition_used"] == "evaluation"
    assert protocol["held_out_case_count"] == 140
    assert protocol["single_root_cases"] == 132
    assert protocol["observable_single_root_cases"] == 131
    assert protocol["unobservable_single_root_cases"] == ["user_delay_0430"]
    assert protocol["double_root_cases"] == 8

    frozen = protocol["frozen_soft_care_config"]
    assert frozen["blend"] == 0.25
    assert frozen["midpoint"] == 3.5
    assert frozen["steepness"] == 2.0
    assert frozen["ranking_profile"] == "authors"
    assert frozen["evidence_severity_source"] == "paper"
    assert frozen["severity_mode"] == "full_double_count"

    assert protocol["statistics"]["bootstrap_resamples"] == 10000
    assert protocol["statistics"]["permutation_resamples"] == 100000
    assert "sign_flip_permutation" in protocol["statistics"]["paired_test"]
    assert "all_12_tests_together" in protocol["statistics"]["holm_family_per_metric"]

    specs = build_heldout_slice_specs(protocol)
    # 4 noisy methods * (1 + 5*5) + 1 severity_only + (2 detectors * 4 methods) = 113 slices.
    assert len(specs) == 113


def test_sign_flip_permutation_and_holm_bonferroni_exact_behavior() -> None:
    """Verify deterministic two-sided sign-flip p-values and 12-test Holm step-down bounds."""
    zero_res = sign_flip_permutation_test([0.0, 0.0, 0.0], num_permutations=1000, seed=2026)
    assert zero_res["p_value"] == 1.0
    assert zero_res["non_zero_pairs"] == 0

    # All-positive paired differences should have small symmetric two-sided p-value (~2 / 2^12).
    strong_diffs = [1.0] * 12
    res_a = sign_flip_permutation_test(strong_diffs, num_permutations=5000, seed=2026)
    res_b = sign_flip_permutation_test(strong_diffs, num_permutations=5000, seed=2026)
    assert res_a == res_b
    assert res_a["p_value"] < 0.01

    raw_p = [0.001, 0.04, 0.02, 0.50, 0.004, 0.25] + [0.80] * 6
    adj = apply_holm_bonferroni(raw_p)
    assert len(adj) == 12
    assert adj[0] == pytest.approx(0.012)
    assert adj[4] == pytest.approx(0.044)
    # Rank 3rd smallest (0.02) gets *10 = 0.20; 4th smallest (0.04) *9 = 0.36; non-decreasing in sorted order.
    assert adj[2] == pytest.approx(0.20)
    assert adj[1] == pytest.approx(0.36)
    assert all(0.0 <= p <= 1.0 for p in adj)

    ci = compute_paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0], num_resamples=1000, seed=2026)
    assert ci["mean"] == pytest.approx(2.5)
    assert 1.0 <= ci["ci_low"] <= ci["mean"] <= ci["ci_high"] <= 4.0


def test_summarize_heldout_counts_unobservable_as_miss_for_rk_and_excludes_from_mar() -> None:
    """Verify R@K divides by 132 (user_delay_0430=miss) while MAR averages over 131 observable cases."""
    assert extract_fault_type("user_delay_0430") == "delay"
    assert extract_fault_type("assurance+seat_cpu_1021") == "cpu"

    protocol = {
        "noise_levels": [0.0, 0.1],
        "seeds": [101, 202],
        "unobservable_single_root_cases": ["user_delay_0430"],
        "real_detector_condition": {"detectors": ["authors"], "methods": ["care_blend_0", "soft_care_frozen"]},
        "statistics": {
            "bootstrap_resamples": 200,
            "bootstrap_seed": 2026,
            "permutation_resamples": 200,
            "permutation_seed": 2026,
        },
    }

    def _make_cases(obs_rank: int) -> list[dict[str, object]]:
        rows = [
            {
                "case_id": "user_delay_0430",
                "category": "container",
                "fault_type": "delay",
                "is_double_root": False,
                "worst_ranks": [None],
                "dense_ranks": [None],
                "tied_counts": [None],
            },
            {
                "case_id": "auth_abort_1011",
                "category": "microservice",
                "fault_type": "abort",
                "is_double_root": False,
                "worst_ranks": [obs_rank],
                "dense_ranks": [obs_rank],
                "tied_counts": [0],
            },
            {
                "case_id": "assurance+seat_cpu_1021",
                "category": "double_roots",
                "fault_type": "cpu",
                "is_double_root": True,
                "worst_ranks": [1, 3],
                "dense_ranks": [1, 3],
                "tied_counts": [0, 0],
            },
        ]
        return rows

    slices: dict[str, dict[str, object]] = {}
    for mid in ("plain_sbfl", "care_blend_0", "soft_care_frozen", "ablation_severity_once"):
        rank_for_mid = 1 if mid == "soft_care_frozen" else 2
        slices[f"{mid}__n0.00__s101"] = {"slice_id": f"{mid}__n0.00__s101", "cases": _make_cases(rank_for_mid)}
        for seed in (101, 202):
            slices[f"{mid}__n0.10__s{seed}"] = {
                "slice_id": f"{mid}__n0.10__s{seed}",
                "cases": _make_cases(rank_for_mid),
            }
    slices["severity_only__constant"] = {"slice_id": "severity_only__constant", "cases": _make_cases(4)}
    slices["real_authors__care_blend_0"] = {"slice_id": "real_authors__care_blend_0", "cases": _make_cases(2)}
    slices["real_authors__soft_care_frozen"] = {"slice_id": "real_authors__soft_care_frozen", "cases": _make_cases(1)}

    summary = summarize_heldout_checkpoints(protocol, slices, detector_stats=None)
    # 1 of 2 single-root cases hits R@1 for soft_care_frozen (user_delay_0430 is a miss -> 0.50);
    # MAR uses only the 1 observable case (rank 1 -> MAR = 1.0).
    soft_0 = summary["single_root_main"]["by_noise"]["0.00"]["soft_care_frozen"]
    assert soft_0["r1"]["mean"] == pytest.approx(0.5)
    assert soft_0["r1"]["n_cases"] == 2
    assert soft_0["mar"]["mean"] == pytest.approx(1.0)
    assert soft_0["mar"]["n_cases"] == 1

    # 2 noise levels x 2 baselines = 4 tests in this toy Holm family.
    assert len(summary["single_root_main"]["paired_tests_12_holm"]["r1"]) == 4
    md = format_heldout_markdown_tables(summary)
    assert "Primary Result: Single-Root R@1" in md
    assert "Real-Detector Condition" in md
