"""Unit tests for post-hoc lat+http evaluation helpers."""

from __future__ import annotations

from scripts.run_posthoc_lat_http import (
    compute_fixed_and_broken_cases,
    compute_paired_posthoc_families,
    summarize_detector_counts,
    summarize_double_root_rows,
    summarize_single_root_rows,
)


def _row(cid: str, ft: str, ranks: list[int | None], is_dr: bool = False) -> dict:
    return {
        "case_id": cid,
        "category": "double_roots" if is_dr else "microservice",
        "fault_type": ft,
        "is_double_root": is_dr,
        "worst_ranks": ranks,
    }


def test_detector_counts_and_transitions() -> None:
    """Verify detector metrics and fixed/broken transitions for single- and double-root."""
    det = summarize_detector_counts([
        {"tp": 10, "fp": 5, "fn": 2, "tn": 83, "all_flagged": False, "none_flagged": False},
        {"tp": 5, "fp": 5, "fn": 0, "tn": 0, "all_flagged": True, "none_flagged": False},
    ])
    assert det["precision"] == 15 / 25
    assert det["recall"] == 15 / 17
    assert det["all_flagged_cases"] == 1

    base = {
        "c1": _row("c1", "abort", [3]),
        "c2": _row("c2", "delay", [1]),
        "d1": _row("d1", "cpu", [2, 4], is_dr=True),
    }
    cand = {
        "c1": _row("c1", "abort", [1]),
        "c2": _row("c2", "delay", [2]),
        "d1": _row("d1", "cpu", [1, 5], is_dr=True),
    }
    tr = compute_fixed_and_broken_cases(base, cand)
    assert tr["single_root"]["fixed_count"] == 1
    assert tr["single_root"]["broken_count"] == 1
    assert tr["single_root"]["fixed_cases"][0]["case_id"] == "c1"
    assert tr["single_root"]["broken_cases"][0]["case_id"] == "c2"
    assert tr["double_root"]["fixed_count"] == 1
    assert tr["double_root"]["broken_count"] == 0


def test_single_double_separation_and_paired_holm() -> None:
    """Verify observable unranked MAR safety and Holm monotonicity across paired tests."""
    sr = summarize_single_root_rows(
        [_row("c1", "delay", [1]), _row("c2", "delay", [None]), _row("user_delay_0430", "delay", [None])],
        unobservable_ids={"user_delay_0430"},
    )
    assert sr["total_cases"] == 3
    assert sr["observable_cases"] == 2
    assert sr["unranked_observable_cases"] == 1
    assert sr["mar"] == 1.0

    dr = summarize_double_root_rows([
        _row("d1", "cpu", [1, 3], is_dr=True),
        _row("d2", "delay", [2, 4], is_dr=True),
    ])
    assert dr["r1"] == 0.5
    assert dr["fr2"] == 0.0
    assert dr["fr5"] == 1.0

    paper = {
        m: {f"c{i}": _row(f"c{i}", "abort", [4]) for i in range(6)}
        for m in ("plain_sbfl", "care_blend_0", "soft_care_frozen", "severity_only")
    }
    lat_http = {
        "plain_sbfl": {f"c{i}": _row(f"c{i}", "abort", [1]) for i in range(6)},
        "care_blend_0": {f"c{i}": _row(f"c{i}", "abort", [1]) for i in range(6)},
        "soft_care_frozen": {f"c{i}": _row(f"c{i}", "abort", [1]) for i in range(6)},
        "severity_only": paper["severity_only"],
    }
    sr_ids = [f"c{i}" for i in range(6)]
    res = compute_paired_posthoc_families(
        paper, lat_http, sr_ids, sr_ids, bootstrap_resamples=200, permutation_resamples=500, seed=7
    )
    up_r1 = res["detector_upgrade_family_3_tests"]["r1"]
    assert len(up_r1) == 3
    assert all(row["mean_difference"] == 1.0 for row in up_r1)
    assert all(row["holm_p_value"] >= row["p_value"] for row in up_r1)
