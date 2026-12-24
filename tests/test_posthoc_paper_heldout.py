"""Unit tests for the post-hoc paper-profile held-out protocol and aggregation."""

from __future__ import annotations

import json
from pathlib import Path

from care_rca.split import load_dataset_split
from scripts.run_posthoc_paper_heldout import (
    ALL_METHODS,
    aggregate_posthoc_paper_results,
    build_posthoc_paper_slices,
    format_posthoc_paper_markdown,
)


def test_posthoc_paper_protocol_requirements_and_split_isolation() -> None:
    """Protocol commits required post-hoc notes, 4 methods, 8 conditions, and 58 slices."""
    proto_path = Path("configs/posthoc_paper_heldout_protocol.json")
    protocol = json.loads(proto_path.read_text(encoding="utf-8"))

    assert protocol["status"] == "POST_HOC_HELD_OUT_PAPER_PROFILE"
    assert "seen" in protocol["posthoc_note"].lower()
    assert "whatever" in protocol["reporting_commitment"].lower()
    assert "newlabeld_alpha_final" in protocol["archived_stage1_caveat"].lower()
    assert "no claim" in protocol["profile_comparison_rule"].lower()
    assert protocol["methods"] == ["plain_sbfl", "care_blend_0", "soft_care_frozen", "severity_only"]
    assert protocol["real_detector_conditions"] == ["paper", "diagnostic_lat_http"]

    specs = build_posthoc_paper_slices(protocol)
    assert 55 <= len(specs) <= 60
    assert len(specs) == 58

    split = load_dataset_split(Path(protocol["split_path"]))
    assert len(split.evaluation) == 140
    assert {e.case_id for e in split.tuning}.isdisjoint({e.case_id for e in split.evaluation})


def test_aggregate_posthoc_paper_results_and_side_by_side_table() -> None:
    """Synthetic checkpoints aggregate CIs, 12-test Holm family, DR, and side-by-side table."""
    protocol = json.loads(Path("configs/posthoc_paper_heldout_protocol.json").read_text(encoding="utf-8"))
    specs = build_posthoc_paper_slices(protocol)

    # Tiny deterministic evaluation layout matching 132 SR (1 unobservable) + 8 DR.
    sample_cases: list[dict[str, object]] = []
    for idx in range(131):
        cat = ("microservice", "api", "container")[idx % 3]
        ft = ("delay", "abort", "cpu")[idx % 3]
        sample_cases.append(
            {
                "case_id": f"svc_{idx}_{ft}_0001",
                "category": cat,
                "fault_type": ft,
                "is_double_root": False,
                "worst_ranks": [1 if idx % 2 == 0 else 3],
                "dense_ranks": [1 if idx % 2 == 0 else 3],
                "tied_counts": [1],
            }
        )
    sample_cases.append(
        {
            "case_id": "user_delay_0430",
            "category": "container",
            "fault_type": "delay",
            "is_double_root": False,
            "worst_ranks": [None],
            "dense_ranks": [None],
            "tied_counts": [None],
        }
    )
    for idx in range(8):
        sample_cases.append(
            {
                "case_id": f"dr_{idx}_delay_0001",
                "category": "double_root",
                "fault_type": "delay" if idx < 2 else "cpu",
                "is_double_root": True,
                "worst_ranks": [1, 3],
                "dense_ranks": [1, 3],
                "tied_counts": [1, 1],
            }
        )

    slices_by_id: dict[str, dict[str, object]] = {}
    for spec in specs:
        sid = spec["slice_id"]
        if spec["group"] == "plain_sbfl_bundle":
            for nr in protocol["noise_levels"]:
                active_seeds = [protocol["seeds"][0]] if nr == 0.0 else protocol["seeds"]
                for seed in active_seeds:
                    slices_by_id[f"plain_sbfl__n{nr:.2f}__s{seed}"] = {
                        "slice_id": f"plain_sbfl__n{nr:.2f}__s{seed}",
                        "cases": sample_cases,
                    }
            for det in protocol["real_detector_conditions"]:
                slices_by_id[f"real_{det}__plain_sbfl"] = {
                    "slice_id": f"real_{det}__plain_sbfl",
                    "cases": sample_cases,
                }
        else:
            slices_by_id[sid] = {"slice_id": sid, "cases": sample_cases}

    authors_path = Path(protocol["authors_reference_results_path"])
    authors_results = json.loads(authors_path.read_text(encoding="utf-8"))
    det_stats = {det: {"precision": 0.5, "recall": 0.8, "flagged_fraction": 0.2, "all_flagged_cases": 0} for det in protocol["real_detector_conditions"]}

    summary = aggregate_posthoc_paper_results(protocol, slices_by_id, det_stats, authors_results)
    assert summary["counts"]["single_root"] == 132
    assert summary["counts"]["observable_single_root"] == 131
    assert summary["counts"]["double_root"] == 8
    assert len(summary["single_root_main"]["paired_tests_by_metric"]["r1"]) == 12
    assert set(summary["single_root_main"]["overall_avg"].keys()) == set(ALL_METHODS)
    assert len(summary["authors_vs_paper_side_by_side"]) == 9

    md = format_posthoc_paper_markdown(summary)
    assert "POST-HOC AND EXPLORATORY ONLY" in md
    assert "No claim is made about which profile" in md
    assert "`real_paper`" in md
    assert "`real_diagnostic_lat_http`" in md
