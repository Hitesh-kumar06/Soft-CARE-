"""Automated consistency and blinding tests for the Part 7 dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from care_rca.dashboard_data import (
    build_all_methods_curve_dataframe,
    build_primary_r1_dataframe,
    build_service_map_svg,
    compute_top_k_agreement,
    format_rank_change,
    load_dashboard_index,
    load_heldout_results,
    load_incident_payload,
    load_reveal_secret,
    select_focused_graph_elements,
)

DASHBOARD_DIR = Path("results/dashboard")
HELDOUT_RESULTS_PATH = Path("results/part6_heldout_results.json")
CHECKPOINTS_DIR = Path("results/part6_heldout_checkpoints")


def test_format_rank_change_and_agreement_helpers() -> None:
    """Rank changes use words/arrows (never signed numbers) and top-3 agreement summarizes cleanly."""
    assert format_rank_change(4, 2) == "↑ up 2"
    assert format_rank_change(1, 3) == "↓ down 2"
    assert format_rank_change(2, 2) == "— same"
    assert format_rank_change(None, 1) == "unranked"

    ag_same = compute_top_k_agreement(
        [{"service": "a"}, {"service": "b"}, {"service": "c"}],
        [{"service": "a"}, {"service": "b"}, {"service": "c"}],
    )
    assert ag_same["top1_matches"] is True
    assert ag_same["overlap_count"] == 3

    ag_diff = compute_top_k_agreement(
        [{"service": "a"}, {"service": "b"}, {"service": "c"}],
        [{"service": "d"}, {"service": "a"}, {"service": "e"}],
    )
    assert ag_diff["top1_matches"] is False
    assert ag_diff["overlap_count"] == 1


def test_focused_service_map_selection_and_svg_render() -> None:
    """Default service map shows top suspects plus 1-hop neighbors unless show_all=True."""
    nodes = [
        {"service": "s1", "care_rank": 1, "soft_rank": 1, "care_score": 0.9, "soft_score": 0.9},
        {"service": "s2", "care_rank": 2, "soft_rank": 2, "care_score": 0.6, "soft_score": 0.7},
        {"service": "far", "care_rank": 9, "soft_rank": 9, "care_score": 0.1, "soft_score": 0.1},
    ]
    edges = [
        {"source": "s1", "target": "s2", "raw_calls": 5, "max_severity": 4.0, "care_abn_weight": 5.0, "soft_abn_weight": 5.0},
        {"source": "far", "target": "other_far", "raw_calls": 1, "max_severity": 1.0, "care_abn_weight": 0.0, "soft_abn_weight": 0.0},
    ]
    sub_nodes, sub_edges = select_focused_graph_elements(nodes, edges, focus_roots={"s1"}, show_all=False)
    assert {n["service"] for n in sub_nodes} == {"s1", "s2"}
    assert len(sub_edges) == 1

    all_nodes, all_edges = select_focused_graph_elements(nodes, edges, focus_roots={"s1"}, show_all=True)
    assert len(all_nodes) == 3
    assert len(all_edges) == 2

    svg = build_service_map_svg(sub_nodes, sub_edges, active_method="soft_care", revealed_roots={"s1"})
    assert "<svg" in svg and "</svg>" in svg and "s1 (#1)" in svg


def test_exported_dashboard_blinding_and_exact_match_with_heldout_results() -> None:
    """Verify strict pre-Reveal blinding and 100% rank match against Part 6 held-out checkpoints."""
    if not (DASHBOARD_DIR / "incident_index.json").is_file():
        pytest.skip("Exported dashboard artifacts missing; run scripts/export_dashboard_data.py first.")

    index = load_dashboard_index(DASHBOARD_DIR)
    assert index["default_condition_id"] == "clean_0"
    assert len(index["incidents"]) == 140

    # Index rows must contain ONLY anonymous incident_id (no hints like observable or single/double).
    for row in index["incidents"]:
        assert list(row.keys()) == ["incident_id"]
        assert row["incident_id"].startswith("INC-")

    secrets = json.loads((DASHBOARD_DIR / "reveal_secrets.json").read_text(encoding="utf-8"))
    assert len(secrets) == 140

    heldout = load_heldout_results(HELDOUT_RESULTS_PATH)
    primary_df = build_primary_r1_dataframe(heldout)
    curves_df = build_all_methods_curve_dataframe(heldout)
    assert len(primary_df) == 12
    assert len(curves_df) == 30

    # Check blinding & rank consistency across all 140 exported incidents vs saved checkpoints.
    cond_to_slice = {
        "clean_0": ("care_blend_0__n0.00__s101.json", "soft_care_frozen__n0.00__s101.json"),
        "noise_20": ("care_blend_0__n0.20__s101.json", "soft_care_frozen__n0.20__s101.json"),
        "real_authors": ("real_authors__care_blend_0.json", "real_authors__soft_care_frozen.json"),
    }
    checkpoint_cache = {
        fname: {
            c["case_id"]: c
            for c in json.loads((CHECKPOINTS_DIR / fname).read_text(encoding="utf-8"))["cases"]
        }
        for pair in cond_to_slice.values()
        for fname in pair
    }

    for entry in index["incidents"]:
        inc_id = entry["incident_id"]
        inc_text = (DASHBOARD_DIR / "incidents" / f"{inc_id}.json").read_text(encoding="utf-8")
        secret = load_reveal_secret(DASHBOARD_DIR, inc_id)

        # Case name, file path, and secret keys must never appear inside blind incident files.
        assert secret["case_id"] not in inc_text
        assert secret["relative_path"] not in inc_text
        assert ".pkl" not in inc_text
        assert "true_root_causes" not in inc_text
        assert "is_double_root" not in inc_text
        assert "is_observable" not in inc_text

        payload = load_incident_payload(DASHBOARD_DIR, inc_id)
        for cond_id, (care_file, soft_file) in cond_to_slice.items():
            cond = payload["conditions"][cond_id]
            care_ranks = {r["service"]: r["worst_case_rank"] for r in cond["ranking_care"]}
            soft_ranks = {r["service"]: r["worst_case_rank"] for r in cond["ranking_soft_care"]}
            expected_care = checkpoint_cache[care_file][secret["case_id"]]["worst_ranks"]
            expected_soft = checkpoint_cache[soft_file][secret["case_id"]]["worst_ranks"]

            for root, exp_c, exp_s in zip(secret["true_root_causes"], expected_care, expected_soft):
                assert care_ranks.get(root) == exp_c
                assert soft_ranks.get(root) == exp_s


def test_streamlit_dashboard_app_renders_and_gates_reveal() -> None:
    """Verify headless Streamlit app renders all tabs, defaults to 0% noise, and gates Reveal."""
    if not (DASHBOARD_DIR / "incident_index.json").is_file():
        pytest.skip("Exported dashboard artifacts missing; run scripts/export_dashboard_data.py first.")

    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app" / "dashboard.py"
    at = AppTest.from_file(app_path, default_timeout=25).run()
    assert not at.exception
    assert at.selectbox[0].value == "INC-001"
    assert at.selectbox[1].value == "clean_0"

    secret = load_reveal_secret(DASHBOARD_DIR, "INC-001")
    before_text = " ".join(str(m.value) for m in at.markdown)
    assert secret["case_id"] not in before_text
    assert "True root cause(s):" not in before_text

    at.button[0].click().run()
    assert not at.exception
    after_text = " ".join(str(m.value) for m in at.markdown)
    assert "True root cause(s):" in after_text
    assert secret["case_id"] in after_text
