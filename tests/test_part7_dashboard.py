"""Automated consistency, blinding, and UI layout tests for the Part 7 dashboard."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from care_rca.dashboard_data import (
    build_all_methods_curve_dataframe,
    build_primary_r1_dataframe,
    build_service_map_svg,
    build_subgroup_dataframe,
    compute_top_k_agreement,
    format_plain_metric_list,
    format_rank_change,
    load_dashboard_index,
    load_heldout_results,
    load_incident_payload,
    load_reveal_secret,
    normalize_display_service_name,
    normalize_incident_condition_for_display,
    select_focused_graph_elements,
)

DASHBOARD_DIR = Path("results/dashboard")
HELDOUT_RESULTS_PATH = Path("results/part6_heldout_results.json")
CHECKPOINTS_DIR = Path("results/part6_heldout_checkpoints")
SPLIT_PATH = Path("configs/dataset_split.json")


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
    """Default service map shows only top-5 suspects and strongest links unless show_all=True."""
    nodes = [
        {"service": f"s{i}", "care_rank": i, "soft_rank": i, "care_score": 1.0 / i, "soft_score": 1.0 / i}
        for i in range(1, 9)
    ]
    edges = [
        {"source": "s1", "target": "s2", "raw_calls": 10, "max_severity": 4.0, "care_abn_weight": 8.0, "soft_abn_weight": 8.0},
        {"source": "s1", "target": "s7", "raw_calls": 5, "max_severity": 2.0, "care_abn_weight": 3.0, "soft_abn_weight": 3.0},
        {"source": "s7", "target": "s8", "raw_calls": 1, "max_severity": 1.0, "care_abn_weight": 0.0, "soft_abn_weight": 0.0},
    ]
    sub_nodes, sub_edges = select_focused_graph_elements(
        nodes, edges, focus_roots=set(), show_all=False, top_n_suspects=5, max_edges=12
    )
    assert {n["service"] for n in sub_nodes} == {"s1", "s2", "s3", "s4", "s5"}
    assert len(sub_edges) == 1

    all_nodes, all_edges = select_focused_graph_elements(nodes, edges, focus_roots=set(), show_all=True)
    assert len(all_nodes) == 8
    assert len(all_edges) == 3

    svg = build_service_map_svg(sub_nodes, sub_edges, active_method="soft_care", revealed_roots={"s1"})
    assert "<svg" in svg and "</svg>" in svg and "s1 (#1)" in svg


def test_exported_dashboard_blinding_and_exact_match_with_heldout_results() -> None:
    """Verify strict pre-Reveal blinding and 100% rank match against Part 6 held-out checkpoints."""
    if not (DASHBOARD_DIR / "incident_index.json").is_file():
        pytest.skip("Exported dashboard artifacts missing; run scripts/export_dashboard_data.py first.")

    index = load_dashboard_index(DASHBOARD_DIR)
    assert index["default_condition_id"] == "clean_0"
    assert len(index["incidents"]) == 140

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
    assert "MAR (lower is better)" in curves_df.columns
    assert primary_df["r1_pct"].max() > 1.0

    ft_df = build_subgroup_dataframe(heldout, "by_fault_type")
    assert set(ft_df["method"].unique()) == {"Plain SBFL", "CARE", "Soft-CARE"}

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


def test_no_case_names_leak_in_app_code_or_pre_reveal_ui() -> None:
    """Confirm zero case_ids (including user_delay_0430) appear in UI code or pre-Reveal screens."""
    split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    all_case_ids = [row["case_id"] for row in split["tuning"] + split["evaluation"]]

    repo_root = Path(__file__).resolve().parent.parent
    dashboard_code = (repo_root / "app" / "dashboard.py").read_text(encoding="utf-8")
    helper_code = (repo_root / "src" / "care_rca" / "dashboard_data.py").read_text(encoding="utf-8")
    index_text = (repo_root / DASHBOARD_DIR / "incident_index.json").read_text(encoding="utf-8")

    for cid in all_case_ids:
        assert cid not in dashboard_code, f"Case ID {cid} found in app/dashboard.py"
        assert cid not in helper_code, f"Case ID {cid} found in dashboard_data.py"
        assert cid not in index_text, f"Case ID {cid} found in incident_index.json"

    if not (DASHBOARD_DIR / "incident_index.json").is_file():
        pytest.skip("Exported dashboard artifacts missing; run scripts/export_dashboard_data.py first.")

    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(repo_root / "app" / "dashboard.py", default_timeout=25).run()
    assert not at.exception
    assert at.selectbox[0].value == "INC-001"
    assert at.selectbox[1].value == "clean_0"

    before_text = " ".join(str(m.value) for m in at.markdown)
    assert "Check first:" in before_text
    assert "What this shows" in before_text
    assert "no significant average gain" in before_text
    assert "does not reproduce the authors' results" in before_text
    assert "we have not yet been able to access the authors' archived Stage 1 files, so they are not compared" in before_text
    assert "flagged by the selected labels" in before_text
    assert "measured separately from the selected labels" in before_text
    assert "True root cause(s):" not in before_text
    assert "ts-" not in before_text
    assert "-&gt;" not in before_text
    assert "marked as failing or slow" not in dashboard_code
    for cid in all_case_ids:
        assert cid not in before_text, f"Case ID {cid} leaked into rendered UI before Reveal"

    caption_text = " ".join(str(c.value) for c in at.caption)
    assert "Academic, non-commercial" in caption_text
    assert "20416438" in caption_text

    # Clicking Reveal unlocks secret metadata only for the active incident.
    secret = load_reveal_secret(DASHBOARD_DIR, "INC-001")
    at.button[0].click().run()
    assert not at.exception
    after_text = " ".join(str(m.value) for m in at.markdown)
    assert "True root cause(s):" in after_text
    assert secret["case_id"] in after_text
    for root in secret["true_root_causes"]:
        assert normalize_display_service_name(root) in after_text

    # Generating an explanation + clicking Approve must remain session-only by default.
    gen_btns = [b for b in at.button if b.key == "gen_exp_INC-001_clean_0"]
    assert len(gen_btns) == 1
    gen_btns[0].click().run()
    assert not at.exception
    app_btns = [b for b in at.button if b.key == "approve_INC-001_clean_0"]
    assert len(app_btns) == 1
    app_btns[0].click().run()
    assert not at.exception
    info_text = " ".join(str(i.value) for i in at.info)
    assert "Nothing is saved" in info_text


def test_uniform_service_naming_across_all_140_incidents_and_reveal_matching() -> None:
    """Confirm one service naming style everywhere with zero collisions and exact root-cause matching."""
    if not (DASHBOARD_DIR / "incident_index.json").is_file():
        pytest.skip("Exported dashboard artifacts missing; run scripts/export_dashboard_data.py first.")

    assert format_plain_metric_list(["cpu_use", "mem_use_percent", "mem_use_amount", "http_status"]) == [
        "CPU use",
        "memory use",
        "error codes",
    ]

    index = load_dashboard_index(DASHBOARD_DIR)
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

    def _assert_uniform(name: str) -> None:
        assert not name.startswith("ts-"), f"Unnormalized prefix in {name}"
        assert not name.endswith("-service"), f"Unnormalized suffix in {name}"
        assert name != "istio-ingressgateway", "Unnormalized gateway name"

    for entry in index["incidents"]:
        inc_id = entry["incident_id"]
        payload = load_incident_payload(DASHBOARD_DIR, inc_id)
        secret = load_reveal_secret(DASHBOARD_DIR, inc_id)
        norm_roots = [normalize_display_service_name(r) for r in secret["true_root_causes"]]
        for nr in norm_roots:
            _assert_uniform(nr)

        for cond_id, (care_file, soft_file) in cond_to_slice.items():
            raw_cond = payload["conditions"][cond_id]
            norm_cond = normalize_incident_condition_for_display(raw_cond)

            raw_services = [r["service"] for r in raw_cond["ranking_care"]]
            norm_services = [r["service"] for r in norm_cond["ranking_care"]]
            assert len(set(norm_services)) == len(raw_services)

            for svc in norm_services:
                _assert_uniform(svc)
            for row in norm_cond["ranking_soft_care"]:
                _assert_uniform(row["service"])
            for node in norm_cond["graph"]["nodes"]:
                _assert_uniform(node["service"])
            for edge in norm_cond["graph"]["edges"]:
                _assert_uniform(edge["source"])
                _assert_uniform(edge["target"])
            top_link = norm_cond["overview"].get("top_anomalous_link")
            if top_link is not None:
                _assert_uniform(top_link["source"])
                _assert_uniform(top_link["target"])
            for sample in norm_cond["trace_samples"]:
                edge_str = sample["top_edge"]
                assert " -> " not in edge_str
                if " → " in edge_str:
                    s_part, t_part = edge_str.split(" → ", 1)
                    _assert_uniform(s_part)
                    _assert_uniform(t_part)

            care_map = {r["service"]: r["worst_case_rank"] for r in norm_cond["ranking_care"]}
            soft_map = {r["service"]: r["worst_case_rank"] for r in norm_cond["ranking_soft_care"]}
            exp_care = checkpoint_cache[care_file][secret["case_id"]]["worst_ranks"]
            exp_soft = checkpoint_cache[soft_file][secret["case_id"]]["worst_ranks"]
            for nr, ec, es in zip(norm_roots, exp_care, exp_soft):
                assert care_map.get(nr) == ec
                assert soft_map.get(nr) == es
