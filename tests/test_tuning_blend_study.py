"""Unit tests for the descriptive tuning-only blend and sensitivity study."""

from __future__ import annotations

import json
from pathlib import Path

from care_rca.split import load_dataset_split
from scripts.plot_tuning_blend_heatmap import render_heatmap_png
from scripts.run_tuning_blend_study import (
    aggregate_study_results,
    build_setting_specs,
    evaluate_beat_both_criterion,
)


def test_protocol_and_setting_specs_do_not_touch_heldout() -> None:
    """Verify protocol flags, grids, anchors, and strict separation from evaluation split."""
    protocol = json.loads(Path("configs/tuning_blend_study_protocol.json").read_text(encoding="utf-8"))
    assert protocol["partition_used"] == "tuning"
    assert protocol["held_out_partition_untouched"] == "evaluation"
    assert protocol["blend_values"] == [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    assert "before the archived Stage 1 comparison" in protocol["main_grid"]["paper_profile_label"]

    split = load_dataset_split(Path(protocol["split_path"]))
    assert len(split.tuning) == 60
    assert len(split.evaluation) == 140
    assert not ({e.case_id for e in split.tuning} & {e.case_id for e in split.evaluation})

    specs = build_setting_specs(protocol)
    # Main paper: 1 CARE + 10 (3x3 + 1 anchor) x (1 SevOnly + 5 blends) = 61; Authors: 1 + 1 + 5 = 7.
    assert len(specs) == 68
    ids = [s["setting_id"] for s in specs]
    # Priority order check: 1) CARE & SevOnly, 2) v1 anchor (paper then authors), 3) (2.5, 1.0) interior.
    assert ids[0] == "paper__care_b0.0"
    assert ids[1] == "authors__care_b0.0"
    assert ids.index("paper__b0.25_m3.5_s2.0") < ids.index("authors__b0.25_m3.5_s2.0")
    assert ids.index("authors__b0.75_m3.5_s2.0") < ids.index("paper__b0.1_m2.5_s1.0")
    assert ids.index("paper__b0.9_m2.5_s1.0") < ids.index("paper__b0.1_m0.5_s0.25")
    paper_ids = {s["setting_id"] for s in specs if s["group"] == "paper_main"}
    assert "paper__b0.25_m3.5_s2.0" in paper_ids
    assert "paper__b0.9_m0.5_s0.25" in paper_ids
    assert "paper__b0.1_m5.5_s4.0" in paper_ids
    assert any(s["setting_id"] == "authors__b0.25_m3.5_s2.0" for s in specs)


def test_beat_both_criterion_rules() -> None:
    """Verify beat-both requires strict gain with CI excluding zero OR >= +0.05 R@1."""
    # 10 cases where soft improves +0.4 over both CARE and SevOnly -> CI > 0 and diff >= 0.05.
    soft = [1.0] * 8 + [0.0] * 2
    care = [1.0] * 4 + [0.0] * 6
    sev = [1.0] * 4 + [0.0] * 6
    res = evaluate_beat_both_criterion(
        soft, care, sev, [1.0] * 10, [3.0] * 10, [3.0] * 10, bootstrap_resamples=200, bootstrap_seed=7
    )
    assert res["beats_both_r1"] is True
    assert res["beats_both_mar_ci"] is True

    # Tiny +0.01 gain across 100 cases with symmetric noise -> CI covers 0 and < 0.05 -> False.
    soft_small = [1.0] * 51 + [0.0] * 49
    care_small = [1.0] * 50 + [0.0] * 50
    sev_small = [1.0] * 50 + [0.0] * 50
    res_small = evaluate_beat_both_criterion(
        soft_small,
        care_small,
        sev_small,
        [2.0] * 100,
        [2.0] * 100,
        [2.0] * 100,
        bootstrap_resamples=200,
        bootstrap_seed=7,
    )
    assert res_small["raw_beats_both_r1"] is True
    assert res_small["beats_both_r1"] is False


def test_aggregate_and_render_heatmap_synthetic(tmp_path: Path) -> None:
    """Aggregate synthetic checkpoints and verify heatmap PNG creation."""
    protocol = {
        "blend_values": [0.0, 0.25, 1.0],
        "noise_levels": [0.0, 0.3],
        "seeds": [101, 202],
        "main_grid": {
            "midpoint_values": [2.5],
            "steepness_values": [1.0],
            "anchors": [{"midpoint": 3.5, "steepness": 2.0}],
            "detectors": ["paper", "diagnostic_lat_http"],
        },
        "authors_comparison_run": {
            "midpoint": 3.5,
            "steepness": 2.0,
            "blend_values": [0.0, 0.25, 1.0],
            "detectors": ["authors", "diagnostic_lat_http"],
        },
        "statistics": {"bootstrap_resamples": 100, "bootstrap_seed": 7},
    }
    sr_ids = [f"c{i}" for i in range(6)]
    dr_ids = ["d0"]

    def _slice(sr_rank: int, dr_rank: list[int]) -> dict:
        return {"single_root": {c: sr_rank for c in sr_ids}, "double_root": {"d0": dr_rank}}

    checkpoints: dict[str, dict] = {}
    for prefix, dets in (("paper", ["paper", "diagnostic_lat_http"]), ("authors", ["authors", "diagnostic_lat_http"])):
        checkpoints[f"{prefix}__care_b0.0"] = {
            "setting_id": f"{prefix}__care_b0.0",
            "blend": 0.0,
            "noisy": {"0.00": {"101": _slice(1, [1, 2]), "202": _slice(1, [1, 2])}, "0.30": {"101": _slice(4, [3, 4]), "202": _slice(4, [3, 4])}},
            "detectors": {d: _slice(5, [4, 5]) for d in dets},
        }
        ms_list = [(2.5, 1.0), (3.5, 2.0)] if prefix == "paper" else [(3.5, 2.0)]
        for m, s in ms_list:
            checkpoints[f"{prefix}__sev_b1.0_m{m}_s{s}"] = {
                "setting_id": f"{prefix}__sev_b1.0_m{m}_s{s}",
                "blend": 1.0,
                "noisy": {},
                "detectors": {"constant": _slice(2, [2, 3])},
            }
            checkpoints[f"{prefix}__b0.25_m{m}_s{s}"] = {
                "setting_id": f"{prefix}__b0.25_m{m}_s{s}",
                "blend": 0.25,
                "noisy": {"0.00": {"101": _slice(1, [1, 2]), "202": _slice(1, [1, 2])}, "0.30": {"101": _slice(1, [1, 2]), "202": _slice(1, [1, 2])}},
                "detectors": {d: _slice(2, [2, 3]) for d in dets},
            }

    agg = aggregate_study_results(protocol, checkpoints, sr_ids, sr_ids, dr_ids)
    assert len(agg["paper_main_grid"]["beat_both_cells_strict"]) >= 1
    out_png = render_heatmap_png(agg, tmp_path / "heatmap.png")
    assert out_png.is_file() and out_png.stat().st_size > 1000
