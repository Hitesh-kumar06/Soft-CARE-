"""Unit tests for Dataset B zip-streaming loader, overlap check, and Gates 1-3."""

from __future__ import annotations

import math
from pathlib import Path
import zipfile

from scripts.dataset_b_loader import (
    build_dataset_b_history_stats_from_zip,
    check_historical_window_overlap,
    collect_case_time_windows_from_zip,
    load_dataset_b_case_from_zip,
    load_or_build_dataset_b_history_cache,
    parse_dataset_b_root_causes,
)
from scripts.run_dataset_b_gates import run_gates_2_and_3_for_cases


def _write_synthetic_b_zip(tmp_path: Path, overlap_history: bool = False) -> Path:
    """Create a tiny in-zip synthetic Dataset B fixture matching B.zip CSV layout."""
    zip_path = tmp_path / "B_synth.zip"
    hist_ts = "2020-04-21 00:17:01.000000+08:00" if overlap_history else "2020-04-21 00:00:01.000000+08:00"
    hist_csv = "\n".join(
        [
            "trace_id,timestamp,latency,succ,source,target",
            f"h1,{hist_ts},10.0,True,docker_001,docker_002",
            "h2,2020-04-21 00:00:02.000000+08:00,12.0,True,docker_001,docker_002",
            "h3,2020-04-21 00:00:03.000000+08:00,14.0,True,docker_001,docker_002",
        ]
    )
    case_csv = "\n".join(
        [
            "trace_id,timestamp,latency,succ,source,target",
            "t1,2020-04-21 00:17:00.000000+08:00,11.0,True,docker_001,docker_002",
            "t2,2020-04-21 00:17:01.000000+08:00,12.0,True,docker_001,docker_002",
            "t3,2020-04-21 00:17:02.000000+08:00,90.0,True,docker_001,docker_002",
        ]
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("B/PreparedData/historical_data.csv", hist_csv)
        archive.writestr("B/PreparedData/0docker_002.csv", case_csv)
        archive.writestr("B/PreparedData/1docker_999.csv", case_csv)
    return zip_path


def test_parse_root_cause_and_case_loading(tmp_path: Path) -> None:
    """Case loader extracts docker_00x root causes, ISO timestamps, and neutral labels."""
    assert parse_dataset_b_root_causes("0docker_007") == ("docker_007",)
    assert parse_dataset_b_root_causes("32docker_002") == ("docker_002",)

    zip_path = _write_synthetic_b_zip(tmp_path)
    loaded = load_dataset_b_case_from_zip(zip_path, "0docker_002")
    assert loaded.summary.true_root_causes == ("docker_002",)
    assert loaded.summary.metrics == ("latency",)
    assert loaded.summary.trace_count == 3
    assert loaded.summary.services == ("docker_001", "docker_002")
    assert (loaded.invocations["dataset_label"] == 0).all()
    assert loaded.invocations["latency"].tolist() == [11.0, 12.0, 90.0]


def test_history_overlap_check_and_streaming_stats(tmp_path: Path) -> None:
    """Gate 1 detects timestamp overlap cleanly and two-pass streaming computes exact stats."""
    zip_clean = _write_synthetic_b_zip(tmp_path, overlap_history=False)
    windows = collect_case_time_windows_from_zip(zip_clean, ["0docker_002"])
    no_overlap = check_historical_window_overlap(
        zip_clean, "B/PreparedData/historical_data.csv", windows, chunk_size=2
    )
    assert no_overlap["total_historical_rows"] == 3
    assert no_overlap["overlapping_case_count"] == 0

    (tmp_path / "ov").mkdir()
    zip_overlap = _write_synthetic_b_zip(tmp_path / "ov", overlap_history=True)
    with_overlap = check_historical_window_overlap(
        zip_overlap, "B/PreparedData/historical_data.csv", windows, chunk_size=2
    )
    assert with_overlap["overlapping_case_count"] == 1
    assert with_overlap["overlapping_cases"]["0docker_002"] == 1

    cache_path = tmp_path / "cache.json"
    stats = load_or_build_dataset_b_history_cache(
        zip_clean, cache_path, chunk_size=2
    )
    edge_stats = stats[("docker_001", "docker_002")]["latency"]
    assert edge_stats.count == 3
    assert math.isclose(edge_stats.mean, 12.0, rel_tol=1e-9)
    assert math.isclose(edge_stats.std, math.sqrt(8.0 / 3.0), rel_tol=1e-9)
    # MAD of [10, 12, 14] around mean 12 is (2 + 0 + 2) / 3 = 4/3.
    expected_mad = 4.0 / 3.0
    assert math.isclose(edge_stats.alpha_reference, expected_mad / edge_stats.floored_std, rel_tol=1e-9)
    reloaded = load_or_build_dataset_b_history_cache(zip_clean, cache_path, chunk_size=2)
    assert reloaded[("docker_001", "docker_002")]["latency"] == edge_stats


def test_gates_2_and_3_flag_missing_root_and_report_splits(tmp_path: Path) -> None:
    """Gates 2 and 3 detect missing root cause and report authors/paper splits without ranking."""
    zip_path = _write_synthetic_b_zip(tmp_path)
    hist_stats = build_dataset_b_history_stats_from_zip(zip_path, chunk_size=2)
    g2, g3 = run_gates_2_and_3_for_cases(
        zip_path,
        ["0docker_002", "1docker_999"],
        {"0docker_002"},
        "B/PreparedData/",
        hist_stats,
    )
    assert g2[0]["present_in_services"] is True
    assert g2[1]["present_in_services"] is False
    assert g3[0]["paper"]["normal_traces"] + g3[0]["paper"]["abnormal_traces"] == 3
    assert g3[0]["authors"]["normal_traces"] + g3[0]["authors"]["abnormal_traces"] == 3
