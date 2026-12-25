"""Unit tests for Dataset B zip-streaming loader, overlap check, and Gates 1-3."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import zipfile

import pytest

from care_rca.sbfl import RankedService
from scripts.dataset_b_loader import (
    build_dataset_b_history_stats_from_zip,
    check_historical_window_overlap,
    collect_case_time_windows_from_zip,
    load_dataset_b_case_from_zip,
    load_or_build_dataset_b_history_cache,
    parse_dataset_b_root_causes,
    validate_history_cache_payload,
)
from scripts.run_dataset_b_gates import run_gates_2_and_3_for_cases
from scripts.run_dataset_b_ranking import (
    assert_care_blend_zero_parity,
    build_checkpoint_key,
    run_dataset_b_ranking_pipeline,
)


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


def test_cluster_filtering_preserves_order_and_selects_right_rows(tmp_path: Path) -> None:
    """Cluster filter selects exact rows, preserves original order, and rejects single clusters."""
    zip_path = tmp_path / "B_clusters.zip"
    # Intentionally interleave cluster 2 rows between cluster 1 rows and include NaN source.
    two_cluster_csv = "\n".join(
        [
            "trace_id,timestamp,latency,succ,source,target",
            "t1,2020-04-23 12:47:00.000000+08:00,0.0,True,,docker_001",
            "t1,2020-04-24 00:47:02.000000+08:00,25.0,True,docker_001,docker_002",
            "t1,2020-04-23 12:47:01.000000+08:00,1.0,True,docker_001,docker_003",
            "t1,2020-04-23 12:47:02.000000+08:00,2.0,True,docker_001,docker_002",
            "t2,2020-04-24 00:47:00.000000+08:00,0.0,True,,docker_001",
            "t2,2020-04-24 00:47:01.000000+08:00,30.0,True,docker_001,docker_003",
            "t2,2020-04-23 12:47:03.000000+08:00,3.0,True,docker_002,docker_003",
        ]
    )
    single_cluster_csv = "\n".join(
        [
            "trace_id,timestamp,latency,succ,source,target",
            "t1,2020-04-21 00:17:00.000000+08:00,10.0,True,docker_001,docker_002",
        ]
    )
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("B/PreparedData/15docker_001.csv", two_cluster_csv)
        archive.writestr("B/PreparedData/0docker_002.csv", single_cluster_csv)

    loaded_all = load_dataset_b_case_from_zip(zip_path, "15docker_001", cluster_mode="all")
    loaded_c1 = load_dataset_b_case_from_zip(zip_path, "15docker_001", cluster_mode="cluster_1")
    loaded_c2 = load_dataset_b_case_from_zip(zip_path, "15docker_001", cluster_mode="cluster_2")

    assert len(loaded_all.invocations) == 5
    # Preserves original relative order of cluster 1 rows (t1->docker_003, t1->docker_002, t2->docker_003).
    assert loaded_c1.invocations["latency"].tolist() == [1.0, 2.0, 3.0]
    assert loaded_c1.invocations["target"].tolist() == ["docker_003", "docker_002", "docker_003"]
    assert loaded_c2.invocations["latency"].tolist() == [25.0, 30.0]
    assert loaded_c2.invocations["target"].tolist() == ["docker_002", "docker_003"]
    assert len(loaded_c1.invocations) + len(loaded_c2.invocations) == len(loaded_all.invocations)

    with pytest.raises(ValueError, match="Expected 2 time clusters"):
        load_dataset_b_case_from_zip(zip_path, "0docker_002", cluster_mode="cluster_1")


def test_care_blend_zero_parity_assertion_and_checkpoint_key() -> None:
    """Parity assertion catches score/rank divergence and checkpoint key changes across versions."""
    r1 = [RankedService("a", 0.9, 1, 1, 0, None)]
    r2_ok = [RankedService("a", 0.9 + 1e-13, 1, 1, 0, None)]
    r2_bad = [RankedService("a", 0.89, 1, 1, 0, None)]
    assert_care_blend_zero_parity(r1, r2_ok, "0docker_001", "authors")
    with pytest.raises(AssertionError, match="score mismatch"):
        assert_care_blend_zero_parity(r1, r2_bad, "0docker_001", "authors")

    k1 = build_checkpoint_key("commit_a" * 5, "proto_a" * 8, "code_a" * 8, "cache_a" * 8)
    k2 = build_checkpoint_key("commit_b" * 5, "proto_a" * 8, "code_a" * 8, "cache_a" * 8)
    k3 = build_checkpoint_key("commit_a" * 5, "proto_b" * 8, "code_a" * 8, "cache_a" * 8)
    assert k1 != k2
    assert k1 != k3


def test_synthetic_ranking_runner_handles_misses_failures_and_metadata(tmp_path: Path) -> None:
    """Synthetic end-to-end test covers all runs, blend=0 parity, misses, failures, and cache check."""
    zip_path = tmp_path / "B_rank_synth.zip"
    hist_csv = "\n".join(
        [
            "trace_id,timestamp,latency,succ,source,target",
            "h1,2020-04-21 00:00:01.000000+08:00,10.0,True,docker_001,docker_002",
            "h2,2020-04-21 00:00:02.000000+08:00,12.0,True,docker_001,docker_002",
            "h3,2020-04-21 00:00:03.000000+08:00,11.0,True,docker_001,docker_003",
            "h4,2020-04-21 00:00:04.000000+08:00,13.0,True,docker_001,docker_003",
        ]
    )
    single_csv = "\n".join(
        [
            "trace_id,timestamp,latency,succ,source,target",
            "t1,2020-04-21 00:17:00.000000+08:00,11.0,True,docker_001,docker_002",
            "t2,2020-04-21 00:17:01.000000+08:00,10.5,True,docker_001,docker_003",
            "t3,2020-04-21 00:17:02.000000+08:00,180.0,True,docker_001,docker_002",
        ]
    )
    # In 15docker_003, root cause docker_003 exists only in cluster 2, so cluster 1 records a miss.
    two_cluster_missing_rc_csv = "\n".join(
        [
            "trace_id,timestamp,latency,succ,source,target",
            "t1,2020-04-23 12:47:00.000000+08:00,11.0,True,docker_001,docker_002",
            "t2,2020-04-23 12:47:01.000000+08:00,95.0,True,docker_001,docker_002",
            "t1,2020-04-24 00:47:00.000000+08:00,25.0,True,docker_001,docker_003",
            "t2,2020-04-24 00:47:01.000000+08:00,140.0,True,docker_001,docker_003",
        ]
    )
    # Wait: 15docker_001 is in TWO_CLUSTER_CASES, so name it 15docker_001 (root docker_001) or 16docker_007
    # Wait: use 16docker_007 so root docker_007 is absent in cluster 1 and present in cluster 2!
    two_cluster_16_csv = two_cluster_missing_rc_csv.replace("docker_003", "docker_007")
    with zipfile.ZipFile(zip_path, "w") as archive:
        archive.writestr("B/PreparedData/historical_data.csv", hist_csv)
        archive.writestr("B/PreparedData/0docker_002.csv", single_csv)
        archive.writestr("B/PreparedData/16docker_007.csv", two_cluster_16_csv)
        # Deliberately omit 1docker_001.csv so failure recording (not silent skip) is tested.

    zip_md5 = hashlib.md5(zip_path.read_bytes()).hexdigest()
    cache_path = tmp_path / "cache.json"
    real_proto = json.loads(Path("configs/dataset_b_protocol.json").read_text(encoding="utf-8"))
    synth_proto = dict(real_proto)
    synth_proto["archive_path"] = str(zip_path)
    synth_proto["archive_md5"] = zip_md5
    synth_proto["memory_and_streaming_constraints"] = {
        **real_proto["memory_and_streaming_constraints"],
        "history_cache_path": str(cache_path),
    }
    synth_proto["primary_case_ids_n25"] = ["0docker_002", "16docker_007"]
    synth_proto["remaining_case_ids_n8"] = ["1docker_001"]
    proto_path = tmp_path / "proto.json"
    proto_path.write_text(json.dumps(synth_proto, indent=2), encoding="utf-8")

    # Seed a corrupted cache file so validation triggers a clean rebuild.
    cache_path.write_text(json.dumps({"metrics": ["latency"], "edge_count": 99, "edges": {}}), encoding="utf-8")

    ok_flag, reason = validate_history_cache_payload({"metrics": ["latency"], "edge_count": 99, "edges": {}}, expected_edge_count=2)
    assert not ok_flag and "mismatch" in reason

    out_prim = tmp_path / "primary.json"
    out_sec = tmp_path / "secondary.json"
    out_md = tmp_path / "report.md"
    ckpt_root = tmp_path / "ckpts"

    prim, sec = run_dataset_b_ranking_pipeline(
        protocol_path=proto_path,
        output_primary_json=out_prim,
        output_secondary_json=out_sec,
        output_report_md=out_md,
        checkpoint_root=ckpt_root,
        expected_edge_count=2,
        git_commit_override="deadbeef1234567890",
    )

    assert prim["metadata"]["archive_md5"] == zip_md5
    assert prim["metadata"]["history_cache_edge_count"] == 2
    assert prim["metadata"]["history_cache_rebuilt"] is True
    assert prim["cases"]["0docker_002"]["profiles"]["authors"]["care_blend_0"]["care_blend0_parity_verified"] is True
    assert prim["cases"]["1docker_001"]["status"] == "failed"
    assert "KeyError" in prim["cases"]["1docker_001"]["failure_reason"]

    # In cluster 1 of 16docker_007, docker_007 is absent -> recorded as miss, not skipped.
    c1_case = sec["secondary_runs"]["cluster_1_only_15_to_25"]["cases"]["16docker_007"]
    assert c1_case["profiles"]["authors"]["soft_care_frozen"]["status"] == "miss"
    assert c1_case["profiles"]["authors"]["soft_care_frozen"]["miss_reason"] == "root_cause_absent_from_services"
    # Cluster 2 of 16docker_007 has docker_007 present -> ok.
    c2_case = sec["secondary_runs"]["cluster_2_only_15_to_25"]["cases"]["16docker_007"]
    assert c2_case["profiles"]["authors"]["soft_care_frozen"]["status"] == "ok"

    # N=33 keeps failed 1docker_001 in total_cases=3 and excludes it from MAR observable_cases.
    n33_soft = prim["aggregates"]["n33_all"]["authors"]["soft_care_frozen"]["worst_case"]
    assert n33_soft["total_cases"] == 3
    assert n33_soft["observable_cases"] == 2
    assert "1docker_001" in n33_soft["unranked_cases"]

    # Second run reuses checkpoint cleanly, then protocol change forces a fresh checkpoint dir.
    prim_2, _ = run_dataset_b_ranking_pipeline(
        protocol_path=proto_path,
        output_primary_json=out_prim,
        output_secondary_json=out_sec,
        output_report_md=out_md,
        checkpoint_root=ckpt_root,
        expected_edge_count=2,
        git_commit_override="deadbeef1234567890",
    )
    assert prim_2["metadata"]["checkpoint_key"] == prim["metadata"]["checkpoint_key"]

    prim_3, _ = run_dataset_b_ranking_pipeline(
        protocol_path=proto_path,
        output_primary_json=out_prim,
        output_secondary_json=out_sec,
        output_report_md=out_md,
        checkpoint_root=ckpt_root,
        expected_edge_count=2,
        git_commit_override="cafebabe1234567890",
    )
    assert prim_3["metadata"]["checkpoint_key"] != prim["metadata"]["checkpoint_key"]
