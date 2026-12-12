"""Unit tests for CARE Stage 1: history cache, feature selection, detection, severity, and SCGs."""

from __future__ import annotations

import math
from pathlib import Path
import pickle

import pandas as pd
import pytest

from care_rca.anomaly_detection import detect_and_score_invocations
from care_rca.call_graph import build_service_call_graphs
from care_rca.feature_selection import select_affected_metrics
from care_rca.history_cache import (
    EdgeMetricStats,
    NINE_METRIC_LAYOUT,
    TWO_METRIC_LAYOUT,
    compute_std_floor,
    infer_layout_for_metrics,
    load_or_build_all_history_caches,
)


def _write_pickle(target_path: Path, payload: object) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("wb") as handle:
        pickle.dump(payload, handle)


def test_hand_worked_severity_and_weighted_call_graphs() -> None:
    """Hand-worked Table II style example for Algorithm 1 severity and Eq. 3 SCGs."""
    # History for A->B: latency mean=10, std=2 -> floored_std = max(2, 10*0.01+0.01) = 2.0
    # History for B->C: latency mean=10, std=2 -> floored_std = 2.0
    history_stats = {
        ("A", "B"): {
            "latency": EdgeMetricStats(
                count=4, mean=10.0, std=2.0, floored_std=2.0, alpha_reference=0.5
            )
        },
        ("B", "C"): {
            "latency": EdgeMetricStats(
                count=4, mean=10.0, std=2.0, floored_std=2.0, alpha_reference=0.5
            )
        },
    }

    # T1: A->B (lat=16, |16-10|/2 = 3.0 > 1 -> abnormal, alpha=3.0) and B->C (lat=11, |11-10|/2 = 0.5 <= 1 -> alpha=1.0)
    # T2: A->B (lat=14, |14-10|/2 = 2.0 > 1 -> abnormal, alpha=2.0)
    # T3: B->C (lat=10, |10-10|/2 = 0.0 <= 1 -> normal, alpha=1.0)
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "A", "target": "B", "latency": 16.0, "dataset_label": 0},
            {"trace_id": "T1", "source": "B", "target": "C", "latency": 11.0, "dataset_label": 0},
            {"trace_id": "T2", "source": "A", "target": "B", "latency": 14.0, "dataset_label": 0},
            {"trace_id": "T3", "source": "B", "target": "C", "latency": 10.0, "dataset_label": 0},
        ]
    )

    affected = {("A", "B"): ("latency",), ("B", "C"): ("latency",)}
    result = detect_and_score_invocations(
        invocations=invocations,
        affected_metrics_by_edge=affected,
        history_stats=history_stats,
        baseline_mode="historical",
        th2=1.0,
    )

    annotated = result.annotated_invocations
    assert result.abnormal_trace_ids == frozenset({"T1", "T2"})
    assert result.fallback_invocation_count == 0
    # T1's B->C invocation is normal at invocation level (0), yet trace_detector_label=1 because A->B failed.
    assert annotated["invocation_detector_label"].tolist() == [1, 0, 1, 0]
    assert annotated["trace_detector_label"].tolist() == [1, 1, 1, 0]
    assert annotated["anomaly_severity"].tolist() == pytest.approx([3.0, 1.0, 2.0, 1.0])
    assert result.max_alpha == pytest.approx(3.0)
    assert result.median_alpha == pytest.approx(1.5)

    graphs = build_service_call_graphs(annotated, normal_edge_weight_mode="frequency")
    assert graphs.abnormal_scg["A"]["B"]["weight"] == pytest.approx(5.0)  # 3.0 + 2.0
    assert graphs.abnormal_scg["B"]["C"]["weight"] == pytest.approx(1.0)
    assert graphs.normal_scg["B"]["C"]["weight"] == pytest.approx(1.0)


def test_zero_variance_history_floor_prevents_inf_and_nan() -> None:
    """Zero-std historical http_status=200 uses scale floor and yields finite alpha on 500."""
    history_stats = {
        ("gw", "auth"): {
            "http_status": EdgeMetricStats(
                count=10,
                mean=200.0,
                std=0.0,
                floored_std=compute_std_floor(200.0, 0.0),  # 2.01
                alpha_reference=0.0,
            )
        }
    }
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "gw", "target": "auth", "http_status": 500.0},
            {"trace_id": "T2", "source": "gw", "target": "auth", "http_status": 200.0},
        ]
    )
    feature_res = select_affected_metrics(invocations, ("http_status",), history_stats, th1=0.1)
    assert feature_res.affected_metrics_by_edge[("gw", "auth")] == ("http_status",)

    det_res = detect_and_score_invocations(
        invocations,
        feature_res.affected_metrics_by_edge,
        history_stats=history_stats,
        baseline_mode="historical",
    )
    expected_alpha = abs(500.0 - 200.0) / 2.01
    assert math.isfinite(det_res.max_alpha)
    assert det_res.annotated_invocations["anomaly_severity"].tolist() == pytest.approx(
        [expected_alpha, 1.0]
    )


def test_historical_vs_empirical_flag_and_missing_history_fallback() -> None:
    """Verify baseline_mode switch and explicit fallback tracking for unseen edges."""
    history_stats = {
        ("svc_a", "svc_b"): {
            "latency": EdgeMetricStats(
                count=5, mean=10.0, std=1.0, floored_std=1.0, alpha_reference=0.5
            )
        }
    }
    # svc_a->svc_b is uniformly shifted to 20.0 (std=0 inside fault window, but +10 sigma vs history!).
    # svc_b->svc_unseen has no history and triggers empirical fallback.
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "svc_a", "target": "svc_b", "latency": 20.0},
            {"trace_id": "T2", "source": "svc_a", "target": "svc_b", "latency": 20.0},
            {"trace_id": "T1", "source": "svc_b", "target": "svc_unseen", "latency": 100.0},
            {"trace_id": "T2", "source": "svc_b", "target": "svc_unseen", "latency": 5.0},
        ]
    )

    feature_res = select_affected_metrics(invocations, ("latency",), history_stats, th1=0.1)
    assert feature_res.missing_history_edges == (("svc_b", "svc_unseen"),)

    hist_det = detect_and_score_invocations(
        invocations,
        feature_res.affected_metrics_by_edge,
        history_stats=history_stats,
        baseline_mode="historical",
    )
    emp_det = detect_and_score_invocations(
        invocations,
        feature_res.affected_metrics_by_edge,
        history_stats=history_stats,
        baseline_mode="empirical",
    )

    assert hist_det.missing_history_edges == (("svc_b", "svc_unseen"),)
    assert hist_det.fallback_invocation_count == 2
    assert hist_det.total_invocation_count == 4
    # Against historical mean=10, 20.0 is flagged abnormal; against empirical mean=20, 20.0 is normal.
    assert hist_det.annotated_invocations["invocation_detector_label"].tolist()[:2] == [1, 1]
    assert emp_det.annotated_invocations["invocation_detector_label"].tolist()[:2] == [0, 0]


def test_normal_edge_weight_mode_frequency_vs_sum_alpha() -> None:
    """Confirm normal_edge_weight_mode distinguishes frequency from sum_alpha when alpha > 1."""
    annotated = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "A", "target": "B", "trace_detector_label": 0, "anomaly_severity": 1.5},
            {"trace_id": "T2", "source": "A", "target": "B", "trace_detector_label": 0, "anomaly_severity": 2.0},
        ]
    )
    freq_graphs = build_service_call_graphs(annotated, normal_edge_weight_mode="frequency")
    alpha_graphs = build_service_call_graphs(annotated, normal_edge_weight_mode="sum_alpha")
    assert freq_graphs.normal_scg["A"]["B"]["weight"] == pytest.approx(2.0)
    assert alpha_graphs.normal_scg["A"]["B"]["weight"] == pytest.approx(3.5)


def test_streaming_history_cache_separates_2metric_and_9metric_layouts(tmp_path: Path) -> None:
    """Verify streaming cache builder groups short/2-metric and full/9-metric history files."""
    uninjection_dir = tmp_path / "uninjection"
    cache_dir = tmp_path / "cache"

    two_metric_traces = [
        {
            "trace_id": "u1",
            "timestamp": [1.0],
            "endtime": [2.0],
            "latency": [10.0],
            "http_status": ["200"],
            "s_t": [("ui-dashboard", "station")],
            "label": 0,
        },
        {
            "trace_id": "u2",
            "timestamp": [3.0],
            "endtime": [4.0],
            "latency": [14.0],
            "http_status": ["200"],
            "s_t": [("ui-dashboard", "station")],
            "label": 0,
        },
    ]
    nine_metric_traces = [
        {
            "trace_id": "u3",
            "timestamp": [1.0],
            "endtime": [2.0],
            "latency": [100.0],
            "http_status": [200.0],
            "cpu_use": [0.2],
            "mem_use_percent": [0.1],
            "mem_use_amount": [1024.0],
            "file_write_rate": [0.0],
            "file_read_rate": [0.0],
            "net_send_rate": [10.0],
            "net_receive_rate": [20.0],
            "s_t": [("ts-ui-dashboard", "ts-station-service")],
            "label": 0,
        }
    ]
    _write_pickle(uninjection_dir / "1.pkl", two_metric_traces)
    _write_pickle(uninjection_dir / "3.pkl", nine_metric_traces)

    caches = load_or_build_all_history_caches(uninjection_dir, cache_dir)
    assert infer_layout_for_metrics(("latency", "http_status")) == TWO_METRIC_LAYOUT
    assert infer_layout_for_metrics(
        (
            "latency",
            "http_status",
            "cpu_use",
            "mem_use_percent",
            "mem_use_amount",
            "file_write_rate",
            "file_read_rate",
            "net_send_rate",
            "net_receive_rate",
        )
    ) == NINE_METRIC_LAYOUT

    two_stats = caches[TWO_METRIC_LAYOUT][("ui-dashboard", "station")]["latency"]
    assert two_stats.count == 2
    assert two_stats.mean == pytest.approx(12.0)
    assert two_stats.std == pytest.approx(2.0)
    assert two_stats.alpha_reference == pytest.approx(1.0)  # |10-12|=2, |14-12|=2 -> mad=2 / std=2

    nine_stats = caches[NINE_METRIC_LAYOUT][("ts-ui-dashboard", "ts-station-service")]["cpu_use"]
    assert nine_stats.count == 1
    assert nine_stats.mean == pytest.approx(0.2)
    assert nine_stats.std == pytest.approx(0.0)
    assert nine_stats.floored_std == pytest.approx(0.2 * 0.01 + 0.01)


def test_detection_never_depends_on_dataset_label() -> None:
    """Flipping dataset_label must leave detector_label and anomaly_severity unchanged."""
    history_stats = {
        ("A", "B"): {
            "latency": EdgeMetricStats(
                count=5, mean=10.0, std=1.0, floored_std=1.0, alpha_reference=0.5
            )
        }
    }
    base_df = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "A", "target": "B", "latency": 15.0, "dataset_label": 0},
            {"trace_id": "T2", "source": "A", "target": "B", "latency": 10.0, "dataset_label": 1},
        ]
    )
    flipped_df = base_df.copy()
    flipped_df["dataset_label"] = [1, 0]

    res_a = detect_and_score_invocations(
        base_df, {("A", "B"): ("latency",)}, history_stats=history_stats, baseline_mode="historical"
    )
    res_b = detect_and_score_invocations(
        flipped_df, {("A", "B"): ("latency",)}, history_stats=history_stats, baseline_mode="historical"
    )
    assert (
        res_a.annotated_invocations["trace_detector_label"].tolist()
        == res_b.annotated_invocations["trace_detector_label"].tolist()
    )
    assert (
        res_a.annotated_invocations["anomaly_severity"].tolist()
        == res_b.annotated_invocations["anomaly_severity"].tolist()
    )


def test_authors_code_std_floor_mode_uses_0_1_detection_and_1e_10_severity() -> None:
    """Verify authors_code mode applies 0.1 floor for detection and 1e-10 for severity."""
    # Deviation of 0.05 on std=0 is <= 0.1 (not detected) yet 0.05 / 1e-10 = 5e8 in severity.
    invocations = pd.DataFrame(
        [
            {"trace_id": "T1", "source": "A", "target": "B", "cpu_use": 0.10},
            {"trace_id": "T2", "source": "A", "target": "B", "cpu_use": 0.10},
        ]
    )
    history_stats = {
        ("A", "B"): {
            "cpu_use": EdgeMetricStats(
                count=5, mean=0.05, std=0.0, floored_std=0.0105, alpha_reference=0.0
            )
        }
    }
    affected = {("A", "B"): ("cpu_use",)}

    unified_res = detect_and_score_invocations(
        invocations,
        affected,
        history_stats=history_stats,
        baseline_mode="historical",
        std_floor_mode="project_unified",
    )
    authors_res = detect_and_score_invocations(
        invocations,
        affected,
        history_stats=history_stats,
        baseline_mode="historical",
        std_floor_mode="authors_code",
    )

    assert unified_res.annotated_invocations["trace_detector_label"].tolist() == [1, 1]
    assert authors_res.annotated_invocations["trace_detector_label"].tolist() == [0, 0]
    assert authors_res.max_alpha == pytest.approx(0.05 / 1e-10)
