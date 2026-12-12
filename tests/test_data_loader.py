"""Unit tests for the TraceRCA TrainTicket data loader using hand-made examples."""

from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from care_rca.data_loader import (
    discover_fault_cases,
    iter_fault_cases,
    load_fault_case,
    parse_root_causes,
)


def _write_pickle(target_path: Path, payload: object) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with target_path.open("wb") as handle:
        pickle.dump(payload, handle)


def test_parse_root_causes_handles_single_double_and_api_names() -> None:
    assert parse_root_causes("basic_abort_1011.pkl", "microservice") == ("ts-basic-service",)
    assert parse_root_causes("assurance+seat_cpu_1021.pkl", "double_roots") == (
        "ts-assurance-service",
        "ts-seat-service",
    )
    assert parse_root_causes("station_delay_0402.pkl", "api") == ("station",)
    assert parse_root_causes("travel-plan_delay_0430.pkl", "container") == ("travel-plan",)


def test_load_fault_case_microservice_keeps_dataset_label_separate(tmp_path: Path) -> None:
    sample_traces = [
        {
            "trace_id": "trace-normal-1",
            "timestamp": [1000.0, 1001.0],
            "endtime": [1005.0, 1004.0],
            "latency": [5.0, 3.0],
            "http_status": [200.0, 200.0],
            "cpu_use": [0.1, 0.2],
            "mem_use_percent": [0.3, 0.3],
            "mem_use_amount": [1024.0, 1024.0],
            "file_write_rate": [0.0, 0.0],
            "file_read_rate": [0.0, 0.0],
            "net_send_rate": [10.0, 20.0],
            "net_receive_rate": [15.0, 25.0],
            "s_t": [("ts-ui-dashboard", "ts-travel-service"), ("ts-travel-service", "ts-basic-service")],
            "label": 0,
        },
        {
            "trace_id": "trace-abnormal-1",
            "timestamp": [2000.0],
            "endtime": [2500.0],
            "latency": [500.0],
            "http_status": [500.0],
            "cpu_use": [0.9],
            "mem_use_percent": [0.5],
            "mem_use_amount": [2048.0],
            "file_write_rate": [1.0],
            "file_read_rate": [2.0],
            "net_send_rate": [30.0],
            "net_receive_rate": [40.0],
            "s_t": [("ts-travel-service", "ts-basic-service")],
            "label": 1,
        },
    ]
    case_path = tmp_path / "microservice" / "test" / "basic_abort_1011.pkl"
    _write_pickle(case_path, sample_traces)

    loaded = load_fault_case(case_path, "microservice")

    assert loaded.summary.case_id == "basic_abort_1011"
    assert loaded.summary.trace_count == 2
    assert loaded.summary.abnormal_trace_count == 1
    assert loaded.summary.services == ("ts-basic-service", "ts-travel-service", "ts-ui-dashboard")
    assert len(loaded.summary.metrics) == 9
    assert loaded.summary.true_root_causes == ("ts-basic-service",)
    assert "dataset_label" in loaded.invocations.columns
    assert "detector_label" not in loaded.invocations.columns
    assert "label" not in loaded.invocations.columns
    assert len(loaded.invocations) == 3


def test_load_fault_case_api_normalizes_string_http_status(tmp_path: Path) -> None:
    api_traces = [
        {
            "trace_id": "api-1",
            "timestamp": [10.0],
            "endtime": [15.0],
            "latency": [5.0],
            "http_status": ["200"],
            "s_t": [("ui-dashboard", "station")],
            "label": 0,
        }
    ]
    case_path = tmp_path / "API" / "test" / "station_delay_0414.pkl"
    _write_pickle(case_path, api_traces)

    loaded = load_fault_case(case_path, "api")

    assert loaded.summary.metrics == ("latency", "http_status")
    assert loaded.summary.true_root_causes == ("station",)
    assert pd.api.types.is_numeric_dtype(loaded.invocations["http_status"])
    assert loaded.invocations.loc[0, "http_status"] == 200


def test_discover_and_iter_deduplicates_double_roots(tmp_path: Path) -> None:
    single_trace = [
        {
            "trace_id": "t1",
            "timestamp": [1.0],
            "endtime": [2.0],
            "latency": [1.0],
            "http_status": [200.0],
            "s_t": [("ts-a-service", "ts-b-service")],
            "label": 0,
        }
    ]
    _write_pickle(tmp_path / "microservice" / "test" / "a_cpu_1001.pkl", single_trace)
    _write_pickle(tmp_path / "microservice" / "test" / "a+b_cpu_1002.pkl", single_trace)
    _write_pickle(tmp_path / "microservice" / "double_roots" / "a+b_cpu_1002.pkl", single_trace)
    _write_pickle(tmp_path / "API" / "test" / "a_delay_0401.pkl", single_trace)
    _write_pickle(tmp_path / "container" / "test" / "b_delay_0402.pkl", single_trace)

    discovered = discover_fault_cases(tmp_path)
    assert [(cat, path.name) for cat, path in discovered] == [
        ("microservice", "a_cpu_1001.pkl"),
        ("double_roots", "a+b_cpu_1002.pkl"),
        ("api", "a_delay_0401.pkl"),
        ("container", "b_delay_0402.pkl"),
    ]

    streamed_ids = [case.summary.case_id for case in iter_fault_cases(discovered)]
    assert streamed_ids == ["a_cpu_1001", "a+b_cpu_1002", "a_delay_0401", "b_delay_0402"]
