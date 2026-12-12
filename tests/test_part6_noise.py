"""Tests for Part 6 deterministic label-flipping, prepared Soft-CARE, and protocol lock."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from care_rca.config import get_profile
from care_rca.data_loader import FaultCaseSummary, LoadedFaultCase, load_fault_case
from care_rca.history_cache import infer_layout_for_metrics, load_or_build_all_history_caches
from care_rca.noise import extract_trace_ground_truth_labels, flip_trace_labels
from care_rca.soft_care import (
    SoftCareParams,
    prepare_soft_care_case,
    run_soft_care_case,
    run_soft_care_from_prepared,
)

DATASET_ROOT = Path("data/raw/A")
CACHE_DIR = Path("data/processed")
PROTOCOL_PATH = Path("configs/part6_tuning_protocol.json")


def test_part6_protocol_specifies_five_seeds_tuning_only_and_selection_metric() -> None:
    """Verify committed Part 6 protocol enforces 5 seeds, tuning-only split, and selection rule."""
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    assert protocol["partition_used"] == "tuning"
    assert protocol["held_out_partition_untouched"] == "evaluation"
    assert protocol["tuning_case_count"] == 60
    assert protocol["noise_levels"] == [0.0, 0.05, 0.10, 0.15, 0.20, 0.30]
    assert len(protocol["seeds"]) == 5
    assert protocol["blended_grid"]["blend"] == [0.25, 0.50, 0.75]
    assert protocol["severity_only_grid"]["blend"] == 1.0
    assert protocol["selection_metric"]["primary"] == "mean_worst_case_recall_at_1_across_noise_levels"
    assert protocol["selection_metric"]["tie_breaker"] == "lowest_mean_worst_case_mar_across_noise_levels"


def test_flip_trace_labels_is_deterministic_exact_fraction_and_order_independent() -> None:
    """Identical flips must depend only on (seed, noise_rate, case_id), not trace dict insertion order."""
    clean_forward = {f"T{i:03d}": (1 if i < 20 else 0) for i in range(100)}
    clean_reversed = dict(reversed(list(clean_forward.items())))

    flipped_a = flip_trace_labels(clean_forward, noise_rate=0.15, seed=101, case_id="case_x")
    flipped_b = flip_trace_labels(clean_reversed, noise_rate=0.15, seed=101, case_id="case_x")
    flipped_other_seed = flip_trace_labels(clean_forward, noise_rate=0.15, seed=202, case_id="case_x")

    assert flipped_a == flipped_b
    diff_count = sum(1 for tid, val in clean_forward.items() if flipped_a[tid] != val)
    assert diff_count == 15
    assert flipped_other_seed != flipped_a
    assert flip_trace_labels(clean_forward, noise_rate=0.0, seed=101, case_id="case_x") == clean_forward


def test_prepared_soft_care_matches_run_soft_care_case_exactly() -> None:
    """Precomputed Stage 1 must produce bit-identical scores and ranks with custom flipped labels."""
    if not DATASET_ROOT.is_dir():
        pytest.skip("data/raw/A/ absent; skipping prepared Soft-CARE real-case test.")

    case_path = DATASET_ROOT / "microservice" / "test" / "assurance_abort_1011.pkl"
    loaded = load_fault_case(case_path, "microservice")
    history = load_or_build_all_history_caches(DATASET_ROOT / "uninjection", CACHE_DIR)[
        infer_layout_for_metrics(loaded.summary.metrics)
    ]
    authors = get_profile("authors")
    paper = get_profile("paper")

    clean_labels = extract_trace_ground_truth_labels(loaded.invocations)
    flipped_labels = flip_trace_labels(clean_labels, noise_rate=0.20, seed=101, case_id=loaded.summary.case_id)
    params = SoftCareParams(blend=0.5, midpoint=2.5, steepness=1.0, evidence_severity_source="paper")

    prepared = prepare_soft_care_case(
        loaded, history, ranking_profiles=(authors, paper), evidence_sources=("paper", "authors")
    )
    res_fast = run_soft_care_from_prepared(
        prepared, authors, params, custom_trace_labels=flipped_labels
    )
    res_full = run_soft_care_case(
        loaded, history, authors, params, custom_trace_labels=flipped_labels
    )

    assert len(res_fast.ranked_services) == len(res_full.ranked_services)
    for fast_entry, full_entry in zip(res_fast.ranked_services, res_full.ranked_services):
        assert fast_entry.service == full_entry.service
        assert fast_entry.suspiciousness_score == pytest.approx(
            full_entry.suspiciousness_score, abs=1e-12
        )
        assert fast_entry.worst_case_rank == full_entry.worst_case_rank
        assert fast_entry.dense_rank == full_entry.dense_rank
