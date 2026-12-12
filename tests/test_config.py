"""Tests for named CARE reproduction and paper configuration presets."""

from __future__ import annotations

from pathlib import Path

from care_rca.config import (
    BUILTIN_PROFILES,
    DEFAULT_PROFILES_PATH,
    DEFAULT_REPRODUCTION_PROFILE,
    get_profile,
    load_profiles,
)


def test_default_reproduction_profile_is_authors() -> None:
    assert DEFAULT_REPRODUCTION_PROFILE == "authors"
    authors = get_profile()
    assert authors.name == "authors"
    assert authors.baseline_mode == "empirical"
    assert authors.std_floor_mode == "authors_code"
    assert authors.normal_edge_weight_mode == "sum_alpha"
    assert authors.community_heuristic_traversal == "outgoing_only"
    assert authors.community_heuristic_sort == "descending"
    assert authors.spectrum_non_coverage_mode == "invocation_else"
    assert authors.allowed_metrics is None


def test_paper_profile_matches_paper_rules_with_project_floor() -> None:
    paper = get_profile("paper")
    assert paper.baseline_mode == "historical"
    assert paper.std_floor_mode == "project_unified"
    assert paper.normal_edge_weight_mode == "frequency"
    assert paper.community_heuristic_traversal == "bidirectional"
    assert paper.community_heuristic_sort == "descending"
    assert paper.spectrum_non_coverage_mode == "trace_exclusion"
    assert paper.allowed_metrics is None


def test_diagnostic_lat_http_is_separate_labelled_preset() -> None:
    diag = get_profile("diagnostic_lat_http")
    assert diag.baseline_mode == "historical"
    assert diag.allowed_metrics == ("latency", "http_status")


def test_yaml_profiles_match_builtin_presets() -> None:
    yaml_profiles = load_profiles(Path(DEFAULT_PROFILES_PATH))
    assert yaml_profiles == BUILTIN_PROFILES
