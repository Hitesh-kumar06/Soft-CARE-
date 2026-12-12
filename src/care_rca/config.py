"""Named configuration profiles for CARE reproduction and paper comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from care_rca.anomaly_detection import BaselineMode, StdFloorMode
from care_rca.call_graph import NormalEdgeWeightMode

CommunityTraversalMode = Literal["outgoing_only", "bidirectional"]
CommunitySortMode = Literal["descending", "ascending"]
SpectrumNonCoverageMode = Literal["invocation_else", "trace_exclusion"]

DEFAULT_PROFILES_PATH = Path("configs/profiles.yaml")
DEFAULT_REPRODUCTION_PROFILE = "authors"


@dataclass(frozen=True)
class CareProfile:
    """Configuration preset for CARE Stage 1 through Stage 4 execution."""

    name: str
    description: str
    baseline_mode: BaselineMode
    std_floor_mode: StdFloorMode
    normal_edge_weight_mode: NormalEdgeWeightMode
    community_heuristic_traversal: CommunityTraversalMode
    community_heuristic_sort: CommunitySortMode
    community_weight_threshold: float
    pagerank_alpha: float
    node_score_weight: float
    community_score_weight: float
    allowed_metrics: tuple[str, ...] | None
    spectrum_non_coverage_mode: SpectrumNonCoverageMode = "invocation_else"
    th1: float = 0.1
    th2: float = 1.0


CareStage1Profile = CareProfile


BUILTIN_PROFILES: dict[str, CareProfile] = {
    "authors": CareProfile(
        name="authors",
        description="Main reproduction profile matching reference_care Stage 1 and Stage 2 behavior.",
        baseline_mode="empirical",
        std_floor_mode="authors_code",
        normal_edge_weight_mode="sum_alpha",
        community_heuristic_traversal="outgoing_only",
        community_heuristic_sort="descending",
        community_weight_threshold=1.0,
        pagerank_alpha=0.85,
        node_score_weight=0.2,
        community_score_weight=0.8,
        spectrum_non_coverage_mode="invocation_else",
        allowed_metrics=None,
        th1=0.1,
        th2=1.0,
    ),
    "paper": CareProfile(
        name="paper",
        description=(
            "Paper-text profile (historical baseline, frequency normal weights, "
            "project_unified floor since paper specifies no floor, bidirectional heuristic communities)."
        ),
        baseline_mode="historical",
        std_floor_mode="project_unified",
        normal_edge_weight_mode="frequency",
        community_heuristic_traversal="bidirectional",
        community_heuristic_sort="descending",
        community_weight_threshold=1.0,
        pagerank_alpha=0.85,
        node_score_weight=0.2,
        community_score_weight=0.8,
        spectrum_non_coverage_mode="trace_exclusion",
        allowed_metrics=None,
        th1=0.1,
        th2=1.0,
    ),
    "diagnostic_lat_http": CareProfile(
        name="diagnostic_lat_http",
        description=(
            "Labelled diagnostic only (not a main profile): historical baseline restricted to latency and http_status."
        ),
        baseline_mode="historical",
        std_floor_mode="project_unified",
        normal_edge_weight_mode="frequency",
        community_heuristic_traversal="bidirectional",
        community_heuristic_sort="descending",
        community_weight_threshold=1.0,
        pagerank_alpha=0.85,
        node_score_weight=0.2,
        community_score_weight=0.8,
        spectrum_non_coverage_mode="trace_exclusion",
        allowed_metrics=("latency", "http_status"),
        th1=0.1,
        th2=1.0,
    ),
}


def _parse_profile(name: str, raw: dict[str, Any]) -> CareProfile:
    """Validate and construct a CareProfile from a YAML dictionary."""
    allowed_raw = raw.get("allowed_metrics")
    allowed_metrics = tuple(str(m) for m in allowed_raw) if allowed_raw is not None else None
    return CareProfile(
        name=name,
        description=str(raw.get("description", "")),
        baseline_mode=raw["baseline_mode"],
        std_floor_mode=raw["std_floor_mode"],
        normal_edge_weight_mode=raw["normal_edge_weight_mode"],
        community_heuristic_traversal=raw.get("community_heuristic_traversal", "outgoing_only"),
        community_heuristic_sort=raw.get("community_heuristic_sort", "descending"),
        community_weight_threshold=float(raw.get("community_weight_threshold", 1.0)),
        pagerank_alpha=float(raw.get("pagerank_alpha", 0.85)),
        node_score_weight=float(raw.get("node_score_weight", 0.2)),
        community_score_weight=float(raw.get("community_score_weight", 0.8)),
        spectrum_non_coverage_mode=raw.get("spectrum_non_coverage_mode", "invocation_else"),
        allowed_metrics=allowed_metrics,
        th1=float(raw.get("th1", 0.1)),
        th2=float(raw.get("th2", 1.0)),
    )


def load_profiles(profiles_path: Path = DEFAULT_PROFILES_PATH) -> dict[str, CareProfile]:
    """Load named CARE profiles from YAML, falling back to built-in presets if absent."""
    if not profiles_path.is_file():
        return dict(BUILTIN_PROFILES)

    with profiles_path.open("r", encoding="utf-8") as handle:
        raw_config: dict[str, Any] = yaml.safe_load(handle)

    raw_profiles: dict[str, dict[str, Any]] = raw_config.get("profiles", {})
    return {name: _parse_profile(name, spec) for name, spec in raw_profiles.items()}


def get_profile(
    profile_name: str = DEFAULT_REPRODUCTION_PROFILE,
    profiles_path: Path = DEFAULT_PROFILES_PATH,
) -> CareProfile:
    """Return one named CARE profile by name."""
    profiles = load_profiles(profiles_path)
    if profile_name not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown CARE profile '{profile_name}'. Available: {available}")
    return profiles[profile_name]
