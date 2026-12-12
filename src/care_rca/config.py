"""Named configuration profiles for CARE reproduction and paper comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from care_rca.anomaly_detection import BaselineMode, StdFloorMode
from care_rca.call_graph import NormalEdgeWeightMode

DEFAULT_PROFILES_PATH = Path("configs/profiles.yaml")
DEFAULT_REPRODUCTION_PROFILE = "authors"


@dataclass(frozen=True)
class CareStage1Profile:
    """Configuration preset for CARE Stage 1 execution."""

    name: str
    description: str
    baseline_mode: BaselineMode
    std_floor_mode: StdFloorMode
    normal_edge_weight_mode: NormalEdgeWeightMode
    allowed_metrics: tuple[str, ...] | None
    th1: float = 0.1
    th2: float = 1.0


BUILTIN_PROFILES: dict[str, CareStage1Profile] = {
    "authors": CareStage1Profile(
        name="authors",
        description="Main reproduction profile matching reference_care Stage 1 behavior.",
        baseline_mode="empirical",
        std_floor_mode="authors_code",
        normal_edge_weight_mode="sum_alpha",
        allowed_metrics=None,
        th1=0.1,
        th2=1.0,
    ),
    "paper": CareStage1Profile(
        name="paper",
        description=(
            "Paper-text profile (historical baseline, frequency normal weights, "
            "project_unified floor since paper specifies no floor)."
        ),
        baseline_mode="historical",
        std_floor_mode="project_unified",
        normal_edge_weight_mode="frequency",
        allowed_metrics=None,
        th1=0.1,
        th2=1.0,
    ),
    "diagnostic_lat_http": CareStage1Profile(
        name="diagnostic_lat_http",
        description=(
            "Labelled diagnostic only (not a main profile): historical baseline restricted to latency and http_status."
        ),
        baseline_mode="historical",
        std_floor_mode="project_unified",
        normal_edge_weight_mode="frequency",
        allowed_metrics=("latency", "http_status"),
        th1=0.1,
        th2=1.0,
    ),
}


def _parse_profile(name: str, raw: dict[str, Any]) -> CareStage1Profile:
    """Validate and construct a CareStage1Profile from a YAML dictionary."""
    allowed_raw = raw.get("allowed_metrics")
    allowed_metrics = tuple(str(m) for m in allowed_raw) if allowed_raw is not None else None
    return CareStage1Profile(
        name=name,
        description=str(raw.get("description", "")),
        baseline_mode=raw["baseline_mode"],
        std_floor_mode=raw["std_floor_mode"],
        normal_edge_weight_mode=raw["normal_edge_weight_mode"],
        allowed_metrics=allowed_metrics,
        th1=float(raw.get("th1", 0.1)),
        th2=float(raw.get("th2", 1.0)),
    )


def load_profiles(profiles_path: Path = DEFAULT_PROFILES_PATH) -> dict[str, CareStage1Profile]:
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
) -> CareStage1Profile:
    """Return one named CARE profile by name."""
    profiles = load_profiles(profiles_path)
    if profile_name not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown CARE profile '{profile_name}'. Available: {available}")
    return profiles[profile_name]
