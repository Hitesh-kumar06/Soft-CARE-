"""Loader and validator for the fixed-seed tuning/evaluation dataset split."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

DEFAULT_SPLIT_PATH = Path("configs/dataset_split.json")


@dataclass(frozen=True)
class SplitEntry:
    """One fault case assigned to either the tuning or held-out evaluation partition."""

    category: str
    case_id: str
    relative_path: Path


@dataclass(frozen=True)
class DatasetSplit:
    """Stratified fixed-seed split partitioning fault cases into tuning and evaluation sets."""

    seed: int
    target_tuning_fraction: float
    counts: dict[str, dict[str, int]]
    tuning: tuple[SplitEntry, ...]
    evaluation: tuple[SplitEntry, ...]


def _parse_entries(raw_entries: list[dict[str, Any]]) -> tuple[SplitEntry, ...]:
    """Convert raw JSON entry records into typed SplitEntry objects."""
    return tuple(
        SplitEntry(
            category=str(item["category"]),
            case_id=str(item["case_id"]),
            relative_path=Path(str(item["relative_path"])),
        )
        for item in raw_entries
    )


def load_dataset_split(split_path: Path = DEFAULT_SPLIT_PATH) -> DatasetSplit:
    """Load and validate the fixed-seed tuning/evaluation split JSON."""
    with split_path.open("r", encoding="utf-8") as handle:
        raw: dict[str, Any] = json.load(handle)

    tuning = _parse_entries(raw["tuning"])
    evaluation = _parse_entries(raw["evaluation"])

    tuning_ids = {entry.case_id for entry in tuning}
    eval_ids = {entry.case_id for entry in evaluation}
    overlap = tuning_ids & eval_ids
    if overlap:
        raise ValueError(f"Tuning and evaluation splits overlap on cases: {sorted(overlap)}")

    return DatasetSplit(
        seed=int(raw["seed"]),
        target_tuning_fraction=float(raw["target_tuning_fraction"]),
        counts={str(cat): dict(spec) for cat, spec in raw["counts"].items()},
        tuning=tuning,
        evaluation=evaluation,
    )
