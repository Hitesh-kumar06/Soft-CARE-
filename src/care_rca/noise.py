"""Deterministic trace-label noise generator shared identically across methods."""

from __future__ import annotations

import hashlib
import random

import pandas as pd


def extract_trace_ground_truth_labels(invocations: pd.DataFrame) -> dict[str, int]:
    """Return deterministic {trace_id: dataset_label} mapping for one fault case."""
    if invocations.empty:
        return {}
    labels: dict[str, int] = {}
    for trace_id_raw, label_raw in invocations[
        ["trace_id", "dataset_label"]
    ].itertuples(index=False, name=None):
        trace_id = str(trace_id_raw)
        if trace_id not in labels:
            labels[trace_id] = int(label_raw)
    return labels


def _derive_case_seed(seed: int, noise_rate: float, case_id: str) -> int:
    """Derive a reproducible 64-bit RNG seed independent of execution order."""
    token = f"{seed}:{noise_rate:.6f}:{case_id}".encode("utf-8")
    digest = hashlib.sha256(token).digest()
    return int.from_bytes(digest[:8], byteorder="big")


def flip_trace_labels(
    clean_labels: dict[str, int],
    noise_rate: float,
    seed: int,
    case_id: str,
) -> dict[str, int]:
    """Flip exactly round(noise_rate * N) trace labels symmetrically (0 <-> 1)."""
    if not (0.0 <= noise_rate <= 1.0):
        raise ValueError(f"noise_rate must be in [0, 1], got {noise_rate}")
    if noise_rate == 0.0 or not clean_labels:
        return dict(clean_labels)

    ordered_trace_ids = sorted(clean_labels.keys())
    flip_count = round(noise_rate * len(ordered_trace_ids))
    rng = random.Random(_derive_case_seed(seed, noise_rate, case_id))
    indices = list(range(len(ordered_trace_ids)))
    rng.shuffle(indices)
    flip_set = {ordered_trace_ids[idx] for idx in indices[:flip_count]}

    return {
        trace_id: (1 - label if trace_id in flip_set else label)
        for trace_id, label in clean_labels.items()
    }
