"""Plain Spectrum-Based Fault Localization (SBFL) baseline from CARE Section II."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
from typing import Any

import pandas as pd

DEFAULT_TIE_TOLERANCE = 1e-12


@dataclass(frozen=True)
class ServiceSpectrum:
    """SBFL execution coverage counts for one service in a trace window."""

    service: str
    o_ef: int
    o_nf: int
    o_ep: int
    o_np: int


@dataclass(frozen=True)
class RankedService:
    """Suspiciousness score and tie-aware ranks for one service."""

    service: str
    suspiciousness_score: float
    worst_case_rank: int
    dense_rank: int
    tied_service_count: int
    spectrum: Any


def compute_trace_spectrum(
    invocations: pd.DataFrame,
    abnormal_trace_ids: set[str],
) -> dict[str, ServiceSpectrum]:
    """Compute <Oef, Onf, Oep, Onp> counts per service from trace coverage."""
    if invocations.empty:
        return {}

    trace_services: dict[str, set[str]] = defaultdict(set)
    observed_services: set[str] = set()

    for trace_id_raw, source_raw, target_raw in invocations[
        ["trace_id", "source", "target"]
    ].itertuples(index=False, name=None):
        trace_id = str(trace_id_raw)
        source_service = str(source_raw)
        target_service = str(target_raw)
        trace_services[trace_id].add(source_service)
        trace_services[trace_id].add(target_service)
        observed_services.add(source_service)
        observed_services.add(target_service)

    all_trace_ids = set(trace_services.keys())
    abnormal_traces_present = all_trace_ids & abnormal_trace_ids
    normal_traces_present = all_trace_ids - abnormal_traces_present

    total_abnormal = len(abnormal_traces_present)
    total_normal = len(normal_traces_present)

    abnormal_coverage_counts: dict[str, int] = defaultdict(int)
    for trace_id in abnormal_traces_present:
        for service_name in trace_services[trace_id]:
            abnormal_coverage_counts[service_name] += 1

    normal_coverage_counts: dict[str, int] = defaultdict(int)
    for trace_id in normal_traces_present:
        for service_name in trace_services[trace_id]:
            normal_coverage_counts[service_name] += 1

    spectrum_by_service: dict[str, ServiceSpectrum] = {}
    for service_name in sorted(observed_services):
        o_ef = abnormal_coverage_counts[service_name]
        o_ep = normal_coverage_counts[service_name]
        spectrum_by_service[service_name] = ServiceSpectrum(
            service=service_name,
            o_ef=o_ef,
            o_nf=total_abnormal - o_ef,
            o_ep=o_ep,
            o_np=total_normal - o_ep,
        )

    return spectrum_by_service


def score_ochiai(spectrum: ServiceSpectrum) -> float:
    """Compute the Ochiai suspiciousness score for one service spectrum."""
    denominator_squared = (spectrum.o_ef + spectrum.o_nf) * (spectrum.o_ef + spectrum.o_ep)
    if denominator_squared <= 0:
        return 0.0
    return spectrum.o_ef / math.sqrt(denominator_squared)


def rank_scored_services(
    scores_by_service: dict[str, float],
    spectrum_by_service: dict[str, Any],
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> list[RankedService]:
    """Rank services by descending score with worst-case and dense tie ranks."""
    if not scores_by_service:
        return []

    scored_entries = [
        (service_name, float(score), spectrum_by_service[service_name])
        for service_name, score in scores_by_service.items()
    ]
    # Secondary sort by service name keeps serialized rankings deterministic across runs.
    scored_entries.sort(key=lambda entry: (-entry[1], entry[0]))

    ranked_services: list[RankedService] = []
    group_start_index = 0
    dense_rank_value = 1

    while group_start_index < len(scored_entries):
        anchor_score = scored_entries[group_start_index][1]
        group_end_index = group_start_index
        # Anchor comparison to the group's first score so floating-point chains cannot drift.
        while (
            group_end_index + 1 < len(scored_entries)
            and abs(anchor_score - scored_entries[group_end_index + 1][1]) <= tie_tolerance
        ):
            group_end_index += 1

        worst_case_rank_value = group_end_index + 1
        tied_service_count = group_end_index - group_start_index

        for entry_index in range(group_start_index, group_end_index + 1):
            service_name, suspiciousness_score, spectrum = scored_entries[entry_index]
            ranked_services.append(
                RankedService(
                    service=service_name,
                    suspiciousness_score=suspiciousness_score,
                    worst_case_rank=worst_case_rank_value,
                    dense_rank=dense_rank_value,
                    tied_service_count=tied_service_count,
                    spectrum=spectrum,
                )
            )

        group_start_index = group_end_index + 1
        dense_rank_value += 1

    return ranked_services


def rank_services(
    spectrum_by_service: dict[str, ServiceSpectrum],
    tie_tolerance: float = DEFAULT_TIE_TOLERANCE,
) -> list[RankedService]:
    """Rank services by descending Ochiai score with worst-case and dense tie ranks."""
    if not spectrum_by_service:
        return []
    scores_by_service = {
        service_name: score_ochiai(spectrum)
        for service_name, spectrum in spectrum_by_service.items()
    }
    return rank_scored_services(
        scores_by_service,
        spectrum_by_service,
        tie_tolerance=tie_tolerance,
    )
