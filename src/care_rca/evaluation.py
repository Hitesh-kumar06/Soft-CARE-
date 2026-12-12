"""Evaluation metrics (Recall@K, Full Recall@K, MAR) for single- and double-root RCA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from care_rca.data_loader import FaultCaseSummary
from care_rca.sbfl import RankedService


@dataclass(frozen=True)
class RootCauseMatch:
    """Ranking outcome for one true root-cause service in a fault case."""

    service: str
    present_in_services: bool
    suspiciousness_score: float | None
    worst_case_rank: int | None
    dense_rank: int | None
    tied_service_count: int | None


@dataclass(frozen=True)
class CaseEvaluation:
    """Complete evaluation record for one fault case."""

    case_id: str
    category: str
    is_double_root: bool
    trace_count: int
    abnormal_trace_count: int
    service_count: int
    true_root_causes: tuple[str, ...]
    missing_root_causes: tuple[str, ...]
    root_cause_matches: tuple[RootCauseMatch, ...]
    ranked_services: tuple[RankedService, ...]


def evaluate_case(
    summary: FaultCaseSummary,
    ranked_services: list[RankedService],
) -> CaseEvaluation:
    """Match true root causes against ranked services without hiding missing services."""
    ranked_lookup = {entry.service: entry for entry in ranked_services}
    missing_root_causes: list[str] = []
    matches: list[RootCauseMatch] = []

    for root_cause in summary.true_root_causes:
        ranked_entry = ranked_lookup.get(root_cause)
        if ranked_entry is None:
            missing_root_causes.append(root_cause)
            matches.append(
                RootCauseMatch(
                    service=root_cause,
                    present_in_services=False,
                    suspiciousness_score=None,
                    worst_case_rank=None,
                    dense_rank=None,
                    tied_service_count=None,
                )
            )
        else:
            matches.append(
                RootCauseMatch(
                    service=root_cause,
                    present_in_services=True,
                    suspiciousness_score=ranked_entry.suspiciousness_score,
                    worst_case_rank=ranked_entry.worst_case_rank,
                    dense_rank=ranked_entry.dense_rank,
                    tied_service_count=ranked_entry.tied_service_count,
                )
            )

    return CaseEvaluation(
        case_id=summary.case_id,
        category=summary.category,
        is_double_root=len(summary.true_root_causes) > 1,
        trace_count=summary.trace_count,
        abnormal_trace_count=summary.abnormal_trace_count,
        service_count=len(summary.services),
        true_root_causes=summary.true_root_causes,
        missing_root_causes=tuple(missing_root_causes),
        root_cause_matches=tuple(matches),
        ranked_services=tuple(ranked_services),
    )


def _extract_rank(match: RootCauseMatch, rank_field: str) -> int | None:
    """Return either worst_case_rank or dense_rank from a RootCauseMatch."""
    if rank_field == "worst_case_rank":
        return match.worst_case_rank
    if rank_field == "dense_rank":
        return match.dense_rank
    raise ValueError(f"Unsupported rank field: {rank_field}")


def _compute_single_root_metrics(
    evaluations: list[CaseEvaluation],
    rank_field: str,
) -> dict[str, Any]:
    """Compute Recall@1/@3/@5 and MAR for single-root cases."""
    total_cases = len(evaluations)
    ranked_cases = [
        ev for ev in evaluations if _extract_rank(ev.root_cause_matches[0], rank_field) is not None
    ]
    unranked_case_ids = [
        ev.case_id for ev in evaluations if _extract_rank(ev.root_cause_matches[0], rank_field) is None
    ]

    def _recall_at_k(subset: list[CaseEvaluation], k: int) -> float:
        if not subset:
            return 0.0
        hits = sum(
            1
            for ev in subset
            if (rank := _extract_rank(ev.root_cause_matches[0], rank_field)) is not None and rank <= k
        )
        return hits / len(subset)

    mar_value: float | None = None
    asp_value: float | None = None
    if ranked_cases:
        mar_value = sum(
            _extract_rank(ev.root_cause_matches[0], rank_field) or 0 for ev in ranked_cases
        ) / len(ranked_cases)
        asp_value = sum(
            ev.root_cause_matches[0].tied_service_count or 0 for ev in ranked_cases
        ) / len(ranked_cases)

    return {
        "total_cases": total_cases,
        "observable_cases": len(ranked_cases),
        "unranked_cases": unranked_case_ids,
        "all_cases": {
            "recall_at_1": _recall_at_k(evaluations, 1),
            "recall_at_3": _recall_at_k(evaluations, 3),
            "recall_at_5": _recall_at_k(evaluations, 5),
        },
        "observable_only": {
            "recall_at_1": _recall_at_k(ranked_cases, 1),
            "recall_at_3": _recall_at_k(ranked_cases, 3),
            "recall_at_5": _recall_at_k(ranked_cases, 5),
            "mar": mar_value,
            "asp": asp_value,
        },
    }


def _compute_double_root_metrics(
    evaluations: list[CaseEvaluation],
    rank_field: str,
) -> dict[str, Any]:
    """Compute any-root R@K, full-recall FR@K, and double-root MAR (Paper Sec IV-B & IV-D)."""
    total_cases = len(evaluations)
    if total_cases == 0:
        return {"total_cases": 0}

    def _any_root_recall(k: int) -> float:
        hits = sum(
            1
            for ev in evaluations
            if any(
                (rank := _extract_rank(match, rank_field)) is not None and rank <= k
                for match in ev.root_cause_matches
            )
        )
        return hits / total_cases

    def _full_recall(k: int) -> float:
        hits = sum(
            1
            for ev in evaluations
            if all(
                (rank := _extract_rank(match, rank_field)) is not None and rank <= k
                for match in ev.root_cause_matches
            )
        )
        return hits / total_cases

    per_case_mean_ranks: list[float] = []
    per_case_mean_ties: list[float] = []
    unranked_case_ids: list[str] = []
    for ev in evaluations:
        ranks = [_extract_rank(match, rank_field) for match in ev.root_cause_matches]
        if any(rank is None for rank in ranks):
            unranked_case_ids.append(ev.case_id)
        else:
            per_case_mean_ranks.append(sum(rank for rank in ranks if rank is not None) / len(ranks))
            per_case_mean_ties.append(
                sum(match.tied_service_count or 0 for match in ev.root_cause_matches)
                / len(ev.root_cause_matches)
            )

    mar_value = (
        sum(per_case_mean_ranks) / len(per_case_mean_ranks) if per_case_mean_ranks else None
    )
    asp_value = (
        sum(per_case_mean_ties) / len(per_case_mean_ties) if per_case_mean_ties else None
    )

    return {
        "total_cases": total_cases,
        "observable_cases": len(per_case_mean_ranks),
        "unranked_cases": unranked_case_ids,
        "at_least_one_found": {
            "recall_at_1": _any_root_recall(1),
            "recall_at_3": _any_root_recall(3),
            "recall_at_5": _any_root_recall(5),
        },
        "both_found": {
            "full_recall_at_2": _full_recall(2),
            "full_recall_at_3": _full_recall(3),
            "full_recall_at_5": _full_recall(5),
        },
        "mar": mar_value,
        "asp": asp_value,
    }


def summarize_evaluations(evaluations: list[CaseEvaluation]) -> dict[str, Any]:
    """Aggregate single-root and double-root metrics under both tie-breaking rules."""
    single_root_cases = [ev for ev in evaluations if not ev.is_double_root]
    double_root_cases = [ev for ev in evaluations if ev.is_double_root]

    categories = sorted({ev.category for ev in single_root_cases})
    by_category = {
        category: {
            "worst_case": _compute_single_root_metrics(
                [ev for ev in single_root_cases if ev.category == category],
                "worst_case_rank",
            ),
            "dense": _compute_single_root_metrics(
                [ev for ev in single_root_cases if ev.category == category],
                "dense_rank",
            ),
        }
        for category in categories
    }

    return {
        "single_root": {
            "worst_case": _compute_single_root_metrics(single_root_cases, "worst_case_rank"),
            "dense": _compute_single_root_metrics(single_root_cases, "dense_rank"),
            "by_category": by_category,
        },
        "double_root": {
            "worst_case": _compute_double_root_metrics(double_root_cases, "worst_case_rank"),
            "dense": _compute_double_root_metrics(double_root_cases, "dense_rank"),
        },
    }
