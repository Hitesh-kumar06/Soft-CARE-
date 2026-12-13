"""Aggregation, statistical comparison, and table formatting for Part 6 held-out evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from care_rca.statistics import (
    apply_holm_bonferroni,
    compute_paired_bootstrap_ci,
    summarize_paired_comparison,
)

VALID_FAULT_TYPES = ("delay", "abort", "cpu")
NOISY_METHOD_IDS = ("plain_sbfl", "care_blend_0", "soft_care_frozen", "ablation_severity_once")
ALL_METHOD_IDS = (
    "plain_sbfl",
    "care_blend_0",
    "soft_care_frozen",
    "severity_only",
    "ablation_severity_once",
)
METHOD_LABELS = {
    "plain_sbfl": "Plain SBFL",
    "care_blend_0": "CARE (blend=0)",
    "soft_care_frozen": "Soft-CARE (frozen)",
    "severity_only": "Severity only (b=1)",
    "ablation_severity_once": "Severity-once ablation",
}


def extract_fault_type(case_id: str) -> str:
    """Parse fault injection type (delay, abort, or cpu) from a case identifier."""
    parts = case_id.rsplit("_", 1)
    if len(parts) != 2:
        raise ValueError(f"Unexpected case_id format: {case_id}")
    fault_type = parts[0].rsplit("_", 1)[-1]
    if fault_type not in VALID_FAULT_TYPES:
        raise ValueError(f"Unknown fault type '{fault_type}' parsed from {case_id}")
    return fault_type


def build_heldout_slice_specs(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    """Build deterministic checkpoint slice specs for all held-out comparisons."""
    frozen = protocol["frozen_soft_care_config"]
    noise_levels: list[float] = [float(nr) for nr in protocol["noise_levels"]]
    seeds: list[int] = [int(seed) for seed in protocol["seeds"]]

    specs: list[dict[str, Any]] = []
    for method_id in NOISY_METHOD_IDS:
        for noise_rate in noise_levels:
            active_seeds = [seeds[0]] if noise_rate == 0.0 else seeds
            for seed in active_seeds:
                specs.append(
                    {
                        "slice_id": f"{method_id}__n{noise_rate:.2f}__s{seed}",
                        "group": "noisy",
                        "method_id": method_id,
                        "noise_rate": noise_rate,
                        "seed": seed,
                        "detector_name": None,
                        "blend": _method_blend(method_id, float(frozen["blend"])),
                        "midpoint": float(frozen["midpoint"]),
                        "steepness": float(frozen["steepness"]),
                        "ranking_profile": frozen["ranking_profile"],
                        "evidence_source": frozen["evidence_severity_source"],
                        "severity_mode": _method_severity_mode(method_id, frozen["severity_mode"]),
                    }
                )

    specs.append(
        {
            "slice_id": "severity_only__constant",
            "group": "severity_only",
            "method_id": "severity_only",
            "noise_rate": None,
            "seed": None,
            "detector_name": None,
            "blend": 1.0,
            "midpoint": float(frozen["midpoint"]),
            "steepness": float(frozen["steepness"]),
            "ranking_profile": frozen["ranking_profile"],
            "evidence_source": frozen["evidence_severity_source"],
            "severity_mode": frozen["severity_mode"],
        }
    )

    real_cfg = protocol["real_detector_condition"]
    for detector_name in real_cfg["detectors"]:
        for method_id in real_cfg["methods"]:
            specs.append(
                {
                    "slice_id": f"real_{detector_name}__{method_id}",
                    "group": "real_detector",
                    "method_id": method_id,
                    "noise_rate": None,
                    "seed": None,
                    "detector_name": detector_name,
                    "blend": _method_blend(method_id, float(frozen["blend"])),
                    "midpoint": float(frozen["midpoint"]),
                    "steepness": float(frozen["steepness"]),
                    "ranking_profile": frozen["ranking_profile"],
                    "evidence_source": frozen["evidence_severity_source"],
                    "severity_mode": _method_severity_mode(method_id, frozen["severity_mode"]),
                }
            )
    return specs


def _method_blend(method_id: str, frozen_blend: float) -> float:
    """Resolve blend parameter for a named protocol method."""
    if method_id == "care_blend_0":
        return 0.0
    if method_id == "severity_only":
        return 1.0
    return frozen_blend


def _method_severity_mode(method_id: str, frozen_mode: str) -> str:
    """Resolve severity_mode for a named protocol method."""
    if method_id == "ablation_severity_once":
        return "severity_once"
    return frozen_mode


def _hit_at_k(worst_rank: int | None, cutoff: int) -> float:
    """Return 1.0 when worst_rank <= cutoff, counting None (user_delay_0430) as a miss."""
    return 1.0 if (worst_rank is not None and worst_rank <= cutoff) else 0.0


def _index_noisy_slices(
    protocol: dict[str, Any],
    slices_by_id: dict[str, dict[str, Any]],
) -> dict[tuple[str, float], list[dict[str, dict[str, Any]]]]:
    """Expand seed-level checkpoints into aligned per-case maps per (method, noise_rate)."""
    noise_levels: list[float] = [float(nr) for nr in protocol["noise_levels"]]
    seeds: list[int] = [int(seed) for seed in protocol["seeds"]]

    sev_only_slice = slices_by_id["severity_only__constant"]
    sev_only_by_case = {row["case_id"]: row for row in sev_only_slice["cases"]}

    indexed: dict[tuple[str, float], list[dict[str, dict[str, Any]]]] = {}
    for noise_rate in noise_levels:
        for method_id in ALL_METHOD_IDS:
            if method_id == "severity_only":
                indexed[(method_id, noise_rate)] = [sev_only_by_case for _ in seeds]
                continue
            active_seeds = [seeds[0]] if noise_rate == 0.0 else seeds
            seed_maps: list[dict[str, dict[str, Any]]] = []
            for seed in active_seeds:
                slice_id = f"{method_id}__n{noise_rate:.2f}__s{seed}"
                if slice_id not in slices_by_id:
                    raise KeyError(f"Missing required slice checkpoint: {slice_id}")
                seed_maps.append({row["case_id"]: row for row in slices_by_id[slice_id]["cases"]})
            indexed[(method_id, noise_rate)] = (
                [seed_maps[0] for _ in seeds] if noise_rate == 0.0 else seed_maps
            )
    return indexed


def _compute_single_root_case_vectors(
    seed_maps: list[dict[str, dict[str, Any]]],
    case_ids: list[str],
    observable_ids: list[str],
) -> dict[str, list[float]]:
    """Compute per-case seed-averaged R@1, R@3, R@5 (132 cases) and MAR (131 observable)."""
    r1_vec: list[float] = []
    r3_vec: list[float] = []
    r5_vec: list[float] = []
    mar_vec: list[float] = []

    for cid in case_ids:
        ranks = [smap[cid]["worst_ranks"][0] for smap in seed_maps]
        r1_vec.append(sum(_hit_at_k(r, 1) for r in ranks) / len(ranks))
        r3_vec.append(sum(_hit_at_k(r, 3) for r in ranks) / len(ranks))
        r5_vec.append(sum(_hit_at_k(r, 5) for r in ranks) / len(ranks))

    for cid in observable_ids:
        obs_ranks = [float(smap[cid]["worst_ranks"][0]) for smap in seed_maps]
        mar_vec.append(sum(obs_ranks) / len(obs_ranks))

    return {"r1": r1_vec, "r3": r3_vec, "r5": r5_vec, "mar": mar_vec}


def _summarize_subset_metrics(
    seed_maps: list[dict[str, dict[str, Any]]],
    subset_ids: list[str],
    observable_ids: list[str],
) -> dict[str, Any]:
    """Compute R@1, R@3, R@5 (all subset cases) and MAR (observable subset cases)."""
    vecs = _compute_single_root_case_vectors(seed_maps, subset_ids, observable_ids)
    return {
        "total_cases": len(subset_ids),
        "observable_cases": len(observable_ids),
        "r1": sum(vecs["r1"]) / len(vecs["r1"]) if vecs["r1"] else 0.0,
        "r3": sum(vecs["r3"]) / len(vecs["r3"]) if vecs["r3"] else 0.0,
        "r5": sum(vecs["r5"]) / len(vecs["r5"]) if vecs["r5"] else 0.0,
        "mar": sum(vecs["mar"]) / len(vecs["mar"]) if vecs["mar"] else None,
    }


def _summarize_double_root(
    seed_maps: list[dict[str, dict[str, Any]]],
    double_root_ids: list[str],
) -> dict[str, Any]:
    """Compute at-least-one R@K, full-recall FR@K, and MAR for double-root cases."""
    if not double_root_ids:
        return {"total_cases": 0}

    seed_summaries: list[dict[str, float]] = []
    for smap in seed_maps:
        r1 = r3 = r5 = fr2 = fr3 = fr5 = 0
        mar_list: list[float] = []
        for cid in double_root_ids:
            ranks = smap[cid]["worst_ranks"]
            if any(r is not None and r <= 1 for r in ranks):
                r1 += 1
            if any(r is not None and r <= 3 for r in ranks):
                r3 += 1
            if any(r is not None and r <= 5 for r in ranks):
                r5 += 1
            if all(r is not None and r <= 2 for r in ranks):
                fr2 += 1
            if all(r is not None and r <= 3 for r in ranks):
                fr3 += 1
            if all(r is not None and r <= 5 for r in ranks):
                fr5 += 1
            if all(r is not None for r in ranks):
                mar_list.append(sum(float(r) for r in ranks) / len(ranks))
        total = len(double_root_ids)
        seed_summaries.append(
            {
                "r1": r1 / total,
                "r3": r3 / total,
                "r5": r5 / total,
                "fr2": fr2 / total,
                "fr3": fr3 / total,
                "fr5": fr5 / total,
                "mar": sum(mar_list) / len(mar_list) if mar_list else 0.0,
            }
        )

    keys = seed_summaries[0].keys()
    return {
        "total_cases": len(double_root_ids),
        **{k: sum(row[k] for row in seed_summaries) / len(seed_summaries) for k in keys},
    }


def _average_metric_dicts(rows: Sequence[dict[str, Any]], keys: Sequence[str]) -> dict[str, Any]:
    """Average scalar metrics across noise levels."""
    averaged: dict[str, Any] = {}
    if "total_cases" in rows[0]:
        averaged["total_cases"] = rows[0]["total_cases"]
    if "observable_cases" in rows[0]:
        averaged["observable_cases"] = rows[0]["observable_cases"]
    for key in keys:
        vals = [row[key] for row in rows if row.get(key) is not None]
        averaged[key] = sum(vals) / len(vals) if vals else None
    return averaged


def summarize_heldout_checkpoints(
    protocol: dict[str, Any],
    slices_by_id: dict[str, dict[str, Any]],
    detector_stats: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate held-out results, 95% bootstrap CIs, permutation tests, and Holm correction."""
    noise_levels = [float(nr) for nr in protocol["noise_levels"]]
    stats_cfg = protocol["statistics"]
    boot_n = int(stats_cfg["bootstrap_resamples"])
    perm_n = int(stats_cfg["permutation_resamples"])
    boot_seed = int(stats_cfg["bootstrap_seed"])
    perm_seed = int(stats_cfg["permutation_seed"])

    indexed = _index_noisy_slices(protocol, slices_by_id)
    sample_cases = list(indexed[("soft_care_frozen", noise_levels[0])][0].values())
    single_root_rows = sorted(
        (row for row in sample_cases if not row["is_double_root"]),
        key=lambda row: row["case_id"],
    )
    double_root_ids = sorted(
        row["case_id"] for row in sample_cases if row["is_double_root"]
    )
    single_root_ids = [row["case_id"] for row in single_root_rows]

    # MAR must use only observable single-root cases across every slice; assert expected unranked set.
    unobservable_set = set(protocol["unobservable_single_root_cases"])
    for key_pair, seed_maps in indexed.items():
        for smap in seed_maps:
            for cid in single_root_ids:
                rank_val = smap[cid]["worst_ranks"][0]
                if cid in unobservable_set:
                    if rank_val is not None:
                        raise AssertionError(
                            f"Expected unobservable {cid} to remain unranked, got {rank_val} in {key_pair}"
                        )
                elif rank_val is None:
                    raise AssertionError(f"Observable case {cid} became unranked in {key_pair}")

    observable_ids = [cid for cid in single_root_ids if cid not in unobservable_set]

    # Collect per-case seed-averaged vectors per (method_id, noise_rate).
    case_vectors: dict[tuple[str, float], dict[str, list[float]]] = {}
    main_by_noise: dict[str, dict[str, Any]] = {}
    for nr in noise_levels:
        nr_key = f"{nr:.2f}"
        main_by_noise[nr_key] = {}
        for mid in ALL_METHOD_IDS:
            vecs = _compute_single_root_case_vectors(
                indexed[(mid, nr)], single_root_ids, observable_ids
            )
            case_vectors[(mid, nr)] = vecs
            main_by_noise[nr_key][mid] = {
                metric: compute_paired_bootstrap_ci(
                    vecs[metric],
                    num_resamples=boot_n,
                    confidence_level=0.95,
                    seed=boot_seed,
                )
                for metric in ("r1", "r3", "r5", "mar")
            }

    main_overall: dict[str, Any] = {}
    overall_vectors: dict[tuple[str, str], list[float]] = {}
    for mid in ALL_METHOD_IDS:
        main_overall[mid] = {}
        for metric in ("r1", "r3", "r5", "mar"):
            case_count = len(single_root_ids) if metric != "mar" else len(observable_ids)
            averaged_per_case = [
                sum(case_vectors[(mid, nr)][metric][idx] for nr in noise_levels) / len(noise_levels)
                for idx in range(case_count)
            ]
            overall_vectors[(mid, metric)] = averaged_per_case
            main_overall[mid][metric] = compute_paired_bootstrap_ci(
                averaged_per_case,
                num_resamples=boot_n,
                confidence_level=0.95,
                seed=boot_seed,
            )

    # Paired sign-flip permutation tests + Holm across all 12 tests (6 levels x 2 baselines) per metric.
    paired_tests_by_metric: dict[str, Any] = {}
    overall_paired_by_metric: dict[str, Any] = {}
    for metric in ("r1", "r3", "r5", "mar"):
        family_entries: list[dict[str, Any]] = []
        raw_p_values: list[float] = []
        for nr in noise_levels:
            nr_key = f"{nr:.2f}"
            soft_vec = case_vectors[("soft_care_frozen", nr)][metric]
            for baseline_id in ("care_blend_0", "plain_sbfl"):
                base_vec = case_vectors[(baseline_id, nr)][metric]
                comp = summarize_paired_comparison(
                    soft_vec,
                    base_vec,
                    bootstrap_resamples=boot_n,
                    permutation_resamples=perm_n,
                    seed=perm_seed,
                )
                comp["noise_rate"] = nr_key
                comp["baseline"] = baseline_id
                comp["is_primary"] = bool(metric == "r1" and baseline_id == "care_blend_0")
                family_entries.append(comp)
                raw_p_values.append(comp["p_value"])

        holm_p_values = apply_holm_bonferroni(raw_p_values)
        for entry, holm_p in zip(family_entries, holm_p_values):
            entry["holm_p_value"] = holm_p
        paired_tests_by_metric[metric] = family_entries

        overall_paired_by_metric[metric] = {
            baseline_id: summarize_paired_comparison(
                overall_vectors[("soft_care_frozen", metric)],
                overall_vectors[(baseline_id, metric)],
                bootstrap_resamples=boot_n,
                permutation_resamples=perm_n,
                seed=perm_seed,
            )
            for baseline_id in ("care_blend_0", "plain_sbfl")
        }

    # Subgroup breakdowns (fault type and category).
    by_fault_type = _build_subgroup_summary(
        single_root_rows, unobservable_set, indexed, noise_levels, group_key="fault_type"
    )
    by_category = _build_subgroup_summary(
        single_root_rows, unobservable_set, indexed, noise_levels, group_key="category"
    )

    # Double-root summary separately.
    double_by_noise: dict[str, dict[str, Any]] = {}
    for nr in noise_levels:
        nr_key = f"{nr:.2f}"
        double_by_noise[nr_key] = {
            mid: _summarize_double_root(indexed[(mid, nr)], double_root_ids)
            for mid in ALL_METHOD_IDS
        }
    double_overall = {
        mid: _average_metric_dicts(
            [double_by_noise[f"{nr:.2f}"][mid] for nr in noise_levels],
            ("r1", "r3", "r5", "fr2", "fr3", "fr5", "mar"),
        )
        for mid in ALL_METHOD_IDS
    }

    # Real-detector separate table.
    real_cfg = protocol["real_detector_condition"]
    real_detector_results: dict[str, dict[str, Any]] = {}
    for det_name in real_cfg["detectors"]:
        real_detector_results[det_name] = {}
        for mid in real_cfg["methods"]:
            slice_id = f"real_{det_name}__{mid}"
            if slice_id not in slices_by_id:
                continue
            smap = {row["case_id"]: row for row in slices_by_id[slice_id]["cases"]}
            real_detector_results[det_name][mid] = {
                "single_root": _summarize_subset_metrics([smap], single_root_ids, observable_ids),
                "double_root": _summarize_double_root([smap], double_root_ids),
            }

    return {
        "protocol": protocol,
        "counts": {
            "total_heldout": len(sample_cases),
            "single_root": len(single_root_ids),
            "observable_single_root": len(observable_ids),
            "double_root": len(double_root_ids),
        },
        "single_root_main": {
            "by_noise": main_by_noise,
            "overall_average": main_overall,
            "paired_tests_12_holm": paired_tests_by_metric,
            "overall_paired_differences": overall_paired_by_metric,
        },
        "by_fault_type": by_fault_type,
        "by_category": by_category,
        "double_root": {"by_noise": double_by_noise, "overall_average": double_overall},
        "real_detector": {
            "detector_stats": detector_stats or {},
            "results": real_detector_results,
        },
    }


def _build_subgroup_summary(
    single_root_rows: list[dict[str, Any]],
    unobservable_set: set[str],
    indexed: dict[tuple[str, float], list[dict[str, dict[str, Any]]]],
    noise_levels: list[float],
    group_key: str,
) -> dict[str, Any]:
    """Summarize single-root metrics across noise levels and overall per subgroup."""
    groups = sorted({str(row[group_key]) for row in single_root_rows})
    output: dict[str, Any] = {}
    for group_val in groups:
        sub_ids = [row["case_id"] for row in single_root_rows if str(row[group_key]) == group_val]
        sub_obs = [cid for cid in sub_ids if cid not in unobservable_set]
        by_noise: dict[str, dict[str, Any]] = {}
        for nr in noise_levels:
            nr_key = f"{nr:.2f}"
            by_noise[nr_key] = {
                mid: _summarize_subset_metrics(indexed[(mid, nr)], sub_ids, sub_obs)
                for mid in ALL_METHOD_IDS
            }
        overall = {
            mid: _average_metric_dicts(
                [by_noise[f"{nr:.2f}"][mid] for nr in noise_levels],
                ("r1", "r3", "r5", "mar"),
            )
            for mid in ALL_METHOD_IDS
        }
        output[group_val] = {
            "total_cases": len(sub_ids),
            "observable_cases": len(sub_obs),
            "by_noise": by_noise,
            "overall_average": overall,
        }
    return output


def _fmt_ci(stat: dict[str, Any], precision: int = 4) -> str:
    """Format mean with 95% CI concisely for Markdown tables."""
    return f"{stat['mean']:.{precision}f} [{stat['ci_low']:.{precision}f}, {stat['ci_high']:.{precision}f}]"


def _fmt_mar_ci(stat: dict[str, Any]) -> str:
    """Format MAR mean with 95% CI."""
    return _fmt_ci(stat, precision=3)


def format_heldout_markdown_tables(summary: dict[str, Any]) -> str:
    """Render all Part 6 held-out tables as Markdown (noise levels first, average second)."""
    lines: list[str] = []
    main = summary["single_root_main"]
    noise_keys = list(main["by_noise"].keys())

    lines.append("## 1. Primary Result: Single-Root R@1 — Soft-CARE vs CARE (132 Cases, 95% Bootstrap CI, 12-Test Holm)")
    lines.append("")
    lines.append("| Noise | Soft-CARE R@1 (95% CI) | CARE R@1 (95% CI) | Δ (Soft - CARE) [95% CI] | Raw p | Holm p (12-test) |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    r1_tests = {(row["noise_rate"], row["baseline"]): row for row in main["paired_tests_12_holm"]["r1"]}
    for nr_key in noise_keys:
        soft_r1 = main["by_noise"][nr_key]["soft_care_frozen"]["r1"]
        care_r1 = main["by_noise"][nr_key]["care_blend_0"]["r1"]
        test = r1_tests[(nr_key, "care_blend_0")]
        diff_str = f"{test['mean_difference']:+.4f} [{test['ci_low']:+.4f}, {test['ci_high']:+.4f}]"
        lines.append(
            f"| {int(float(nr_key)*100)}% | {_fmt_ci(soft_r1)} | {_fmt_ci(care_r1)} | {diff_str} | {test['p_value']:.5f} | {test['holm_p_value']:.5f} |"
        )
    ov_soft = main["overall_average"]["soft_care_frozen"]["r1"]
    ov_care = main["overall_average"]["care_blend_0"]["r1"]
    ov_diff = main["overall_paired_differences"]["r1"]["care_blend_0"]
    lines.append(
        f"| **Avg (6 levels)** | **{_fmt_ci(ov_soft)}** | **{_fmt_ci(ov_care)}** | **{ov_diff['mean_difference']:+.4f} [{ov_diff['ci_low']:+.4f}, {ov_diff['ci_high']:+.4f}]** | {ov_diff['p_value']:.5f} | — |"
    )
    lines.append("")

    lines.append("## 2. All Methods on Single-Root Held-Out (R@1/3/5 over 132 cases; MAR over 131 observable)")
    lines.append("")
    lines.append("| Level | Method | R@1 (95% CI) | R@3 (95% CI) | R@5 (95% CI) | MAR (95% CI) |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for nr_key in noise_keys:
        level_label = f"{int(float(nr_key)*100)}%"
        for mid in ALL_METHOD_IDS:
            m = main["by_noise"][nr_key][mid]
            lines.append(
                f"| {level_label} | {METHOD_LABELS[mid]} | {_fmt_ci(m['r1'])} | {_fmt_ci(m['r3'])} | {_fmt_ci(m['r5'])} | {_fmt_mar_ci(m['mar'])} |"
            )
    for mid in ALL_METHOD_IDS:
        m = main["overall_average"][mid]
        lines.append(
            f"| **Avg** | **{METHOD_LABELS[mid]}** | **{_fmt_ci(m['r1'])}** | **{_fmt_ci(m['r3'])}** | **{_fmt_ci(m['r5'])}** | **{_fmt_mar_ci(m['mar'])}** |"
        )
    lines.append("")

    lines.append("## 3. Secondary Paired Sign-Flip Permutation Tests (Holm Across 12 Tests per Metric)")
    lines.append("")
    lines.append("| Metric | Noise | Baseline | Δ (Soft - Base) [95% CI] | Non-zero pairs | Raw p | Holm p (12-test) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|")
    for metric_key, metric_label in (("r1", "R@1"), ("r3", "R@3"), ("r5", "R@5"), ("mar", "MAR")):
        for row in main["paired_tests_12_holm"][metric_key]:
            prec = 3 if metric_key == "mar" else 4
            diff_str = f"{row['mean_difference']:+.{prec}f} [{row['ci_low']:+.{prec}f}, {row['ci_high']:+.{prec}f}]"
            lines.append(
                f"| {metric_label} | {int(float(row['noise_rate'])*100)}% | {METHOD_LABELS[row['baseline']]} | {diff_str} | {row['non_zero_pairs']} | {row['p_value']:.5f} | {row['holm_p_value']:.5f} |"
            )
    lines.append("")

    for section_num, (title, group_dict) in enumerate(
        (
            ("Single-Root by Fault Type", summary["by_fault_type"]),
            ("Single-Root by Category", summary["by_category"]),
        ),
        start=4,
    ):
        lines.append(f"## {section_num}. {title}")
        lines.append("")
        lines.append("| Subgroup (n / obs) | Level | Method | R@1 | R@3 | R@5 | MAR |")
        lines.append("|---|---:|---|---:|---:|---:|---:|")
        for group_name, gdata in group_dict.items():
            tag = f"{group_name} ({gdata['total_cases']}/{gdata['observable_cases']})"
            for nr_key in noise_keys:
                lvl = f"{int(float(nr_key)*100)}%"
                for mid in ("plain_sbfl", "care_blend_0", "soft_care_frozen", "ablation_severity_once"):
                    r = gdata["by_noise"][nr_key][mid]
                    mar_s = f"{r['mar']:.3f}" if r["mar"] is not None else "—"
                    lines.append(
                        f"| {tag} | {lvl} | {METHOD_LABELS[mid]} | {r['r1']:.4f} | {r['r3']:.4f} | {r['r5']:.4f} | {mar_s} |"
                    )
            for mid in ALL_METHOD_IDS:
                r = gdata["overall_average"][mid]
                mar_s = f"{r['mar']:.3f}" if r["mar"] is not None else "—"
                lines.append(
                    f"| **{tag}** | **Avg** | **{METHOD_LABELS[mid]}** | **{r['r1']:.4f}** | **{r['r3']:.4f}** | **{r['r5']:.4f}** | **{mar_s}** |"
                )
        lines.append("")

    lines.append(f"## 6. Double-Root Held-Out Separately ({summary['counts']['double_root']} Cases)")
    lines.append("")
    lines.append("| Level | Method | Any R@1 | Any R@3 | Any R@5 | Both FR@2 | Both FR@3 | Both FR@5 | MAR |")
    lines.append("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    dbl = summary["double_root"]
    for nr_key in noise_keys:
        lvl = f"{int(float(nr_key)*100)}%"
        for mid in ("plain_sbfl", "care_blend_0", "soft_care_frozen", "ablation_severity_once"):
            r = dbl["by_noise"][nr_key][mid]
            lines.append(
                f"| {lvl} | {METHOD_LABELS[mid]} | {r['r1']:.4f} | {r['r3']:.4f} | {r['r5']:.4f} | {r['fr2']:.4f} | {r['fr3']:.4f} | {r['fr5']:.4f} | {r['mar']:.3f} |"
            )
    for mid in ALL_METHOD_IDS:
        r = dbl["overall_average"][mid]
        lines.append(
            f"| **Avg** | **{METHOD_LABELS[mid]}** | **{r['r1']:.4f}** | **{r['r3']:.4f}** | **{r['r5']:.4f}** | **{r['fr2']:.4f}** | **{r['fr3']:.4f}** | **{r['fr5']:.4f}** | **{r['mar']:.3f}** |"
        )
    lines.append("")

    lines.append("## 7. Real-Detector Condition (Stage 1 `detector_label` on 140 Held-Out Cases)")
    lines.append("")
    det_stats = summary["real_detector"]["detector_stats"]
    if det_stats:
        lines.append("| Stage 1 Detector | Precision | Recall | Flagged % | Fallback % | All-Flagged Cases |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for det_name, st in det_stats.items():
            lines.append(
                f"| {det_name} | {st['precision']:.4f} | {st['recall']:.4f} | {st['flagged_fraction']*100:.2f}% | {st['fallback_fraction']*100:.2f}% | {st['all_flagged_cases']} |"
            )
        lines.append("")
    lines.append("| Stage 1 Detector | Method | Single R@1 | Single R@3 | Single R@5 | Single MAR | Double R@1 | Double FR@2 | Double MAR |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for det_name, mdict in summary["real_detector"]["results"].items():
        for mid, res in mdict.items():
            sr = res["single_root"]
            dr = res["double_root"]
            lines.append(
                f"| {det_name} | {METHOD_LABELS[mid]} | {sr['r1']:.4f} | {sr['r3']:.4f} | {sr['r5']:.4f} | {sr['mar']:.3f} | {dr['r1']:.4f} | {dr['fr2']:.4f} | {dr['mar']:.3f} |"
            )
    lines.append("")
    return "\n".join(lines)
