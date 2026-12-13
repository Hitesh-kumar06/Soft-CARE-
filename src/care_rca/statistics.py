"""Statistical uncertainty and paired hypothesis testing for held-out evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np


def compute_paired_bootstrap_ci(
    per_case_values: Sequence[float],
    num_resamples: int = 10_000,
    confidence_level: float = 0.95,
    seed: int = 2026,
    batch_size: int = 2_000,
) -> dict[str, float]:
    """Compute a percentile bootstrap confidence interval over per-case values."""
    sample_values = np.asarray(per_case_values, dtype=np.float64)
    sample_count = sample_values.size
    if sample_count == 0:
        raise ValueError("Cannot compute bootstrap CI on an empty sequence.")
    if num_resamples <= 0:
        raise ValueError("num_resamples must be positive.")
    if not (0.0 < confidence_level < 1.0):
        raise ValueError("confidence_level must lie strictly between 0 and 1.")

    observed_mean = float(np.mean(sample_values))
    rng = np.random.default_rng(seed)
    resample_means = np.empty(num_resamples, dtype=np.float64)

    offset = 0
    while offset < num_resamples:
        current_batch = min(batch_size, num_resamples - offset)
        # Draw case indices in bounded batches so peak RAM stays well below a few MB.
        sampled_indices = rng.integers(0, sample_count, size=(current_batch, sample_count))
        resample_means[offset : offset + current_batch] = np.mean(
            sample_values[sampled_indices], axis=1
        )
        offset += current_batch

    tail_prob = (1.0 - confidence_level) / 2.0
    lower_ci, upper_ci = np.quantile(resample_means, [tail_prob, 1.0 - tail_prob])
    return {
        "n_cases": int(sample_count),
        "mean": observed_mean,
        "ci_low": float(lower_ci),
        "ci_high": float(upper_ci),
    }


def sign_flip_permutation_test(
    paired_differences: Sequence[float],
    num_permutations: int = 100_000,
    seed: int = 2026,
    batch_size: int = 10_000,
) -> dict[str, float]:
    """Run a two-sided paired sign-flip permutation test on per-case differences."""
    difference_array = np.asarray(paired_differences, dtype=np.float64)
    sample_count = difference_array.size
    if sample_count == 0:
        raise ValueError("Cannot run sign-flip permutation test on an empty sequence.")
    if num_permutations <= 0:
        raise ValueError("num_permutations must be positive.")

    observed_mean_difference = float(np.mean(difference_array))
    # Exact zeros do not alter sign-flipped sums; filtering keeps matrix products compact.
    non_zero_differences = difference_array[np.abs(difference_array) > 1e-12]
    non_zero_count = non_zero_differences.size
    if non_zero_count == 0:
        return {
            "n_cases": int(sample_count),
            "non_zero_pairs": 0,
            "mean_difference": 0.0,
            "p_value": 1.0,
        }

    observed_abs_sum = abs(float(np.sum(non_zero_differences)))
    rng = np.random.default_rng(seed)
    extreme_count = 0

    completed = 0
    while completed < num_permutations:
        current_batch = min(batch_size, num_permutations - completed)
        sign_matrix = rng.integers(0, 2, size=(current_batch, non_zero_count), dtype=np.int8)
        signed_floats = sign_matrix.astype(np.float64) * 2.0 - 1.0
        permuted_abs_sums = np.abs(signed_floats @ non_zero_differences)
        extreme_count += int(np.sum(permuted_abs_sums >= observed_abs_sum - 1e-12))
        completed += current_batch

    # Standard Monte Carlo permutation estimator avoids zero p-values and stays exact-level valid.
    p_value = (extreme_count + 1) / (num_permutations + 1)
    return {
        "n_cases": int(sample_count),
        "non_zero_pairs": int(non_zero_count),
        "mean_difference": observed_mean_difference,
        "p_value": float(p_value),
    }


def apply_holm_bonferroni(raw_p_values: Sequence[float]) -> list[float]:
    """Apply step-down Holm-Bonferroni correction preserving the input ordering."""
    total_tests = len(raw_p_values)
    if total_tests == 0:
        return []

    sorted_indices = sorted(range(total_tests), key=lambda index: float(raw_p_values[index]))
    adjusted_values = [1.0] * total_tests
    running_max = 0.0

    for rank_index, original_index in enumerate(sorted_indices):
        remaining_tests = total_tests - rank_index
        scaled_p = float(raw_p_values[original_index]) * remaining_tests
        running_max = max(running_max, scaled_p)
        adjusted_values[original_index] = min(1.0, running_max)

    return adjusted_values


def summarize_paired_comparison(
    method_values: Sequence[float],
    baseline_values: Sequence[float],
    bootstrap_resamples: int = 10_000,
    permutation_resamples: int = 100_000,
    seed: int = 2026,
) -> dict[str, Any]:
    """Compute difference CI and two-sided sign-flip permutation p-value for paired vectors."""
    method_array = np.asarray(method_values, dtype=np.float64)
    baseline_array = np.asarray(baseline_values, dtype=np.float64)
    if method_array.shape != baseline_array.shape:
        raise ValueError("Method and baseline per-case arrays must have matching lengths.")

    paired_differences = method_array - baseline_array
    diff_ci = compute_paired_bootstrap_ci(
        paired_differences,
        num_resamples=bootstrap_resamples,
        confidence_level=0.95,
        seed=seed,
    )
    perm_result = sign_flip_permutation_test(
        paired_differences,
        num_permutations=permutation_resamples,
        seed=seed,
    )
    return {
        "n_cases": perm_result["n_cases"],
        "non_zero_pairs": perm_result["non_zero_pairs"],
        "mean_difference": diff_ci["mean"],
        "ci_low": diff_ci["ci_low"],
        "ci_high": diff_ci["ci_high"],
        "p_value": perm_result["p_value"],
    }
