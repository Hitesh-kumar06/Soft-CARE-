# Post-Hoc Exploratory Protocol: `paper` Stage 1 Detector with `latency` + `http_status` Only

> **POST-HOC AND EXPLORATORY ONLY:** This evaluation is strictly post-hoc and exploratory. The `140` evaluation cases in `configs/dataset_split.json` were already used in Parts 3–4, Part 6 v1, and Part 8, and restricting Stage 1 to `latency + http_status` was chosen after seeing earlier Stage 1 diagnostics and the `60`-case tuning-split check. **Frozen Soft-CARE v1 results (`results/part6_heldout_results.json`) remain the primary project results.**

---

## 1. Fixed Stage 1 Detector Comparison (No Tuning)

- **Experimental Detector (`diagnostic_lat_http`):**
  - Profile: `diagnostic_lat_http` (`configs/profiles.yaml`)
  - `baseline_mode`: `historical` (`uninjection` history caches)
  - `std_floor_mode`: `project_unified` (`max(std, 0.01 * |mean| + 0.01)`)
  - `allowed_metrics`: `("latency", "http_status")`
  - Thresholds: `th1 = 0.1` (feature selection), `th2 = 1.0` (invocation flagging) — existing thresholds, **zero tuning**.
- **Baseline Comparator (`paper` current detector):**
  - Same `paper` profile (`historical`, `project_unified`, `th1 = 0.1`, `th2 = 1.0`), using all available case metrics (`9` metrics for microservice/double_roots; `2` metrics for API/container), from `results/part6_heldout_checkpoints/real_paper__*.json`.

---

## 2. Fixed Evaluation & Ranking Settings (`configs/part6_heldout_protocol.json`)

- **Case Split:** `140` evaluation cases from `configs/dataset_split.json`:
  - `132` single-root cases (`131` observable + `1` unobservable `user_delay_0430`, which counts as a miss in `R@K` and is excluded from `MAR`).
  - `8` double-root cases (`Any R@1/3/5`, `Full R@2/3/5`, `MAR`), reported **separately** from single-root cases.
- **Methods Evaluated (once under `diagnostic_lat_http`, compared against `paper`):**
  1. `plain_sbfl` (`Plain SBFL` Ochiai on `authors`-annotated invocations using active detector trace labels)
  2. `care_blend_0` (`CARE`, `blend = 0.0`, `ranking_profile = "authors"`)
  3. `soft_care_frozen` (`Soft-CARE v1`, `blend = 0.25`, `midpoint = 3.5`, `steepness = 2.0`, `ranking_profile = "authors"`, `evidence_severity_source = "paper"`, `severity_mode = "full_double_count"`)
  4. `severity_only` (`Severity only`, `blend = 1.0`, `midpoint = 3.5`, `steepness = 2.0` — invariant to detector labels; included as label-free reference from `results/part6_heldout_checkpoints/severity_only__constant.json`)
- **Tie Rule & Headline Rank:** `worst_case_rank` (`tie_tolerance = 1e-12`).

---

## 3. Pre-Specified Outputs & Paired Statistical Tests

All outputs below will be saved to `results/posthoc_lat_http_results.json` and summarized regardless of outcome:

1. **Stage 1 Trace Detector Metrics (against `dataset_label`):** Precision, Recall, `% Flagged`, and `All-Flagged` case count, overall (`140` cases) and by fault type (`delay`, `abort`, `cpu`).
2. **Single-Root (`132` / `131` `MAR`) & Double-Root (`8`) Localization Metrics:** `R@1`, `R@3`, `R@5`, `MAR` (plus `FR@2`, `FR@3`, `FR@5` for double-root), reported overall and broken down by fault type (`delay`, `abort`, `cpu`).
3. **Per-Case Transitions (`Fixed` vs. `Broken`):** For each label-using method (`plain_sbfl`, `care_blend_0`, `soft_care_frozen`), exact case lists where Top-1 improved from `rank > 1` (`paper`) to `rank == 1` (`diagnostic_lat_http`) (`Fixed`) and where Top-1 fell from `rank == 1` to `rank > 1` (`Broken`), both single-root and double-root.
4. **Exploratory Paired Statistical Tests (`src/care_rca/statistics.py`):**
   - Two-sided paired sign-flip permutation test (`100,000` resamples, `seed = 2026`) and `95%` percentile bootstrap CI (`10,000` resamples, `seed = 2026`) on single-root per-case differences (`R@1` on `132` cases; `MAR` on `131` observable cases):
     - **Detector upgrade family (`3` tests per metric, Holm–Bonferroni adjusted):** `diagnostic_lat_http - paper` within `plain_sbfl`, `care_blend_0`, and `soft_care_frozen`.
     - **Method comparison family under `diagnostic_lat_http` (`4` tests per metric, Holm–Bonferroni adjusted):** `soft_care_frozen - care_blend_0`, `soft_care_frozen - plain_sbfl`, `soft_care_frozen - severity_only`, and `care_blend_0 - severity_only`.

---

## 4. Run-Once Rule

This protocol must be committed **before** executing the `140`-case run. The run executes once; no thresholds, parameters, or comparator definitions may be changed after seeing the results.
