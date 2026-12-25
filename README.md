# Soft-CARE: Severity-Blended Microservice Root-Cause Localization

**Contents:** [Research Question & Comparison](#research-question-contributions-and-comparison) | [Method](#method) | [How Initialisation Works](#how-initialisation-works) | [Experimental Setup](#experimental-setup) | [Key Results (v1 Primary)](#key-results-held-out-single-root-132-cases) | [Blend Sensitivity (Tuning Only)](#blend-sensitivity-tuning-cases-only-descriptive) | [Authors vs. Paper Profile](#post-hoc-profile-comparison-authors-v1-vs-paper) | [Post-Hoc Latency + HTTP Findings](#exploratory-post-hoc-findings-latency--http_status-trace-labels-only) | [Dataset B (Descriptive)](#dataset-b-production-benchmark-descriptive-only) | [Dashboard](#dashboard) | [Limitations](#limitations) | [Install & Open Dashboard](#install-and-open-the-dashboard) | [References](#project-structure-future-work-ai-disclosure-and-references)

**Live demo:** https://finalyearproject01.streamlit.app/ (read-only; if it is asleep, click the wake button and wait)

**Soft-CARE** is a codebase and experimental testbed that replaces binary `0/1` trace labels in Context-Aware Root-Cause Identification (`CARE`) with continuous `[0, 1]` trace weights blending detector labels and clean-baseline telemetry severity, alongside a blinded Streamlit incident explorer and an experimental `gemini-3.5-flash-lite` explainer. Across `132` held-out single-root TrainTicket cases using dataset labels and the `authors` ranking profile, frozen Soft-CARE v1 exceeds `authors` CARE at `30%` synthetic label noise (`33.64%` vs. `24.24%` Top-1, `Holm p = 0.00030`) with no significant six-level average Top-1 difference (`66.64%` vs. `65.23%`, `p = 0.21706`). In a post-hoc held-out rerun on the same `132` cases under our reading of the `paper` profile (with `project_unified` std floor by our own choice, `historical` `th2` despite the paper's `th2` inconsistency, and before archived Stage 1 comparison), Soft-CARE v1 was not better than CARE (six-level average Top-1 `66.0%` vs. `71.3%`, `raw p = 0.00183` favoring CARE). Under the real Stage 1 detector, every label-based method scores about `11%` Top-1 or lower (`authors` profile) or `18.2%` Top-1 or lower (`paper`-reading profile); by contrast, `Severity only` ignores detector labels and scores `51.5%` Top-1 under `authors` ranking (`45.5%` under `paper` ranking), a comparison noted post-hoc. In a separate post-hoc check restricting only Stage 1 trace labels under `paper` to `latency` and `http_status` (keeping all-metric graph weights and severity clues), single-root Top-1 reaches `37.12%` (CARE) and `41.67%` (Soft-CARE) under `authors` ranking, and `37.88%` and `45.45%` under `paper` ranking. On a separate descriptive evaluation of Dataset B (`B.zip`, `latency`-only telemetry, no ground-truth trace labels, `N=25` primary and `N=33` total, with a `15`–`25` two-cluster structure), `Soft-CARE` vs. `CARE` `R@1` is `56.0%` vs. `52.0%` (`N=25`, `authors` Stage 1) and `28.0%` vs. `28.0%` (`paper` reading), while `Severity only` scores `28.0%` (`authors`) and `48.0%` (`paper` reading); these Dataset B results sit below those published for CARE and are not a reproduction.

---

## Research Question, Contributions, and Comparison

**Research question:** Does replacing binary `0/1` trace labels in CARE with continuous trace weights `p(T) in [0, 1]` that blend detector labels and compressed telemetry severity improve root-cause ranking under noisy labels without degrading clean-label accuracy? **Summary answer:** Overall accuracy did not consistently improve—blending did not yield a six-level average gain over `authors` CARE (`p = 0.21706`) and scored lower than `paper` CARE (`66.0%` vs. `71.3%`).

### From the CARE Paper and Reference Code (`reference_care/`)
- Two weighted Service Call Graphs (abnormal vs. normal traffic) constructed from invocation severities (Algorithm 1 / Eq. 3).
- Heuristic community detection (`find_weighted_groups`), node-and-community PageRank scoring (Eq. 4, `0.2 / 0.8`), Jaccard-diverse trace prioritization (Eq. 9), and weighted Ochiai / M2 spectrum localization (Eq. 10–11).
- Documented paper-vs-code differences recorded in [docs/discrepancies.md](docs/discrepancies.md).

### Added in This Project
- **Flagged CARE reproduction (`authors` vs. `paper` reading):** Separates empirical vs. historical Stage 1 baselines, std floors (with `project_unified` as our own choice), community traversal direction, normal-graph weighting, and spectrum non-coverage counting ([configs/profiles.yaml](configs/profiles.yaml)).
- **Soft-CARE continuous trace weighting:** Splits every trace fractionally between the abnormal (`p(T)`) and normal (`1 - p(T)`) pipelines using tuned parameters frozen on `60` tuning cases ([src/care_rca/soft_care.py](src/care_rca/soft_care.py), [configs/part6_tuning_protocol.json](configs/part6_tuning_protocol.json)).
- **Held-out evaluation:** Evaluates `140` held-out cases across `6` synthetic noise rates and `5` seeds with `95%` bootstrap confidence intervals, paired sign-flip permutation tests, and Holm–Bonferroni correction ([configs/part6_heldout_protocol.json](configs/part6_heldout_protocol.json), [results/part6_heldout_tables.md](results/part6_heldout_tables.md)).
- **Blinded explorer and experimental explainer:** Provides a read-only Streamlit dashboard with ground truth hidden behind `Reveal` ([app/dashboard.py](app/dashboard.py)) and an experimental read-only explainer evaluated on `20` stratified incidents ([src/care_rca/explainer.py](src/care_rca/explainer.py), [docs/part8_scoring_rules.md](docs/part8_scoring_rules.md)).

### Factual Comparison: Plain SBFL vs. CARE vs. Soft-CARE (This Project)

| Aspect | Plain SBFL ([src/care_rca/sbfl.py](src/care_rca/sbfl.py)) | CARE (`blend = 0`, `authors` profile) | Soft-CARE v1 (This Project, `authors` profile, `blend = 0.25`) |
|---|---|---|---|
| **Telemetry used** | Binary trace labels and service coverage counts (`Oef, Onf, Oep, Onp`) | Trace labels plus Edge-level Stage 1 feature selection and `alpha` severity | Same Stage 1–4 inputs as CARE plus `paper`-baseline logistic evidence clue |
| **Trace weighting** | Hard `0` or `1` per trace | Hard `0` or `1` per trace (`blend = 0`) | Continuous `p(T) = 0.75 * label + 0.25 * evidence(T)` in `[0, 1]` |
| **Context graph weighting** | None (unweighted Ochiai) | Weighted abnormal/normal SCGs, community detection, Eq. (4) PageRank, Eq. (9) traces | Same SCG, community, PageRank, and trace pipeline with `p` / `1 - p` trace split |
| **Clean-label behavior (`0%` noise)** | Single-Root `R@1 = 0.8409` (`MAR = 1.412`) | Single-Root `R@1 = 0.8258` (`MAR = 1.573`) | Single-Root `R@1 = 0.8258` (`MAR = 1.534`) |
| **`30%` synthetic label noise** | Single-Root `R@1 = 0.0424` (`MAR = 5.699`) | Single-Root `R@1 = 0.2424` (`MAR = 4.827`) | Single-Root `R@1 = 0.3364` (`MAR = 3.826`) |
| **UI and LLM explanation** | None | None | Blinded Streamlit dashboard ([app/dashboard.py](app/dashboard.py)) + experimental explainer ([src/care_rca/explainer.py](src/care_rca/explainer.py)) |

---

## Method

Soft-CARE retains CARE's four-stage ranking structure (`authors` ranking profile in v1; also runnable with `paper` ranking) while replacing binary trace partitioning with continuous weighting to test whether partial trace membership helps when labels are noisy:

1. Compute trace mean severity under the `paper` historical baseline and map it into `[0, 1]` via `evidence(T) = logistic(steepness * (log(mean_severity_paper(T)) - midpoint))`, using frozen settings `midpoint = 3.5` and `steepness = 2.0`.
2. Blend the input trace label with the telemetry clue: `p(T) = (1 - blend) * label(T) + blend * evidence(T)` with frozen `blend = 0.25`. At `blend = 0.0`, Soft-CARE matches CARE exactly on every case.
3. Weight each trace `T` by `p(T)` on the abnormal side (SCG edges and `O_ef`, `O_nf`) and by `1 - p(T)` on the normal side (SCG edges and `O_ep`, `O_np`), omitting zero-weight traces from that side.
4. Keep operator outputs read-only: the blinded Streamlit explorer and experimental AI explainer receive normalized suspect clues without case identifiers or ground truth, and `Approve`/`Reject` actions log locally only.

```mermaid
flowchart LR
    A["Raw Traces & Uninjection History"] --> B["Stage 1: Authors Severity & Paper Evidence"]
    B --> C["Trace Weight p(T) = (1 - b) * label + b * logistic_evidence"]
    C --> D["Weighted Abnormal SCG (weight p) & Normal SCG (weight 1 - p)"]
    D --> E["Heuristic Communities + Eq. (4) PageRank + Eq. (9) Trace Order"]
    E --> F["Weighted Ochiai Suspect Ranking"]
    F --> G["Blinded Dashboard (Reveal Guard) & Experimental AI Explainer"]
```

## How Initialisation Works

Initialisation runs in two distinct stages: preparing the local dataset and streaming history caches on disk, followed by Stage 1 baseline/evidence setup before graph construction.

### 1. Repository, Raw Data, and Cache Initialisation (CPU / 8 GB RAM Safe)
1. **Raw data layout (`data/raw/A/`):** Unpacking Zenodo `A.zip` (`228,441,873` bytes, MD5 `4714d3e26bff292af37bde33c2f37277`) produces `4` healthy `uninjection` pickles (`552.49 MB`) plus `200` unique fault-injection `.pkl` files (`165` single-root microservice, `11` double-root microservice, `14` API, `10` container). [scripts/inspect_dataset.py](scripts/inspect_dataset.py) and [src/care_rca/data_loader.py](src/care_rca/data_loader.py) skip the `11` duplicate `*+*.pkl` copies inside `microservice/test/` and stream one case at a time.
2. **Streaming historical baseline caches (`src/care_rca/history_cache.py`):** Rather than loading `552.49 MB` of `uninjection` pickles into one Pandas DataFrame, `load_or_build_all_history_caches` classifies `uninjection/{1..4}.pkl` into `2metric` (`latency, http_status`) and `9metric` layouts and executes two streaming passes one file at a time with `gc.collect()`:
   - **Pass 1 (`_accumulate_mean_and_m2`):** Welford online `count`, `mean`, and population `std` (`ddof = 0`) per `(source, target, metric)`.
   - **Pass 2 (`_accumulate_abs_deviation`):** Mean absolute deviation (`MAD`), scale-aware floor `floored_std = max(std, 0.01 * |mean| + 0.01)`, and `alpha_reference = MAD / floored_std`.
   - Cached outputs are saved as `data/processed/history_cache/history_stats_2metric.json` (`27.4 KB`) and `history_stats_9metric.json` (`231.8 KB`), reused on all subsequent runs.
3. **Fixed split initialisation:** [configs/dataset_split.json](configs/dataset_split.json) (`src/care_rca/split.py`, `seed = 42`) partitions the `200` unique cases into `60` tuning cases and `140` evaluation cases before any hyperparameter tuning or dashboard export.

### 2. Stage 1 Baseline and Soft-CARE Evidence Initialisation
1. **Per-edge metric selection (`Eq. 2`, [src/care_rca/feature_selection.py](src/care_rca/feature_selection.py)):** Compares empirical edge deviation against historical `alpha_reference` and retains metrics where `(alpha_empirical - alpha_reference) > th1 * alpha_reference` (`th1 = 0.1`). Edges absent from `uninjection` history (`used_history_fallback = True`) retain all case metrics under empirical statistics.
2. **Detection and severity (`Algorithm 1`, [src/care_rca/anomaly_detection.py](src/care_rca/anomaly_detection.py)):** Initializes baselines per profile (`authors` uses fault-window `empirical` stats with `0.1` detection / `1e-10` severity floors; `paper` uses cached `uninjection` stats with unified `max(std, 0.01 * |mean| + 0.01)` floor). An invocation is flagged when any selected metric satisfies `|value - mean| / det_std > th2` (`th2 = 1.0`), a trace gets `trace_detector_label = 1` if any of its invocations flags, and per-metric ratios multiply into `anomaly_severity`.
3. **Continuous evidence initialisation ([src/care_rca/soft_care.py](src/care_rca/soft_care.py)):** `prepare_soft_care_case` averages `paper`-profile `anomaly_severity` across each trace's invocations and maps it to `[0, 1]` via `evidence(T) = logistic(2.0 * (log(mean_severity_paper(T)) - 3.5))` before blending into `p(T)`.

---

## Experimental Setup

- **Dataset:** `A.zip` (`228,441,873` bytes, MD5 `4714d3e26bff292af37bde33c2f37277`, `216` files / `790.43 MB` unpacked) from Zenodo record `20416438` (*CARE Experimental Dataset Mirror*, Panahandeh), mirroring NetManAIOps TraceRCA TrainTicket data ([docs/build_log.md](docs/build_log.md)). Four `uninjection` files (`552.49 MB`) provide historical edge statistics.
- **Stratified split (`seed = 42`, `30%` tuning target):** `200` fault cases partitioned strictly into **`60` tuning** (`57` single-root, `3` double-root; `4` api, `3` container, `3` double-root, `50` microservice) and **`140` held-out** cases (`132` single-root with `131` observable + `user_delay_0430` unobservable; `8` double-root; `10` api, `7` container, `8` double-root, `115` microservice) ([configs/dataset_split.json](configs/dataset_split.json)).
- **Noise levels and seeds:** Synthetic label flips at `0%`, `5%`, `10%`, `15%`, `20%`, and `30%` applied identically across all methods over `5` seeds (`101, 202, 303, 404, 505`), plus unflipped Stage 1 `detector_label` runs (`authors` and `paper`) ([configs/part6_heldout_protocol.json](configs/part6_heldout_protocol.json)).
- **Frozen hyperparameters (`27`-point blended grid on tuning set):** `blend = 0.25`, `midpoint = 3.5`, `steepness = 2.0`, `ranking_profile = "authors"`, `evidence_severity_source = "paper"`, `severity_mode = "full_double_count"`, `risk_factor = "ochiai"`, `tie_tolerance = 1e-12` ([results/part6_tuning_results.json](results/part6_tuning_results.json)).
- **Metrics and significance tests:** Headline metrics use worst-case tie ranking. `Recall@1, @3, @5` cover all `132` single-root cases (`user_delay_0430` counts as a miss); `MAR` covers the `131` observable cases. Intervals use `10,000`-resample `95%` bootstrap (`seed = 2026`). Hypothesis tests use two-sided paired sign-flip permutation (`100,000` resamples, `seed = 2026`) with `12`-test Holm–Bonferroni correction (`6` noise levels x `2` baselines) per metric ([configs/part6_heldout_protocol.json](configs/part6_heldout_protocol.json)).

---

## Key Results (Held-Out Single-Root, 132 Cases)

All metrics below come directly from [results/part6_heldout_results.json](results/part6_heldout_results.json) and [results/part6_heldout_tables.md](results/part6_heldout_tables.md). **`Severity only (blend = 1)` ignores detector labels completely** and uses only `paper` historical severity evidence.

| Noise Rate | Plain SBFL `R@1` | CARE (`b=0`) `R@1` | Soft-CARE (`b=0.25`) `R@1` | Severity only (`b=1`, ignores labels) `R@1` | Δ (`Soft - CARE`) | Holm `p` vs CARE (`12`-test) | Holm `p` vs SBFL (`12`-test) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `0%` | `0.8409` | `0.8258` | `0.8258` | `0.5152` | `+0.0000` | `1.00000` | `1.00000` |
| `5%` | `0.8288` | `0.8364` | `0.8076` | `0.5152` | `-0.0288` | `0.69124` | `1.00000` |
| `10%` | `0.8136` | `0.8061` | `0.7667` | `0.5152` | `-0.0394` | `0.12987` | `0.69124` |
| `15%` | `0.6303` | `0.6758` | `0.6879` | `0.5152` | `+0.0121` | `1.00000` | `0.69124` |
| `20%` | `0.3606` | `0.5273` | `0.5742` | `0.5152` | `+0.0470` | `0.27232` | `0.00012` * |
| `30%` | `0.0424` | `0.2424` | `0.3364` | `0.5152` | `+0.0939` | `0.00030` * | `0.00012` * |
| **Avg (`6` levels)** | `0.5861` | `0.6523` | `0.6664` | `0.5152` | `+0.0141` | `raw p = 0.21706` (n.s.) | `raw p = 0.00012` |

*\* Statistically significant after 12-test Holm–Bonferroni correction (`p < 0.05`). On the primary overall test (six-level average `R@1`, Soft-CARE vs. CARE), `Δ = +0.0141`, `95% CI [-0.0078, +0.0351]`, unadjusted `p = 0.21706` (not significant).*

![Single-Root Top-1 Recall vs. Synthetic Label Noise](docs/images/top1_vs_noise.png)

### Secondary Six-Level Averages vs. CARE (Unadjusted p-Values)
- **Top-3 Recall (`R@3`, `132` cases):** Soft-CARE `0.8563` vs. CARE `0.8323` -> Δ = `+0.0240` (`95% CI [+0.0086, +0.0394]`, unadjusted `p = 0.00226`).
- **Top-5 Recall (`R@5`, `132` cases):** Soft-CARE `0.9154` vs. CARE `0.8952` -> Δ = `+0.0202` (`95% CI [+0.0058, +0.0346]`, unadjusted `p = 0.00604`).
- **Mean Average Rank (`MAR`, `131` observable cases, lower is better):** Soft-CARE `2.134` vs. CARE `2.306` -> Δ = `-0.173` (`95% CI [-0.295, -0.046]`, unadjusted `p = 0.00694`).
- **Double-root subset (`8` cases, `Avg Any R@1`):** Soft-CARE `0.7542` vs. CARE `0.6917` vs. Plain SBFL `0.7083`, while `Severity only` (`blend = 1`, ignoring detector labels) achieves `0.8750`.

---

## Blend sensitivity (tuning cases only, descriptive)

> **DESCRIPTIVE TUNING STUDY ONLY:** This sweep evaluates only the `60` tuning cases (`57` single-root, `3` double-root; `5` seeds `101–505`). All `140` held-out cases remain untouched and frozen Soft-CARE v1 remains primary. Because v1 (`blend = 0.25, midpoint = 3.5, steepness = 2.0`) was originally tuned on these `60` cases, comparisons involving v1 here are optimistic. The `paper` profile is evaluated **as currently implemented, before the archived Stage 1 check** ([configs/tuning_blend_study_protocol.json](configs/tuning_blend_study_protocol.json)).

Across `10` `(midpoint, steepness)` pairs (`midpoint` in `[0.5, 2.5, 5.5]`, `steepness` in `[0.25, 1.0, 4.0]`, plus the `(3.5, 2.0)` v1 anchor) and `7` blend values (`0.00` to `1.00`) over `0%–30%` synthetic noise, `real_paper`, and `diagnostic_lat_http`:

- **No blend strictly beat both CARE and Severity only under the `paper` profile:** `0` cells met the strict beat-both rule (`mean > both` with paired `95%` bootstrap CI excluding zero or `>= +0.05` `R@1` gain over both baselines; `18` cells had raw `mean > both` only). Under `paper`, `CARE (blend = 0)` kept the highest six-noise average single-root `R@1` (`0.7772`, `MAR = 1.762`, ranging from `96.5%` at `0%` noise to `55.1%` at `30%` noise), whereas `paper` `Severity only (blend = 1)` scored `45.6%–47.4%` (`results/tuning_blend_study_tables.md`).
- **Single strict cell in the `authors` comparison slice (`m = 3.5, s = 2.0`):** Across the `7` blends run under `authors` for comparison with v1 (`4` raw-only cells at `15%–20%` noise), only **`blend = 0.75` on `diagnostic_lat_http`** passed the strict beat-both criterion (`63.2%` vs. CARE `45.6%`, `95% CI [+0.0526, +0.3158]`; vs. Severity only `57.9%`, `95% CI [-0.0175, +0.1228]`). Given dozens of `(blend, condition)` comparisons across this descriptive sweep, this single strict cell is likely a chance result among many comparisons rather than evidence to replace v1.
- **Double-root tuning subset (`3` cases):** Under `paper` (`m = 3.5, s = 2.0`), average `DR R@1` rose from `82.2%` (`CARE`) to `92.2%` (`b = 0.50`) and reached `100.0%` for `b = 0.75–1.00` at `m = 5.5`; under `authors`, `b = 0.50–0.75` reached `95.6%` vs. CARE `80.0%` and `Severity only` `66.7%`.

![Descriptive Tuning Study Blend-vs-Noise Heatmap](docs/images/tuning_blend_noise_heatmap.png)

Full per-condition tables, seed ranges, and bootstrap intervals are saved in [results/tuning_blend_study_tables.md](results/tuning_blend_study_tables.md) and [results/tuning_blend_study_results.json](results/tuning_blend_study_results.json).

---

## Post-Hoc Profile Comparison (`authors` v1 vs. `paper`)

> **POST-HOC AND EXPLORATORY ONLY:** Frozen `authors`-profile Soft-CARE v1 ([results/part6_heldout_results.json](results/part6_heldout_results.json)) remains the **primary v1 result**. The `paper`-profile held-out run ([configs/posthoc_paper_heldout_protocol.json](configs/posthoc_paper_heldout_protocol.json), [results/posthoc_paper_heldout_tables.md](results/posthoc_paper_heldout_tables.md)) is **post-hoc** because these `140` evaluation cases were viewed in earlier stages, and uses the `paper` profile **as currently implemented, before the archived Stage 1 comparison** (`NewLabeld_alpha_final`; results may change after that comparison and would then be rerun). **No claim is made about which profile (`authors` or `paper`) is correct.**

The frozen v1 `30%`-noise gain (`+9.39` pp Top-1 over CARE under `authors`) **comes from the `authors`-profile CARE baseline being weaker under label corruption** (`24.24%` vs. `46.82%` at `30%` noise; `65.23%` vs. `71.26%` six-level average). The `paper` profile is **our reading of the CARE paper** (with `std_floor_mode = project_unified` as our own choice because the paper gives no std floor, and `baseline_mode = historical` on `th2` even though the paper is inconsistent—Section II p. 3 defines `th2` using $\mu, \sigma$ *"within a sliding time window"* while pp. 3–5 use historical data for severity); the `authors` profile follows the reference code's per-experiment choices. Under `paper` ranking, `CARE (b = 0)` retains higher accuracy across `0%–20%` noise; `Severity only` does not depend on noise and scores lower under `paper` ranking (`45.45%` vs. `51.52%`), so Soft-CARE v1 (`b = 0.25, m = 3.5, s = 2.0`) scores significantly lower than `paper` CARE on average (`65.98%` vs. `71.26%`, Δ = `-0.0528`, `95% CI [-0.0859, -0.0212]`, `raw p = 0.00183`; Holm-significant losses at `5%–20%` noise) and differs non-significantly at `30%` noise (`48.94%` vs. `46.82%`, `Holm p = 0.67743`).

| Condition | CARE `R@1` (`authors` / `paper`) | Soft-CARE `R@1` (`authors` / `paper`) | SevOnly `R@1` (`authors` / `paper`) | CARE `MAR` (`authors` / `paper`) | Soft-CARE `MAR` (`authors` / `paper`) | SevOnly `MAR` (`authors` / `paper`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `0% noise` | 0.8258 / 0.8561 | 0.8258 / 0.7879 | 0.5152 / 0.4545 | 1.573 / 1.366 | 1.534 / 2.107 | 3.053 / 4.298 |
| `5% noise` | 0.8364 / 0.8136 | 0.8076 / 0.7500 | 0.5152 / 0.4545 | 1.563 / 1.708 | 1.656 / 2.284 | 3.053 / 4.298 |
| `10% noise` | 0.8061 / 0.7606 | 0.7667 / 0.7030 | 0.5152 / 0.4545 | 1.577 / 1.945 | 1.617 / 2.492 | 3.053 / 4.298 |
| `15% noise` | 0.6758 / 0.7318 | 0.6879 / 0.6470 | 0.5152 / 0.4545 | 1.873 / 2.188 | 1.869 / 2.696 | 3.053 / 4.298 |
| `20% noise` | 0.5273 / 0.6455 | 0.5742 / 0.5818 | 0.5152 / 0.4545 | 2.424 / 2.511 | 2.299 / 2.985 | 3.053 / 4.298 |
| `30% noise` | 0.2424 / 0.4682 | 0.3364 / 0.4894 | 0.5152 / 0.4545 | 4.827 / 3.475 | 3.826 / 3.701 | 3.053 / 4.298 |
| **Avg (6 noise)** | **0.6523 / 0.7126** | **0.6664 / 0.6598** | **0.5152 / 0.4545** | **2.306 / 2.199** | **2.134 / 2.711** | **3.053 / 4.298** |
| `Real paper (SR)` | 0.0455 / 0.1591 | 0.0682 / 0.1818 | 0.5152 / 0.4545 | 11.244 / 5.588 | 9.115 / 5.275 | 3.053 / 4.298 |
| `Double-root Avg (8 cases, Any R@1)` | 0.6917 / 0.7833 | 0.7542 / 0.8000 | 0.8750 / 0.6250 | 2.808 / 3.512 | 2.575 / 3.452 | 2.500 / 3.875 |

Under the `paper` profile on `diagnostic_lat_http` trace labels, single-root `R@1` is `0.3409` (Plain SBFL), `0.3788` (CARE), `0.4545` (Soft-CARE), and `0.4545` (Severity only). Full `paper`-profile tables and subgroup averages are in [results/posthoc_paper_heldout_tables.md](results/posthoc_paper_heldout_tables.md) and [results/posthoc_paper_heldout_results.json](results/posthoc_paper_heldout_results.json).

---

## Dataset B (Production Benchmark, Descriptive Only)

> **DESCRIPTIVE OUT-OF-SAMPLE CHECK ONLY:** Dataset B ([configs/dataset_b_protocol.json](configs/dataset_b_protocol.json)) contains **only `latency` telemetry** (no CPU, memory, disk, network, or HTTP status) and **no per-trace ground-truth labels**, so Stage 1 automatic detector splits are used without a synthetic noise sweep, and Soft-CARE uses frozen `midpoint = 3.5, steepness = 2.0` calibrated on 9-metric Dataset A without retuning. Reporting is strictly descriptive (`N=25` primary matching the authors' 25 stems, `N=33` total separate, 95% bootstrap CIs with 10,000 resamples, no significance tests or profile claims). **Our Dataset B results are below those published for CARE (`72%` Top-1 in CARE Table V) and are not a reproduction.**

- **Gate checks & two-cluster structure ([results/dataset_b_gates.md](results/dataset_b_gates.md), [results/dataset_b_gate1_diagnosis.md](results/dataset_b_gate1_diagnosis.md)):**
  - `historical_data.csv` (`81.18M` rows) has hourly counts repeating across days (used as released); `27/33` cases overlap by the first-to-last timestamp check; for cases `15`–`25` that range also spans the gap between the two clusters. Active-minute overlap sits at cluster boundary minutes (plus `1,160` interior rows in `4docker_004`), with **`0` shared `trace_id`s** and **`0` full-row matches**.
  - In cases `15`–`25` (`5` in `N=25`, `11` in `N=33`), each CSV holds two 5-minute time clusters sharing `100%` of `trace_id`s, shifted `+12.0h` (`15`–`20`) or `+30.0h` (`21`–`25`), matching on `trace_id/source/target/succ` while `latency` differs only where Cluster 1 is `0.0` and Cluster 2 is positive (`10,434`–`44,500` rows/case, cause unknown). `primary_full` uses the released files (both clusters merged under shared `trace_id`s); `cluster_1_only_15_to_25` and `cluster_2_only_15_to_25` are reported alongside it as pre-declared secondary runs ([results/dataset_b_ranking_report.md](results/dataset_b_ranking_report.md)). All `33/33` root causes are present (`0` misses, `0` failures).

| Run (`N=25` primary / `N=33` total) | Profile | Plain SBFL `R@1` | CARE (`b=0`) `R@1` | Soft-CARE (`b=0.25`) `R@1` | Severity only (`b=1`) `R@1` |
| --- | --- | ---: | ---: | ---: | ---: |
| `primary_full` (`N=25`) | `authors` | 24.0% [8.0%, 40.0%] | 52.0% [32.0%, 72.0%] | 56.0% [36.0%, 76.0%] | 28.0% [12.0%, 48.0%] |
| `primary_full` (`N=25`) | `paper` (reading) | 12.0% [0.0%, 28.0%] | 28.0% [12.0%, 48.0%] | 28.0% [12.0%, 48.0%] | 48.0% [28.0%, 68.0%] |
| `primary_full` (`N=33`) | `authors` | 18.2% [6.1%, 30.3%] | 39.4% [24.2%, 57.6%] | 42.4% [27.3%, 60.6%] | 21.2% [9.1%, 36.4%] |
| `primary_full` (`N=33`) | `paper` (reading) | 9.1% [0.0%, 18.2%] | 21.2% [9.1%, 36.4%] | 21.2% [9.1%, 36.4%] | 36.4% [21.2%, 51.5%] |
| `cluster_1_only_15_to_25` (`N=25`) | `authors` / `paper` | 24.0% / 16.0% | 52.0% / 28.0% | 56.0% / 28.0% | 28.0% / 48.0% |
| `cluster_2_only_15_to_25` (`N=25`) | `authors` / `paper` | 24.0% / 12.0% | 48.0% / 28.0% | 52.0% / 28.0% | 28.0% / 48.0% |

---

## Exploratory Post-Hoc Findings (`latency + http_status` Trace Labels Only)

> **POST-HOC AND EXPLORATORY ONLY:** Frozen Soft-CARE v1 results above ([results/part6_heldout_results.json](results/part6_heldout_results.json)) remain the **primary project results**. The run below ([docs/posthoc_detector_protocol.md](docs/posthoc_detector_protocol.md), committed before execution; [scripts/run_posthoc_lat_http.py](scripts/run_posthoc_lat_http.py)) was executed once on the `140` evaluation cases after those cases had already been inspected in Parts 3–4, Part 6 v1, and Part 8. Only the input trace labels (`diagnostic_lat_http`: `paper` profile with `historical`, `project_unified`, `th1 = 0.1`, `th2 = 1.0`, zero tuning) use `latency` and `http_status` only; CARE and Soft-CARE graph weights (`authors` profile) and Soft-CARE's severity clue (`paper` profile) still use all available metrics, and the `Severity only` reference row comes from the frozen all-metrics Part 6 run rather than `latency + http_status` ([results/posthoc_lat_http_results.json](results/posthoc_lat_http_results.json), [results/posthoc_lat_http_tables.md](results/posthoc_lat_http_tables.md)).

### Stage 1 Detector & Localization Comparison (`140` Evaluation Cases)

- **Detector trace accuracy (`140` cases):** Dropping resource metrics cuts flagged traces from `78.98%` (`23` all-flagged cases) to `15.39%` (`0` all-flagged cases), lifts trace precision from `0.1043` to `0.4908`, and keeps recall at `0.8939` vs. `0.9750` (`abort` recall stays `1.0000`; `cpu` `0.9994 -> 0.8513`; `delay` `0.9219 -> 0.8186`).

| Scope & Detector | Method | `R@1` (`Any` for DR) | `R@3` | `R@5` | `MAR` ↓ | `delay` `R@1` | `abort` `R@1` | `cpu` `R@1` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Single-root (`132`; `131` MAR)** | | | | | | (`n=59`) | (`n=40`) | (`n=33`) |
| `paper` (all metrics) | `Plain SBFL` | `0.0455` | `0.1515` | `0.2424` | `11.7023` | `0.1017` | `0.0000` | `0.0000` |
| `paper` (all metrics) | `CARE (b=0)` | `0.0455` | `0.1439` | `0.2576` | `11.2443` | `0.1017` | `0.0000` | `0.0000` |
| `paper` (all metrics) | `Soft-CARE v1` | `0.0682` | `0.2500` | `0.3864` | `9.1145` | `0.0847` | `0.0250` | `0.0909` |
| `diagnostic_lat_http` | `Plain SBFL` | `0.3409` | `0.6591` | `0.7500` | `3.8855` | `0.3220` | `0.3000` | `0.4242` |
| `diagnostic_lat_http` | `CARE (b=0)` | `0.3712` | `0.6439` | `0.7727` | `3.7710` | `0.3729` | `0.3250` | `0.4242` |
| `diagnostic_lat_http` | `Soft-CARE v1` | `0.4167` | `0.7348` | `0.8030` | `3.4198` | `0.3729` | `0.3500` | `0.5758` |
| *Reference (all metrics, ignores labels)* | `Severity only (b=1, Part 6)` | **`0.5152`** | `0.7348` | **`0.8409`** | **`3.0534`** | **`0.4237`** | **`0.3750`** | **`0.8485`** |
| **Double-root (`8` cases, separate)** | | | | | | (`n=2`) | (`n=0`) | (`n=6`) |
| `paper` (all metrics) | `Plain SBFL` / `CARE` / `Soft-CARE` | `0.0000` / `0.0000` / `0.2500` | `0.125` / `0.125` / `0.500` | `0.375` / `0.500` / `0.625` | `9.44` / `9.13` / `7.69` | `0.00` / `0.00` / `0.00` | — | `0.00` / `0.00` / `0.33` |
| `diagnostic_lat_http` | `Plain SBFL` | `0.5000` (`FR@2 0.25`) | `0.8750` | `1.0000` | `3.1875` | `0.0000` | — | `0.6667` |
| `diagnostic_lat_http` | `CARE (b=0)` | `0.6250` (`FR@2 0.25`) | `0.8750` | `1.0000` | `3.3750` | `1.0000` | — | `0.5000` |
| `diagnostic_lat_http` | `Soft-CARE v1` | `0.7500` (`FR@2 0.125`) | `1.0000` | `1.0000` | `3.0000` | `0.5000` | — | `0.8333` |
| *Reference (all metrics, ignores labels)* | `Severity only (b=1, Part 6)` | **`0.8750`** (`FR@2 0.25`) | `1.0000` | `1.0000` | **`2.5000`** | `0.5000` | — | **`1.0000`** |

### Fixed/Broken Transitions and Comparison Against `Severity only`
- **Single-root & double-root transitions (`diagnostic_lat_http` vs. `paper`):** `Plain SBFL` fixed `40` single-root (`1` broken: `verification-code_delay_1025`, net `+39`) and `4` double-root (`0` broken); `CARE` fixed `44` single-root (`1` broken: `verification-code_delay_1014`, net `+43`) and `5` double-root (`0` broken); `Soft-CARE v1` fixed `46` single-root (`0` broken, net `+46`) and `4` double-root (`0` broken). All three single-root `R@1` and `MAR` gains are significant under paired permutation tests (`Holm p = 0.00003`, `3`-test family).
- **All-metrics `Severity only` still outperforms label-based methods:** Within `diagnostic_lat_http`, `Soft-CARE v1 - CARE` (`+0.0455` `R@1`, `95% CI [-0.0152, +0.1061]`, `p = 0.21008`) is not statistically significant, whereas the all-metrics **`Severity only` baseline (`0.5152`) still beats `CARE` (`-0.1439`, `Holm p = 0.01892`) and `Soft-CARE v1` (`-0.0985`, `raw p = 0.03584`, `Holm p = 0.10752`)**, driven primarily by `cpu` faults (`0.8485` vs. `0.4242` / `0.5758`).

---

## Dashboard

![Soft-CARE Root-Cause Explorer](docs/images/dashboard.png)

*Figure 1: `Incident` tab of the blinded Streamlit explorer (`INC-001`, `0%` added label noise, `seed 101`) using recorded benchmark `dataset_label` values rather than a real runtime detector (`27/1570` flagged requests across `31` services; `42/1570` strongly abnormal traces at score `>= 0.7`; top suspect `user (a suspect, not confirmed)`). Ground truth stays hidden until `Reveal`; the experimental AI explainer panel sits below the fold in this cropped view.*

---

## Limitations

1. **Synthetic label noise uses `dataset_label`:** The noise sweeps flip ground-truth benchmark `dataset_label` values rather than runtime detector outputs ([configs/part6_heldout_protocol.json](configs/part6_heldout_protocol.json)).
2. **Every label-based method scores poorly under the real Stage 1 detector:** Using `authors` Stage 1 `detector_label` (`52.06%` flagged, `0.1211` precision, `0.7462` recall), single-root `R@1` is **`0.0227`** (Plain SBFL), **`0.0379`** (CARE), and **`0.1061`** (Soft-CARE). Using `paper` `detector_label` (`78.98%` flagged, `0.1043` precision, `0.9750` recall, `23` all-flagged cases), single-root `R@1` is `0.0455`, `0.0455`, and `0.0682` ([results/part6_heldout_tables.md](results/part6_heldout_tables.md)). By contrast, "Severity only" ignores detector labels and scores **`51.5%`** Top-1 (`0.5152`) on the same `132` cases (noted after seeing the results).
3. **`Severity only` beats Soft-CARE at high noise and on double-root `Any R@1`:** Because `Severity only (blend = 1)` ignores detector labels, it avoids `30%` noise corruption and scores **`0.5152`** vs. Soft-CARE's **`0.3364`** at `30%` noise (and `0.8750` vs. `0.7542` average `Any R@1` on `8` double-root cases). Soft-CARE also trails CARE on average `R@1` for `abort` (`0.6508` vs. `0.6667`) and `container` (`0.1381` vs. `0.1952`) faults, and `3,178` of `10,803` high-severity (`> 1,000`) `paper` traces carry `dataset_label = 0` due to zero-variance or drifted clean baselines ([docs/discrepancies.md](docs/discrepancies.md)).
4. **CARE is only partly reproduced:** Stages 2–4 match the authors' `Noise/0/Ochiai.xlsx` closely when given `dataset_label` (`85.1%` Worst / `89.9%` Dense `R@1` across `188` single-root cases, `175/188` exact rank matches, `MAE = 0.0087`), whereas Stage 1 (`4.3%` `authors` / `15.4%` `paper` vs. `88.8%` in `all.xlsx`) cannot be reproduced from the public repo scripts alone: the authors' precomputed `D:\NewLabeld_alpha_final` pickles are not in `reference_care/` or `A.zip` (the author later shared the archived files via Google Drive, but we have not yet been able to access them, so Stage 1 has not been compared) ([docs/discrepancies.md](docs/discrepancies.md)).
5. **Experimental AI explainer findings (`20` stress-weighted incidents, `gemini-3.5-flash-lite`):** All `20/20` live calls succeeded (`0` API failures). AI-assisted scoring with final decisions by the author yielded `correct = 5/20` (`clean_0`: `3/9`, `noise_20`: `1/4`, `noise_30`: `0/4`, `real_authors`: `1/3`; true cause in top `3` for `9/20`, reflecting hard-case oversampling rather than overall held-out accuracy), `unsupported_claim = 6/20` (`INC-029`, `INC-022`, `INC-075`, `INC-064`, `INC-006`, plus minor `INC-099`), and `useful_next_step = 20/20` (a low bar where checks often repeat matched runbook notes). Regex audit post-checks raised `5` false disagreement alarms (`INC-136`, `INC-029`, `INC-131`, `INC-123`, `INC-052`) while missing the `5` substantive unsupported claims flagged in human scoring (`INC-029`, `INC-022`, `INC-075`, `INC-064`, `INC-006`) ([results/part8_human_scoring_sheet.csv](results/part8_human_scoring_sheet.csv), [results/part8_explainer_live_eval.json](results/part8_explainer_live_eval.json), [docs/build_log.md](docs/build_log.md)).
6. **Held-out overlap with earlier diagnostics:** The 140 held-out cases were not used to tune Soft-CARE, but they were included in the earlier CARE reproduction and diagnostic runs (Parts 3-4), so they are not completely unseen ([docs/build_log.md](docs/build_log.md)).
7. **`paper` profile is our reading with unverified Stage 1:** Our `paper` preset reflects our reading of the CARE paper, uses `std_floor_mode = project_unified` by our own choice (the paper specifies no floor), and uses `historical` `th2` even though the paper itself is inconsistent on the `th2` baseline (sliding window on p. 3 vs. historical severity on pp. 3–5). It also precedes the archived `NewLabeld_alpha_final` comparison ([docs/discrepancies.md](docs/discrepancies.md)).
8. **v1 parameter tuning scope:** Frozen Soft-CARE v1 parameters (`blend = 0.25, midpoint = 3.5, steepness = 2.0`) were tuned under the `authors` ranking profile rather than the `paper` profile ([configs/part6_tuning_protocol.json](configs/part6_tuning_protocol.json)).
9. **Post-hoc `paper`-profile held-out run:** The `paper`-profile held-out evaluation is post-hoc because the `140` evaluation cases were previously viewed in earlier stages ([results/posthoc_paper_heldout_tables.md](results/posthoc_paper_heldout_tables.md)).
10. **Dataset B constraints (descriptive only, not a reproduction):** Dataset B has `latency` only and no per-trace ground-truth labels; Soft-CARE uses frozen 9-metric parameters from Dataset A; `historical_data.csv` has repeating hourly counts and `27/33` cases overlap by the first-to-last timestamp check (`0` shared `trace_id`s); cases `15`–`25` merge two clusters whose `latency` differs in `10,434`–`44,500` rows per case; and our results are below those published for CARE and are not a reproduction ([results/dataset_b_ranking_report.md](results/dataset_b_ranking_report.md)).

---

## Reproducing the Results

### Install and Open the Dashboard

**Live demo:** https://finalyearproject01.streamlit.app/ (read-only; if it is asleep, click the wake button and wait)

<details>
<summary>Run it locally or reproduce the results</summary>

Verified from a fresh clone in a temporary directory (`%TEMP%\sc_dash_test\Soft-CARE-`):

- **Requirements & disk space:**
  - **Python:** `>=3.11,<3.12` (verified on `Python 3.11.9`; `pyproject.toml` rejects Python `3.12`/`3.13`).
  - **Git:** Any recent CLI build (verified on `git version 2.53.0.windows.1`).
  - **Disk space:** `671.60 MB` measured in our fresh clone (`35.03 MB` working tree + `4.78 MB` `.git` + `631.79 MB` `.venv`). *(Add `217.86 MB` for `A.zip` plus `790.43 MB` extracted `data/raw/A/` only if you download the raw dataset to re-run Stage 1–4 pipelines or re-export payloads.)*
  - **Saved results vs. raw dataset:** **The dashboard does NOT need `data/raw/A/`.** It reads only the pre-exported files already tracked in Git under [results/dashboard/](results/dashboard/) (`143` files, `25.7 MB`) and [results/part6_heldout_results.json](results/part6_heldout_results.json).

- **Clone, virtual environment, and install (Windows PowerShell):**
  *(Use a short directory path on Windows, such as `C:\sc`, to avoid Windows path-length errors during installation.)*

  ```powershell
  git clone https://github.com/Hitesh-kumar06/Soft-CARE-.git
  cd Soft-CARE-

  & "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
  .\.venv\Scripts\python.exe --version
  .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
  ```

- **Clone, virtual environment, and install (macOS / Linux):**

  ```bash
  git clone https://github.com/Hitesh-kumar06/Soft-CARE-.git
  cd Soft-CARE-

  python3.11 -m venv .venv
  ./.venv/bin/python --version
  ./.venv/bin/python -m pip install -e ".[dev]"
  ```

- **Run the unit tests (optional verification):**

  ```powershell
  .\.venv\Scripts\python.exe -m pytest -q
  # Or skip only the slow 200-case check when raw data is extracted:
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -q
  ```

  Without gitignored `data/raw/A/` or `reference_care/`, raw-data integration tests skip automatically via `pytest.skip(...)` (the Task 37 fresh-clone check before adding `tests/test_dataset_b_loader.py` returned `53 passed, 8 skipped, 1 deselected in 24.61s`; locally with raw data and Dataset B synthetic tests present, the `-k "not blend_zero_matches_care"` suite passes `72` tests).

- **Run the dashboard and address to open:**

  ```powershell
  # Windows PowerShell (macOS/Linux: ./.venv/bin/python -m streamlit run app/dashboard.py)
  .\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
  ```

  Open the **Local URL** printed by Streamlit: **`http://localhost:8501`** (on our fresh clone probe with `--server.port 8512`, `/_stcore/health` returned `200:ok` and `/` returned `200`). To regenerate the summary chart beforehand, run `.\.venv\Scripts\python.exe scripts/plot_heldout_top1_chart.py`.

- **Optional AI explainer (`.env` key vs. no-key behavior):**
  - The key name read by `load_api_key_from_env` is **`GEMINI_API_KEY`** (set inside a gitignored `.env` file in the repo root as `GEMINI_API_KEY=your_key`, or exported as an environment variable).
  - **Without a key:** [app/dashboard.py](app/dashboard.py) hides live Gemini mode and runs only **`"Fake / offline tester (not a real model)"`**, printing a warning banner (`"Offline / fake test answer (not a real model — excluded from the 20 evaluation scores)."`). Even with a key set, live `gemini-3.5-flash-lite` requests execute only after checking the confirmation box next to `Generate explanation`.

- **Troubleshooting (possible causes):**
  - **`credentials.toml` `PermissionError` or welcome email prompt (`Email:`):** Observed in our fresh-clone probe when a restricted sandbox blocked `C:\Users\<user>\.streamlit\credentials.toml` (`PermissionError: [Errno 13]` / `[WinError 5]`), pausing Streamlit at its `Email:` prompt before binding the port. **Fix:** Run `.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py --server.headless true` in a normal writable shell (verified with an empty temporary home directory to bypass the prompt without touching `credentials.toml`), then open `http://localhost:8501` manually, or press `Enter` at the `Email:` prompt.
  - **Wrong Python (`Requires-Python >=3.11,<3.12` or `infomap` wheel/build failure):** Remove `.venv` and recreate it explicitly with Python `3.11` (`python3.11 -m venv .venv` on macOS/Linux or `$env:LOCALAPPDATA\Programs\Python\Python311\python.exe` on Windows); confirm `python --version` inside `.venv` reports `3.11.x`.
  - **Missing packages (`ModuleNotFoundError: No module named 'care_rca'` or `'streamlit'`):** Invoke modules through the `.venv` interpreter (`.\.venv\Scripts\python.exe -m ...` or `./.venv/bin/python -m ...`), not global Python, and re-run `pip install -e ".[dev]"`. On Windows, if `pip install` fails with `WinError 206` path-length errors, move the clone to a shorter path (e.g., `C:\sc`).
  - **Busy port (`Port 8501 is already in use`):** Run `.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py --server.port 8512` and open `http://localhost:8512`, or stop the existing Streamlit process.
  - **Blank page:** Open `http://localhost:8501` directly rather than `0.0.0.0`, confirm `.streamlit/config.toml` is present, and hard-refresh (`Ctrl+Shift+R`).
  - **Missing `results` folder (`Saved dashboard files not found`):** Run Streamlit from inside the `Soft-CARE-` root directory and verify [results/dashboard/incident_index.json](results/dashboard/incident_index.json) and [results/part6_heldout_results.json](results/part6_heldout_results.json) exist (`git checkout -- results/` restores tracked exports, or re-export from `data/raw/A/` using the commands below).

### Optional: Re-run Pipelines from Raw Data or Experimental Explainer CLI

Re-running Dataset A pipelines (`scripts/run_part6_tuning.py`, `scripts/run_part6_heldout.py`, `scripts/run_posthoc_paper_heldout.py`, `scripts/run_posthoc_lat_http.py`) or dashboard exports requires extracting `A.zip` from Zenodo (`MD5 4714d3e26bff292af37bde33c2f37277`) into `data/raw/A/`:

```powershell
.\.venv\Scripts\python.exe scripts/export_dashboard_data.py
.\.venv\Scripts\python.exe scripts/export_part8_suspect_evidence.py
```

To re-run Dataset B gates and ranking (`data/raw/B.zip`, MD5 `3dc940749e433e8497d1dc972812b2a9`, kept zipped and streamed under `4 GB` RAM) — **warning: these commands can overwrite committed files in `results/`**:

```powershell
.\.venv\Scripts\python.exe scripts/run_dataset_b_gates.py
.\.venv\Scripts\python.exe scripts/check_dataset_b_cluster_copies.py
.\.venv\Scripts\python.exe scripts/run_dataset_b_ranking.py
```

Running `.\.venv\Scripts\python.exe scripts/evaluate_part8_explainer.py --mode fake` evaluates offline without an API key; pass `--mode gemini --allow-live-api` only when `GEMINI_API_KEY` is configured in `.env`.

</details>

---

## Project Structure, Future Work, AI Disclosure, and References

### Project Structure

```text
app/dashboard.py                 # Blinded Streamlit explorer + Approve/Reject JSONL logging
configs/                         # Fixed split, tuning/held-out/Dataset B protocols, profiles, 20 eval IDs
docs/                            # Build log, checklist, paper discrepancies, scoring rules, images
results/                         # Dataset A & B tables/JSON, dashboard payloads, Part 8 eval & human scores
scripts/                         # Stage 1-4, Part 6/post-hoc & Dataset B runners, exporters, explainer eval, charts
src/care_rca/                    # Modular CARE, Soft-CARE, evaluation, dashboard helpers, and explainer
tests/                           # Unit and integration tests covering Stages 1-4, noise, Dataset B, UI, and explainer
```

### Future Work
- Improve Stage 1 anomaly detection (`precision = 0.1211` currently) so CARE/Soft-CARE do not depend on `dataset_label`.
- Exclude or decouple zero-variance (`std == 0`) and cross-run drifted metrics inside Soft-CARE's logistic evidence score.
- Replace regex-based explainer post-checks with structured claim-to-prompt verification to catch baseline and count hallucinations (`6/20` in human scoring).

### AI Assistance Disclosure
- **Code, tests, scripts, and initial documentation:** Written with AI coding assistance (Claude and Gemini in Antigravity) under repository constraints (`AGENTS.md`).
- **Checks performed by the author:** Reviewed and approved architectural plans, discrepancies, parameter freezes, and scoring rules; tested the Streamlit dashboard in the browser across three incidents (verifying `Reveal` hiding/resetting on switch, model prompt blinding, and local-only `Approve`/`Reject` logging); ran live single-incident explainer checks (`INC-002`) and made all final human grading decisions in [results/part8_human_scoring_sheet.csv](results/part8_human_scoring_sheet.csv) with AI-assisted answer review (Claude).

### References
- **CARE Paper:** Mahsa Panahandeh, Naser Ezzati-Jivan, Abdelwahab Hamou-Lhadj, and James Miller, *"CARE: Context Aware Root Cause Identification Using Distributed Traces and Profiling Metrics"*, *IEEE Transactions on Software Engineering*, vol. 52, no. 2, pp. 691–715, Feb. 2026, DOI: [10.1109/TSE.2025.3645143](https://doi.org/10.1109/TSE.2025.3645143).
- **CARE Reference Repository:** Panahandeh et al., [CARE-Context-Aware-Root-Cause-Identification-Using-Distributed-Traces-and-Profiling-Metrics](https://github.com/M-panahandeh/CARE-Context-Aware-Root-Cause-Identification-Using-Distributed-Traces-and-Profiling-Metrics).
- **Dataset Mirror and Original Benchmark:** Panahandeh (2026), *"CARE Experimental Dataset Mirror"*, Zenodo record [20416438](https://zenodo.org/records/20416438) (`A.zip`, MD5 `4714d3e26bff292af37bde33c2f37277`), mirroring the TraceRCA TrainTicket benchmark dataset ([NetManAIOps/TraceRCA](https://github.com/NetManAIOps/TraceRCA)).
- **Internal Documents:** [docs/discrepancies.md](docs/discrepancies.md), [docs/part8_scoring_rules.md](docs/part8_scoring_rules.md), [docs/build_log.md](docs/build_log.md), [docs/checklist.csv](docs/checklist.csv).
