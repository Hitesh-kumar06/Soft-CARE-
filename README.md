# Soft-CARE: Severity-Blended Microservice Root-Cause Localization

Spectrum-based fault localization (`SBFL`) and Context-Aware Root-Cause Identification (`CARE`) lose Top-1 accuracy sharply when noisy trace anomaly detectors mislabel normal or failing requests. **Soft-CARE** blends binary trace detector labels with a bounded `[0, 1]` telemetry severity clue from clean historical baselines, alongside a blinded Streamlit incident explorer and an experimental `gemini-3.5-flash-lite` explainer. Across `132` held-out single-root TrainTicket cases using dataset labels, Soft-CARE outperforms CARE at `30%` synthetic label noise (`33.64%` vs. `24.24%` Top-1, `Holm p = 0.00030`) with no significant six-level average Top-1 gain (`66.64%` vs. `65.23%`, `p = 0.21706`). Under the real Stage 1 detector, every label-based method scores about `11%` Top-1 or lower. By contrast, "Severity only" ignores detector labels and scores `51.5%` Top-1 on the same cases (a comparison noted after seeing the results).

---

## Research Question, Contributions, and Comparison

**Research question:** Does replacing binary `0/1` trace labels in CARE with continuous trace weights `p(T) in [0, 1]` that blend detector labels and compressed telemetry severity improve root-cause ranking under noisy labels without degrading clean-label accuracy?

### From the CARE Paper and Reference Code (`reference_care/`)
- Two weighted Service Call Graphs (abnormal vs. normal traffic) constructed from invocation severities (Algorithm 1 / Eq. 3).
- Heuristic community detection (`find_weighted_groups`), node-and-community PageRank scoring (Eq. 4, `0.2 / 0.8`), Jaccard-diverse trace prioritization (Eq. 9), and weighted Ochiai / M2 spectrum localization (Eq. 10–11).
- Documented paper-vs-code differences recorded in [docs/discrepancies.md](docs/discrepancies.md).

### Added in This Project
- **Flagged CARE reproduction (`authors` vs. `paper` profiles):** Separates empirical vs. historical Stage 1 baselines, std floors, community traversal direction, normal-graph weighting, and spectrum non-coverage counting ([configs/profiles.yaml](configs/profiles.yaml)).
- **Soft-CARE continuous trace weighting:** Splits every trace fractionally between the abnormal (`p(T)`) and normal (`1 - p(T)`) pipelines using tuned parameters frozen on `60` tuning cases ([src/care_rca/soft_care.py](src/care_rca/soft_care.py), [configs/part6_tuning_protocol.json](configs/part6_tuning_protocol.json)).
- **Held-out evaluation:** Evaluates `140` held-out cases across `6` synthetic noise rates and `5` seeds with `95%` bootstrap confidence intervals, paired sign-flip permutation tests, and Holm–Bonferroni correction ([configs/part6_heldout_protocol.json](configs/part6_heldout_protocol.json), [results/part6_heldout_tables.md](results/part6_heldout_tables.md)).
- **Blinded explorer and experimental explainer:** Provides a read-only Streamlit dashboard with ground truth hidden behind `Reveal` ([app/dashboard.py](app/dashboard.py)) and an experimental read-only explainer evaluated on `20` stratified incidents ([src/care_rca/explainer.py](src/care_rca/explainer.py), [docs/part8_scoring_rules.md](docs/part8_scoring_rules.md)).

### Factual Comparison: Plain SBFL vs. CARE vs. Soft-CARE (This Project)

| Aspect | Plain SBFL ([src/care_rca/sbfl.py](src/care_rca/sbfl.py)) | CARE (`blend = 0`, `authors` profile) | Soft-CARE (This Project, `blend = 0.25`) |
|---|---|---|---|
| **Telemetry used** | Binary trace labels and service coverage counts (`Oef, Onf, Oep, Onp`) | Trace labels plus Edge-level Stage 1 feature selection and `alpha` severity | Same Stage 1–4 inputs as CARE plus `paper`-baseline logistic evidence clue |
| **Trace weighting** | Hard `0` or `1` per trace | Hard `0` or `1` per trace (`blend = 0`) | Continuous `p(T) = 0.75 * label + 0.25 * evidence(T)` in `[0, 1]` |
| **Context graph weighting** | None (unweighted Ochiai) | Weighted abnormal/normal SCGs, community detection, Eq. (4) PageRank, Eq. (9) traces | Same SCG, community, PageRank, and trace pipeline with `p` / `1 - p` trace split |
| **Clean-label behavior (`0%` noise)** | Single-Root `R@1 = 0.8409` (`MAR = 1.412`) | Single-Root `R@1 = 0.8258` (`MAR = 1.573`) | Single-Root `R@1 = 0.8258` (`MAR = 1.534`) |
| **`30%` synthetic label noise** | Single-Root `R@1 = 0.0424` (`MAR = 5.699`) | Single-Root `R@1 = 0.2424` (`MAR = 4.827`) | Single-Root `R@1 = 0.3364` (`MAR = 3.826`) |
| **UI and LLM explanation** | None | None | Blinded Streamlit dashboard ([app/dashboard.py](app/dashboard.py)) + experimental explainer ([src/care_rca/explainer.py](src/care_rca/explainer.py)) |

---

## Method

Soft-CARE retains CARE's four-stage ranking structure (`authors` ranking profile) while replacing binary trace partitioning with continuous weighting:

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

## Dashboard

![Soft-CARE Root-Cause Explorer](docs/images/dashboard.png)

*Figure 1: `Incident` tab of the blinded Streamlit explorer (`INC-001`, `0%` added label noise, `seed 101`) using recorded benchmark `dataset_label` values rather than a real runtime detector (`27/1570` flagged requests across `31` services; `42/1570` strongly abnormal traces at score `>= 0.7`; top suspect `user (a suspect, not confirmed)`). Ground truth stays hidden until `Reveal`; the experimental AI explainer panel sits below the fold in this cropped view.*

---

## Limitations

1. **Synthetic label noise uses `dataset_label`:** The noise sweeps flip ground-truth benchmark `dataset_label` values rather than runtime detector outputs ([configs/part6_heldout_protocol.json](configs/part6_heldout_protocol.json)).
2. **Every label-based method scores poorly under the real Stage 1 detector:** Using `authors` Stage 1 `detector_label` (`52.06%` flagged, `0.1211` precision, `0.7462` recall), single-root `R@1` is **`0.0227`** (Plain SBFL), **`0.0379`** (CARE), and **`0.1061`** (Soft-CARE). Using `paper` `detector_label` (`78.98%` flagged, `0.1043` precision, `0.9750` recall, `23` all-flagged cases), single-root `R@1` is `0.0455`, `0.0455`, and `0.0682` ([results/part6_heldout_tables.md](results/part6_heldout_tables.md)). By contrast, "Severity only" ignores detector labels and scores **`51.5%`** Top-1 (`0.5152`) on the same `132` cases (noted after seeing the results).
3. **`Severity only` beats Soft-CARE at high noise and on double-root `Any R@1`:** Because `Severity only (blend = 1)` ignores detector labels, it avoids `30%` noise corruption and scores **`0.5152`** vs. Soft-CARE's **`0.3364`** at `30%` noise (and `0.8750` vs. `0.7542` average `Any R@1` on `8` double-root cases). Soft-CARE also trails CARE on average `R@1` for `abort` (`0.6508` vs. `0.6667`) and `container` (`0.1381` vs. `0.1952`) faults, and `3,178` of `10,803` high-severity (`> 1,000`) `paper` traces carry `dataset_label = 0` due to zero-variance or drifted clean baselines ([docs/discrepancies.md](docs/discrepancies.md)).
4. **CARE is only partly reproduced:** Stages 2–4 match the authors' `Noise/0/Ochiai.xlsx` closely when given `dataset_label` (`85.1%` Worst / `89.9%` Dense `R@1` across `188` single-root cases, `175/188` exact rank matches, `MAE = 0.0087`), whereas Stage 1 (`4.3%` `authors` / `15.4%` `paper` vs. `88.8%` in `all.xlsx`) cannot be reproduced end-to-end because the authors' precomputed `D:\NewLabeld_alpha_final` pickles are not published ([docs/discrepancies.md](docs/discrepancies.md)).
5. **Experimental AI explainer findings (`20` stress-weighted incidents, `gemini-3.5-flash-lite`):** All `20/20` live calls succeeded (`0` API failures). AI-assisted scoring with final decisions by the author yielded `correct = 5/20` (`clean_0`: `3/9`, `noise_20`: `1/4`, `noise_30`: `0/4`, `real_authors`: `1/3`; true cause in top `3` for `9/20`, reflecting hard-case oversampling rather than overall held-out accuracy), `unsupported_claim = 6/20` (`INC-029`, `INC-022`, `INC-075`, `INC-064`, `INC-006`, plus minor `INC-099`), and `useful_next_step = 20/20` (a low bar where checks often repeat matched runbook notes). Regex audit post-checks raised `5` false disagreement alarms (`INC-136`, `INC-029`, `INC-131`, `INC-123`, `INC-052`) while missing the `5` substantive unsupported claims flagged in human scoring (`INC-029`, `INC-022`, `INC-075`, `INC-064`, `INC-006`) ([results/part8_human_scoring_sheet.csv](results/part8_human_scoring_sheet.csv), [results/part8_explainer_live_eval.json](results/part8_explainer_live_eval.json), [docs/build_log.md](docs/build_log.md)).
6. **Held-out overlap with earlier diagnostics:** The 140 held-out cases were not used to tune Soft-CARE, but they were included in the earlier CARE reproduction and diagnostic runs (Parts 3-4), so they are not completely unseen ([docs/build_log.md](docs/build_log.md)).

---

## Reproducing the Results

### Clone and Setup (`.venv`, Python 3.11 required)

`pyproject.toml` requires Python `>=3.11,<3.12`. Explicitly invoke Python 3.11 so default Python 3.12/3.13 installs do not fail during `pip install`:

```powershell
git clone https://github.com/Hitesh-kumar06/Soft-CARE-.git
cd Soft-CARE-

& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

### Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
```

On a fresh clone (without gitignored `data/raw/A/` or `reference_care/`), `51` tests pass and `8` raw/reference integration tests skip cleanly (`1` slow 200-case equivalence test deselected via `-k`).

### Open the Dashboard and Regenerate the Results Chart

```powershell
.\.venv\Scripts\python.exe scripts/plot_heldout_top1_chart.py
.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py
```

Open the local URL printed by Streamlit (typically `http://localhost:8501`).

### Optional: Re-export from Raw `.pkl` Data or Run Experimental AI Explainer

Re-running full tuning/held-out pipelines or dashboard exports requires extracting `A.zip` from Zenodo (`MD5 4714d3e26bff292af37bde33c2f37277`) into `data/raw/A/`:

```powershell
.\.venv\Scripts\python.exe scripts/export_dashboard_data.py
.\.venv\Scripts\python.exe scripts/export_part8_suspect_evidence.py
```

By default, `scripts/evaluate_part8_explainer.py --mode fake` and the dashboard run an offline test stub (`excluded_from_scores = true`). To call `gemini-3.5-flash-lite`, add `GEMINI_API_KEY=...` to a local gitignored `.env` file and run with `--mode gemini --allow-live-api`.

---

## Project Structure, Future Work, AI Disclosure, and References

### Project Structure

```text
app/dashboard.py                 # Blinded Streamlit explorer + Approve/Reject JSONL logging
configs/                         # Fixed split, tuning/held-out protocols, profiles, 20 eval IDs
docs/                            # Build log, checklist, paper discrepancies, scoring rules, images
results/                         # Held-out tables/JSON, dashboard payloads, Part 8 eval & human scores
scripts/                         # Stage 1-4 runners, Part 6 sweeps, exporters, explainer eval, chart script
src/care_rca/                    # Modular CARE, Soft-CARE, evaluation, dashboard helpers, and explainer
tests/                           # Unit and integration tests covering Stages 1-4, noise, UI, and explainer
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
