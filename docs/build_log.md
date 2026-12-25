# Build Log

## Task 1: Project Rules Setup (`AGENTS.md`)

### 1. What you built and which files changed
- Created [AGENTS.md](../AGENTS.md) at the repository root containing the mentoring role, laptop hardware constraints (8 GB RAM, Intel i5, integrated graphics), code style standards, working rules, and post-task reporting format.
- Created [docs/build_log.md](../docs/build_log.md) to track reports after every task.

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Placing the rules in `AGENTS.md` at the repository root gives a single, version-controlled source of truth that is automatically visible to coding assistants and easy for a team to maintain. Grouping rules into Hardware Constraints, Code Style, Working Rules, and Post-Task Reporting keeps them quick to scan before each task.
- **Rejected alternative**: Keeping the rules only in chat history. Chat context gets compacted or lost across sessions, whereas a file in the repository persists across every session and task.

### 3. How the data flows, in simple English
Before starting any task, I read `AGENTS.md` to load your hardware limits, coding standards, and workflow rules. Before writing code, I present a short plan and wait for your approval. After finishing each task, I append a structured summary to `docs/build_log.md` and show it to you.

### 4. The command to test it and the expected output
Run in PowerShell from the project root (`c:\Users\NARAYANA\Downloads\CARE_RCA_Project`):
```powershell
Get-Item AGENTS.md, docs/build_log.md | Select-Object Name, Length
```
Expected output: a table listing `AGENTS.md` and `build_log.md` with their non-zero byte lengths and exit code `0`.

### 5. What could break
- If a future session skips reading `AGENTS.md`, hardware constraints (such as 8 GB RAM) or style rules could be violated.
- If `docs/build_log.md` is overwritten instead of appended to on later tasks, earlier task logs would be lost.

### 6. Three viva questions about this part, with answers
1. **Why do we explicitly record hardware constraints (8 GB RAM, Intel i5, integrated graphics) in `AGENTS.md`?**
   Because architectural choices—such as loading full datasets into memory vs. streaming/chunking, choosing CPU-friendly algorithms over GPU-heavy deep models, and limiting parallel workers—depend directly on available RAM and compute. Documenting them prevents out-of-memory failures later.
2. **Why is "comments explain why, not what" preferred in maintainable codebases?**
   Well-named functions and variables already show *what* the code does. Comments that repeat the code go stale when code changes, whereas comments explaining *why* (e.g., an assumption, paper nuance, or memory trade-off) preserve design intent for future readers.
3. **Why should a team keep a build log alongside code changes?**
   A build log captures design rationale, rejected alternatives, data flow, and verification commands for each milestone. This makes debugging, onboarding, and viva/project defense preparation much faster than reading raw diffs alone.

---

## Task 2: Reference Repository Audit & Project Architecture Proposal

### 1. What you built and which files changed
- Cloned the authors' repository into [reference_care](../reference_care) without modifying any files inside it.
- Read and audited the CARE paper and key files across `reference_care/`, including [README.md](../reference_care/README.md), [trainticket_config.py](../reference_care/trainticket_config.py), [CARE/run_selecting_features.py](../reference_care/CARE/run_selecting_features.py), [CARE/AnomalyDetection_alphacomputation.py](../reference_care/CARE/AnomalyDetection_alphacomputation.py), [CARE/weightedSpectrumAnalysis.py](../reference_care/CARE/weightedSpectrumAnalysis.py), [CARE/GNN_Parallelization/GNN.py](../reference_care/CARE/GNN_Parallelization/GNN.py), [CARE/GNN_Parallelization/GNN_SpectrumAnalysis.py](../reference_care/CARE/GNN_Parallelization/GNN_SpectrumAnalysis.py), and baseline/second-dataset scripts.
- Appended this audit report to [docs/build_log.md](../docs/build_log.md). No project source code was written.

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Auditing `reference_care` against the paper before writing any project code reveals hardcoded paths, missing evaluation scripts, paper-vs-code discrepancies, and heavy optional dependencies (`tensorflow`, `torch_geometric`) that would waste RAM on an 8 GB i5 laptop if blindly installed.
- **Rejected alternative**: Immediately copying `reference_care/CARE/*.py` into the project and trying to run them directly, which fails due to hardcoded `D:\...` paths, blocking TkAgg plot windows, missing dataset files, and unpinned dependencies.

### 3. How the data flows, in simple English
In the reference implementation, raw historical and fault-window trace files (`.pkl` for TrainTicket, `.csv` for the real-world dataset) first pass through feature selection (`run_selecting_features.py`) to identify which profiling metrics shifted per `(source, target)` edge. Next, `AnomalyDetection_alphacomputation.py` flags abnormal invocations (`predict`) and assigns an anomaly severity (`alpha_product`). Finally, `weightedSpectrumAnalysis.py` splits traces into normal and abnormal sets, builds two weighted Service Call Graphs, groups nodes into communities, scores nodes + communities with PageRank, prioritizes traces by cluster importance/diversity/severity, and computes weighted SBFL scores (e.g., Ochiai) to rank candidate root-cause services.

### 4. The command to test it and the expected output
Verify `reference_care` is intact and unmodified:
```powershell
git -C reference_care status --short
```
Expected output: empty output with exit code `0` (meaning zero modified or untracked files inside `reference_care`).

### 5. What could break
- Running `reference_care` scripts directly on Python 3.13 (currently installed on this laptop) may fail on legacy dependencies (`tensorflow`, `torch_geometric`, `infomap`), whereas the authors' `.pyc` files show they built on Python 3.10.
- Using `ProcessPoolExecutor(max_workers=multiprocessing.cpu_count())` with heavy libraries or plotting enabled (`TkAgg`) can exhaust 8 GB RAM or hang waiting on GUI windows.

### 6. Three viva questions about this part, with answers
1. **Why does CARE build *two* Service Call Graphs (normal and abnormal) instead of only an abnormal graph?**
   SBFL formulas such as Ochiai compare how often a service is involved in failed executions ($O_{ef}, O_{nf}$) versus passed executions ($O_{ep}, O_{np}$). Computing context weights (community, node, and trace scores) on both the abnormal SCG and the normal SCG prevents popular core services that appear in all normal traffic from dominating the abnormal scores.
2. **Why did the authors' `AnomalyDetection_alphacomputation.py` produce results even though `cache = ""` disables historical lookup?**
   Because `anomaly_detection_3sigma` and `anomaly_severity_assignment` fall back to computing the mean and standard deviation from the current fault window (`empirical`) when the historical cache key is missing. However, this deviates from the paper's specification, which defines $\mu_{\text{metric}}$ and $\sigma_{\text{metric}}$ over historical normal data.
3. **Why is the heuristic community detection algorithm (`find_weighted_groups`) preferred over the GNN-based approach in CARE?**
   As reported in Section V-C and Table XIII of the paper, the heuristic algorithm achieves higher Top-1 (72% vs. 40% with Ochiai) and Top-3 (84% vs. 64%) accuracy on the real-world dataset while using less than half the memory (166 MB vs. 379.69 MB) and running over 5x faster (0.85 s vs. 4.82 s) than the GraphSAGE + Spectral Clustering approach—making it much better suited for an 8 GB RAM CPU-only machine.

---

## Task 3: CARE Stage Mapping & Abnormal-Trace Labelling Audit

### 1. What you built and which files changed
- No project code or directories were created yet; [reference_care](../reference_care) remains unmodified.
- Confirmed [AGENTS.md](../AGENTS.md) exists (29 lines, 1,457 bytes) and audited abnormal-trace labelling and CARE stage locations across all Python scripts in `reference_care/`.
- Appended this audit summary to [docs/build_log.md](../docs/build_log.md).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Checking how every script in `reference_care` defines abnormal traces before creating folders or code prevents silent baseline-comparison mismatches (e.g., comparing CARE using `predict == 1.0` against Regular SBFL using `http_status` 400–599 or MicroRank using the union of both).
- **Rejected alternative**: Assuming all scripts share one abnormal-trace definition and jumping straight into scaffolding code.

### 3. How the data flows, in simple English
Across `reference_care`, raw trace windows pass through feature selection (`stderr_criteria`) and anomaly detection (`1-sigma` over selected edge features) to produce an invocation-level `predict` column and severity `alpha_product`. Downstream RCA scripts then group invocations by `trace_id` into abnormal and normal sets—using `predict == 1.0` in CARE and TraceRCA, `http_status` 400–599 in single-root Regular SBFL, or the union of `predict == 1.0` and HTTP/`succ` failures in MicroRank.

### 4. The command to test it and the expected output
Verify `AGENTS.md` exists and `reference_care` is unchanged:
```powershell
Test-Path AGENTS.md; git -C reference_care status --short
```
Expected output: `True` followed by empty git status output (exit code `0`).

### 5. What could break
- Evaluating CARE against baselines using different abnormal-trace rules (e.g., `predict` vs. `http_status` vs. union) changes $O_{ef}, O_{ep}, O_{nf}, O_{np}$ counts and can skew comparisons if not controlled explicitly.
- Installing Python 3.11 side-by-side must avoid overwriting the system `PATH` entry for your existing Python 3.13 installation.

### 6. Three viva questions about this part, with answers
1. **Why do `Regular/SpectrumAnalysis.py` and `CARE/weightedSpectrumAnalysis.py` define abnormal traces differently on TrainTicket?**
   As stated in Paper Section IV, regular SBFL categorizes passed/failed traces using HTTP status codes (400–599) when available, whereas CARE (and regular SBFL when HTTP status is absent) uses the trace-level outcome of the multi-metric anomaly detector (`predict == 1.0`) so it can also catch latency and CPU faults that return HTTP 200.
2. **Why does `MicroRank/online_rca.py` take the union of `predict == 1.0` and `http_status` 400–599?**
   Because the authors adapted MicroRank's anomaly detector (`MicroRank/AnomalyDetection.py`) primarily for latency anomalies; taking the union with HTTP 4xx/5xx ensures request failures with normal latency are still treated as abnormal traces.
3. **Why should we keep `data/` out of Git and verify `A.zip`'s MD5 and unpacked size before extracting?**
   Trace datasets are hundreds of megabytes to gigabytes, which bloats Git history and can fill disk or exhaust 8 GB RAM if unpacked blindly. Checking MD5 confirms download integrity, and checking unpacked size ensures safe disk headroom before extraction.

---

## Task 4: Project Workspace, Python 3.11 `.venv`, Discrepancies Doc & `A.zip` Verification

### 1. What you built and which files changed
- Created approved folder structure: `configs/`, `data/raw/`, `data/processed/`, `results/` (top-level so Git tracks it), `scripts/`, `src/care_rca/`, `tests/`.
- Created [.gitignore](../.gitignore) (ignoring `data/`, `.venv/`, `reference_care/`, `*.zip`, `*.pkl`, while keeping `results/`) and [pyproject.toml](../pyproject.toml).
- Installed Python 3.11.9 side-by-side (`C:\Users\NARAYANA\AppData\Local\Programs\Python\Python311\python.exe`) without altering your Python 3.13.7 install (`D:\Program Files\python.exe`), created [.venv](../.venv), and installed lightweight CPU-only dependencies (`numpy`, `pandas`, `networkx`, `scikit-learn`, `python-louvain`, `infomap`, `pyyaml`, `psutil`, `openpyxl`, `tqdm`, `pytest`).
- Created [docs/discrepancies.md](../docs/discrepancies.md) documenting all paper-vs-code discrepancies with exact sections/equations and file/line citations (all flags left pending your decision).
- Downloaded `data/raw/A.zip` (`228,441,873` bytes) from Zenodo record `20416438`, verified its MD5 (`4714d3e26bff292af37bde33c2f37277`), and inspected its 216 files (`790.43 MB` unpacked) without extracting.

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Installing Python 3.11 side-by-side with `PrependPath=0 Include_launcher=0` gave us prebuilt wheels (`infomap 2.16.1`) without breaking your global Python 3.13.7 setup, and inspecting `A.zip` via `zipfile.ZipFile` before extracting revealed that `A/uninjection/` alone is `552.49 MB` (requiring streaming/per-edge summarization on 8 GB RAM).
- **Rejected alternative**: Using Python 3.13 for `.venv` or extracting `A.zip` blindly before checking unpacked size and MD5.

### 3. How the data flows, in simple English
Zenodo's `A.zip` archive was fetched into `data/raw/A.zip` and verified byte-for-byte via MD5 without unpacking. Inside `A.zip`, `A/uninjection/` holds 4 large normal-traffic `.pkl` files (`552.49 MB`) for Stage 1 feature selection, while `A/microservice/test/`, `A/microservice/double_roots/`, `A/API/test/`, and `A/container/test/` hold the 211 fault-window `.pkl` files (`237.94 MB` total) that feed Stages 1–4.

### 4. The command to test it and the expected output
Run from the project root:
```powershell
.\.venv\Scripts\python.exe -c "import sys, hashlib, zipfile, numpy, pandas, networkx, sklearn, community, infomap, yaml, psutil, openpyxl, tqdm, pytest; h=hashlib.md5(open('data/raw/A.zip','rb').read()).hexdigest(); z=zipfile.ZipFile('data/raw/A.zip'); print('venv:', sys.version.split()[0], 'md5:', h, 'files:', len([i for i in z.infolist() if not i.is_dir()]))"; python --version
```
Expected output: `venv: 3.11.9 md5: 4714d3e26bff292af37bde33c2f37277 files: 216` and `Python 3.13.7`.

### 5. What could break
- Reading all `552.49 MB` of `A/uninjection/*.pkl` into a single Pandas DataFrame (as `reference_care/CARE/run_selecting_features.py` does) could exceed 8 GB RAM when we start Stage 1; we will need to stream/aggregate per `(source, target)` edge.
- Leaving `A.zip` unextracted until approved means internal `.pkl` dictionary keys/column names remain unconfirmed until the extraction/inspection step.

### 6. Three viva questions about this part, with answers
1. **Why did we keep `results/` tracked by Git while adding `data/` and `reference_care/` to `.gitignore`?**
   Raw and intermediate trace datasets (`data/`) are large binary `.pkl` archives (~790 MB unpacked) that would bloat Git history, and `reference_care/` is an external clone. By contrast, `results/` holds small metric tables and experiment summaries that document reproducibility in version control.
2. **Why is verifying the MD5 checksum before extracting a dataset archive important in scientific/ML pipelines?**
   A truncated or corrupted download can silently break pickle deserialization or alter trace counts. Checking the MD5 against Zenodo's published checksum (`4714d3e26bff292af37bde33c2f37277`) proves bit-exact integrity before spending disk space or compute.
3. **Why did we inspect `A/uninjection/` file sizes before writing the Stage 1 loader?**
   `A/uninjection/3.pkl` (252.90 MB) and `4.pkl` (266.72 MB) total 552.49 MB on disk and expand much larger as Python dicts and Pandas DataFrames. Knowing this upfront lets us design a streaming/chunked historical stats builder that fits comfortably in 8 GB RAM.

---

## Task 5: Verification Check Outputs (`.venv`, `A.zip`, Discrepancies & Stage Inputs)

### 1. What you built and which files changed
- No code or dataset extraction was performed; ran verification checks and updated [docs/build_log.md](../docs/build_log.md).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Running `pip check` and importing every core package in `.venv` after the earlier failed sandboxed/background attempts confirms a healthy Python 3.11.9 environment, while inspecting `A.zip` via Python `zipfile` confirms exact MD5 and unpacked footprint (`790.43 MB`) without extracting.
- **Rejected alternative**: Extracting `A.zip` first and debugging missing packages or corrupted pickles afterward.

### 3. How the data flows, in simple English
`data/raw/A.zip` remains compressed on disk. When Stage 1 (`run_selecting_features.py`) runs later, it reads `A/uninjection/{1..4}.pkl` as historical normal traffic and `A/*/test/*.pkl` as fault windows to emit per-edge feature lists; Stage 2 (`AnomalyDetection_alphacomputation.py`) reads the fault `.pkl` files and selected features to output annotated DataFrames (`predict`, `alpha_product`); Stages 3–4 (`weightedSpectrumAnalysis.py` and variants) read those annotated DataFrames to construct SCGs and rank root causes.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pip check; .\.venv\Scripts\python.exe -c "import sys, numpy, pandas, networkx, sklearn, community, infomap, yaml, psutil, openpyxl, tqdm, pytest; print('python:', sys.version.split()[0]); print('numpy:', numpy.__version__, 'pandas:', pandas.__version__, 'networkx:', networkx.__version__, 'sklearn:', sklearn.__version__, 'infomap:', infomap.__version__)"
```
Observed output:
```text
No broken requirements found.
python: 3.11.9
numpy: 2.1.3 pandas: 2.2.3 networkx: 3.4.2 sklearn: 1.6.1 infomap: 2.16.1
```

### 5. What could break
- Notice `A/microservice/test/` contains 176 files, which appear to include the 11 double-root files (`*+*_*.pkl`) also present in `A/microservice/double_roots/` (216 total files = `1 + 4 + 14 + 10 + 11 + 176`), so single-root vs. double-root evaluation scripts must filter out `+*` files when evaluating single-root scenarios (`176 - 11 = 165` microservice + `14` API + `10` container = `189` single-root files, matching the paper's `188` evaluated + `1` excluded).
- Inside `.pkl` files, exact dictionary keys and `A/readme.md` text remain `unknown` until extraction.

### 6. Three viva questions about this part, with answers
1. **Why did `pip check` matter after installing `care-rca` in `.venv`?**
   Earlier installation attempts hit sandbox network blocks (`exit code 1`). Running `pip check` verifies that all installed distributions in `.venv` have mutually compatible dependency versions with zero missing or conflicting requirements.
2. **Why does `A/microservice/test/` contain 176 `.pkl` files while the paper mentions 199 evaluated scenarios (including 11 double-root)?**
   Because `176` microservice files + `14` API files + `10` container files = `200` total fault scenarios, and the `11` double-root files (`svc1+svc2_*.pkl`) appear inside both `A/microservice/test/` and `A/microservice/double_roots/`. One container scenario is excluded in the paper (leaving 199).
3. **Why did `Stage 2` (`AnomalyDetection_alphacomputation.py`) have a path mismatch with `Stage 1` (`run_selecting_features.py`) in `reference_care`?**
   Stage 1 writes `*_features.txt` to `D:\features`, whereas Stage 2 reads from `D:\features2` and Stage 3 reads from `D:\NewLabeld_alpha_final` (instead of Stage 2's `D:\f2_NewLabeld_alpha`). The authors manually moved/renamed folders between stages on their machine, which is why our clean pipeline will pass explicit paths via config.

---

## Task 6: Streaming TraceRCA TrainTicket Data Loader & Safety Audit

### 1. What you built and which files changed
- Extracted `data/raw/A.zip` into `data/raw/A/` (folder-only support, no zip streaming) and audited all `215` `.pkl` files with `pickletools.genops` (`Globals: []`, `Construct opcodes: []`).
- Created [src/care_rca/__init__.py](../src/care_rca/__init__.py) and [src/care_rca/data_loader.py](../src/care_rca/data_loader.py) with `FaultCaseSummary`, `LoadedFaultCase`, `parse_root_causes`, `discover_fault_cases`, `load_fault_case`, and `iter_fault_cases`.
- Created [scripts/inspect_dataset.py](../scripts/inspect_dataset.py) to print per-case summaries and report Windows peak process working set (`peak_wset`) via `psutil`.
- Created [tests/test_data_loader.py](../tests/test_data_loader.py) using tiny hand-made synthetic trace examples.

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Streaming one `.pkl` fault case at a time with `del loaded_case` + `gc.collect()` keeps peak process memory at `107.39 MB` across all 200 fault scenarios (`8 GB RAM` friendly). Keeping `dataset_label` strictly named `dataset_label` prevents accidentally leaking ground-truth trace labels into CARE's unsupervised anomaly detector (`detector_label` / `predict`).
- **Rejected alternative**: Preloading all 200 fault files (and `uninjection/*.pkl`) into a single concatenated Pandas DataFrame like `reference_care` scripts do, which multiplies memory footprint and risks OOM on an 8 GB laptop.

### 3. How the data flows, in simple English
`discover_fault_cases()` scans `data/raw/A/{microservice/test, microservice/double_roots, API/test, container/test}` and skips the 11 `*+*` duplicate files inside `microservice/test/`. For each file, `iter_fault_cases()` calls `load_fault_case()`, which unpickles one trace list, detects whether the file has 9 metrics (microservice) or 2 metrics (API/container), flattens each trace's `s_t` spans into rows with numeric `http_status` and `dataset_label`, builds a `FaultCaseSummary`, yields the case, and releases it before loading the next file.

### 4. The command to test it and the expected output
Run unit tests and full dataset inspection from the project root:
```powershell
.\.venv\Scripts\python.exe -m pytest -v tests/test_data_loader.py
.\.venv\Scripts\python.exe scripts/inspect_dataset.py
```
Observed output:
- `pytest`: `4 passed in 1.42s`
- `inspect_dataset.py`: printed summaries for all `200` fault cases (`Total fault cases processed: 200`) and `Peak process memory (peak_wset): 107.39 MB` (with `basic_abort_1011` verified side-by-side against raw pickle counts: `196` traces, `21` abnormal, `9` services, `9` metrics).

### 5. What could break
- `data/raw/A/container/test/user_delay_0430.pkl` has `abnormal_traces=0` (`traces=62`, `services=27`), which matches the paper's note that one container scenario lacks labelled abnormal traces; downstream SCG/SBFL stages must handle empty abnormal sets cleanly without crashing.
- If a future dataset omits `label` or stores mismatched list lengths between `s_t` and a metric key, `_extract_invocation_rows` fills missing metric values with `None`/`NaN` rather than failing silently.

### 6. Three viva questions about this part, with answers
1. **Why did we audit all 215 `.pkl` files with `pickletools.genops` before unpickling the dataset?**
   Python's `pickle` format can execute arbitrary code via `GLOBAL`, `STACK_GLOBAL`, `REDUCE`, or `BUILD` opcodes. Scanning with `pickletools.genops` without executing `pickle.load` proved all 215 `.pkl` files contain zero globals or object constructors (`Globals: []`, `Construct opcodes: []`).
2. **Why must `dataset_label` stay strictly separate from CARE's `detector_label`?**
   CARE is an unsupervised root-cause analysis method: in production, ground-truth `dataset_label` does not exist. Using `dataset_label` inside the RCA pipeline would cause data leakage and artificially inflate accuracy instead of evaluating CARE's real anomaly-detector-driven pipeline.
3. **Why did `inspect_dataset.py` stay at `107.39 MB` peak working set across 200 files?**
   Because `iter_fault_cases()` yields one `LoadedFaultCase` at a time, deletes the reference after summarizing, and triggers `gc.collect()` before opening the next `.pkl`, so peak RAM depends on the largest single 5-minute window rather than the sum of all 200 windows.

---

## Task 7: Git Initialization, Pre-Push Audit & GitHub Push Attempt

### 1. What you built and which files changed
- Updated [.gitignore](../.gitignore) to also exclude `.env`, `.env.*`, and `*.pdf` alongside `data/`, `.venv/`, `reference_care/`, `*.zip`, `*.pkl`, `__pycache__/`, `*.egg-info/`, and `.pytest_cache/`.
- Initialized Git (`git init`), set branch to `main`, verified Git identity (`Hitesh-kumar06 <hiteshkumarchalla19@gmail.com>`), staged the 9 project files, ran `pytest`, committed `"Parts 1-2: setup and data loader"` (`4779dcb`), and added remote `origin` (`https://github.com/Hitesh-kumar06/Soft-CARE-.git`).
- Attempted `git push -u origin main`; stopped immediately when GitHub rejected the push (`fetch first`). Updated [docs/build_log.md](../docs/build_log.md) after the rejected push.

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Auditing every staged file for size (`<= 10 MB`), ignored folders, and secrets before committing ensures datasets (`data/raw/A.zip`, `790 MB` extracted `.pkl`s), `.venv/`, and `reference_care/` never enter Git history. Stopping on `[rejected] main -> main (fetch first)` protects any existing remote files from being overwritten.
- **Rejected alternative**: Using `git push --force`, which would permanently erase commit `8a7697f9d2cf926d056d2fe37f6232d090f6fc29` on `origin/main`.

### 3. How the data flows, in simple English
`.gitignore` filters out `data/`, `.venv/`, `reference_care/`, `.env`, `*.pkl`, `*.zip`, and `*.pdf` before `git add .` stages the 9 source, test, config, and documentation files (`46 B` to `25,135 B`). After `pytest` passes (`4 passed`), `git commit` records snapshot `4779dcb` locally on `main`, and `git push` checks `origin/main`, halting safely because `origin/main` already holds commit `8a7697f9d2cf926d056d2fe37f6232d090f6fc29`.

### 4. The command to test it and the expected output
Run staged-file audit and tests locally:
```powershell
git diff --cached --name-only; .\.venv\Scripts\python.exe -m pytest -v
```
Observed test output before commit: `4 passed in 5.19s`. Observed push output: `! [rejected] main -> main (fetch first)`.

### 5. What could break
- Because `origin/main` already has commit `8a7697f9d2cf926d056d2fe37f6232d090f6fc29`, pulling/rebasing with `--allow-unrelated-histories` may create a merge conflict if the remote also created a `.gitignore` or `README.md`.
- After appending this Task 7 entry, `docs/build_log.md` has one unstaged local modification relative to commit `4779dcb`.

### 6. Three viva questions about this part, with answers
1. **Why is `--force` pushing dangerous when Git rejects a push with `(fetch first)`?**
   `fetch first` means the remote branch contains commits absent locally. Force pushing overwrites the remote branch pointer and can permanently discard collaborators' work or initial repository setup files.
2. **Why must ignored files like `.pkl`, `.zip`, `.pdf`, and `.env` be checked *after* `git add` before committing?**
   If a file was tracked earlier or missed by a pattern typo, `.gitignore` does not stop it from entering the commit object; once committed, large binaries or secrets stay in `.git` history even after deletion.
3. **Why did `git push` need `-c http.sslBackend=openssl` on this Windows machine?**
   Git's default `schannel` backend failed certificate chain validation (`SEC_E_UNTRUSTED_ROOT`), whereas Git's OpenSSL backend validates against its bundled CA certificates without disabling TLS verification.

---

## Task 8: Merge Remote `origin/main` & Push `Parts 1-2` to GitHub

### 1. What you built and which files changed
- Committed the pending [docs/build_log.md](../docs/build_log.md) update (`3cff330`).
- Pulled and merged `origin/main` (`8a7697f`) with `--no-rebase --allow-unrelated-histories --no-edit`, bringing in [README.md](../README.md) (`1` line) cleanly with zero conflicts (`9aca794`).
- Re-ran `pytest`, pushed `main` to `https://github.com/Hitesh-kumar06/Soft-CARE-.git` without force pushing or disabling SSL verification, and confirmed `main` and `origin/main` match at `9aca794bc78bfe1fcfdcb9353b4cfe76b3a1490b`.
- Appended this Task 8 report to [docs/build_log.md](../docs/build_log.md).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Using `--no-rebase --allow-unrelated-histories` preserves both the initial GitHub `README.md` commit (`8a7697f`) and our local history (`4779dcb`, `3cff330`) in a single clean merge commit (`9aca794`).
- **Rejected alternative**: Force pushing (`git push --force`), which would have overwritten `8a7697f` and lost the remote `README.md`.

### 3. How the data flows, in simple English
Pending `docs/build_log.md` was committed locally (`3cff330`), then `git pull` fetched `origin/main` (`8a7697f`) and created merge commit `9aca794` adding `README.md`. After `pytest` passed (`4 passed`), `git push -u origin main` fast-forwarded `origin/main` from `8a7697f` to `9aca794`, synchronizing both branches on commit `9aca794bc78bfe1fcfdcb9353b4cfe76b3a1490b`.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v; git rev-parse main; git rev-parse origin/main
```
Observed outputs:
- `pytest -v`: `4 passed in 2.29s`
- `git rev-parse main`: `9aca794bc78bfe1fcfdcb9353b4cfe76b3a1490b`
- `git rev-parse origin/main`: `9aca794bc78bfe1fcfdcb9353b4cfe76b3a1490b`

### 5. What could break
- Appending this Task 8 log entry leaves `docs/build_log.md` with one local uncommitted change relative to `9aca794` until the next commit.
- Future `git push` / `git pull` calls on this machine should continue using `-c http.sslBackend=openssl` (or setting local `git config http.sslBackend openssl`) so Windows `schannel` does not hit `SEC_E_UNTRUSTED_ROOT`.

### 6. Three viva questions about this part, with answers
1. **Why was `--allow-unrelated-histories` required when pulling `origin/main`?**
   Our local repository started with its own root commit (`4779dcb`) while GitHub's repository started with an independent root commit (`8a7697f`). Because they shared no common ancestor, Git requires `--allow-unrelated-histories` before creating a merge commit linking both trees.
2. **Why did we use `--no-rebase` for this merge?**
   With `--no-rebase`, Git creates a single merge commit (`9aca794`) that leaves our earlier commit hashes (`4779dcb`, `3cff330`) intact rather than rewriting local commits onto `8a7697f`.
3. **Why is verifying `git rev-parse main` equals `git rev-parse origin/main` a reliable synchronization check?**
   Comparing full 40-character SHA-1 commit hashes proves that both the local `main` branch and the remote-tracking `origin/main` branch point to the exact same commit object (`9aca794bc78bfe1fcfdcb9353b4cfe76b3a1490b`).

---

## Task 9 (Part 3): Plain SBFL (Ochiai) Baseline

### 1. What you built and which files changed
- Created [src/care_rca/sbfl.py](../src/care_rca/sbfl.py) implementing Section II spectrum counts (`Oef, Onf, Oep, Onp`), Ochiai scoring, and `1e-12`-tolerant ranking under both `worst_case_rank` (headline) and `dense_rank` (matching `reference_care/Regular/SpectrumAnalysis.py`), plus `tied_service_count`.
- Created [src/care_rca/evaluation.py](../src/care_rca/evaluation.py) to evaluate single-root (`Recall@1/@3/@5`, `MAR`) and double-root (`at_least_one_found` R@K, `both_found` FR@2/3/5, and double-root `MAR`) separately while keeping missing root causes (`user_delay_0430`) unranked (`None`).
- Created [scripts/run_sbfl_baseline.py](../scripts/run_sbfl_baseline.py) and generated [results/plain_sbfl_ochiai_dataset_label.json](../results/plain_sbfl_ochiai_dataset_label.json) (`1.62 MB`).
- Created [tests/test_sbfl_baseline.py](../tests/test_sbfl_baseline.py) covering the 4-trace hand-worked example, `1e-12` tie boundary, zero-abnormal-trace case, double-root metrics, and label-input decoupling.
- Updated [docs/build_log.md](../docs/build_log.md).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Passing `abnormal_trace_ids` as an explicit argument into `compute_trace_spectrum()` decouples SBFL from `dataset_label` so later parts can swap in CARE's detector or HTTP-status labels without modifying `sbfl.py`. Reporting both `worst_case_rank` and `dense_rank` prevents tied top scores from hiding false ties while still enabling apples-to-apples comparison with `reference_care/Regular/SpectrumAnalysis.py`.
- **Rejected alternative**: Using only `dense_rank` (`1, 1, 2`) or hardcoding `dataset_label == 1` inside `sbfl.py`, which would inflate Recall@K on tied services and couple SBFL to ground-truth labels.

### 3. How the data flows, in simple English
For each fault `.pkl` yielded by `iter_fault_cases()`, `run_sbfl_baseline.py` extracts `trace_id`s with `dataset_label == 1` and passes them into `compute_trace_spectrum()`. That function maps each trace to its covered services (`source` and `target`) in one pass and counts `Oef, Onf, Oep, Onp`. `rank_services()` scores each service via Ochiai, groups ties within `1e-12`, and assigns `worst_case_rank` and `dense_rank`. Finally, `evaluate_case()` and `summarize_evaluations()` separate single-root and double-root metrics and write every case's full ranking to JSON.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/run_sbfl_baseline.py
```
Observed outputs:
- `pytest -v`: `10 passed in 1.50s`
- `run_sbfl_baseline.py`:
  - Unranked / missing-root-cause case: `['user_delay_0430']`
  - Single-root worst-case (`all n=189`): `R@1=0.8730, R@3=0.9524, R@5=0.9788`
  - Single-root worst-case (`observable n=188`): `R@1=0.8777, R@3=0.9574, R@5=0.9840, MAR=1.3245`
  - Single-root dense (`observable n=188`): `R@1=0.9521, R@3=0.9894, R@5=0.9894, MAR=1.1330`
  - Double-root worst-case (`n=11`): `R@1=0.9091, R@3=1.0000, R@5=1.0000`, `FR@2=0.5455, FR@3=0.7273, FR@5=0.9091`, `MAR=2.1364`
  - Double-root dense (`n=11`): `R@1=1.0000, R@3=1.0000, R@5=1.0000`, `FR@2=0.5455, FR@3=0.8182, FR@5=1.0000`, `MAR=1.8636`
  - `Peak process memory (peak_wset): 112.96 MB`

### 5. What could break
- Because this baseline feeds `dataset_label` (`assumes_perfect_anomaly_detection=True`) rather than HTTP `400..599` or CARE's 1-sigma detector, scores are higher than real-world noisy detector runs.
- `user_delay_0430` has `0` abnormal traces and omits `user` from all 62 traces, so downstream methods must continue handling `abnormal_trace_count == 0` and `rank is None` cleanly.

### 6. Three viva questions about this part, with answers
1. **Why does worst-case ranking give a stricter evaluation than the authors' dense ranking (`1, 1, 2`)?**
   When $k$ services tie at the top Ochiai score (e.g., `k=3`), dense ranking assigns rank `1` to all $k$ services, counting a hit at `Recall@1` even if the engineer has to inspect up to $k$ candidates. Worst-case ranking assigns rank $k$ to all tied services, reflecting the worst-case inspection effort before finding the root cause.
2. **Why did `user_delay_0430` fail localization even with ground-truth `dataset_label`?**
   In `user_delay_0430.pkl`, `abnormal_traces = 0` and `user` never appears as `source` or `target` in any of the 62 traces. Spectrum-based fault localization can only rank services that appear in observed traces (just like SBFL cannot localize unexecuted code).
3. **Why does this baseline separate `compute_trace_spectrum(..., abnormal_trace_ids)` from `dataset_label`?**
   So `sbfl.py` has zero knowledge of ground truth. Today `run_sbfl_baseline.py` supplies `dataset_label == 1` (`assumes_perfect_anomaly_detection=True`), and in the next parts we can pass `http_status` errors or CARE's unsupervised `detector_label` into the exact same function.

---

## Task 10 (Part 4): CARE Stage 1 — Feature Selection, Detection, Severity & Weighted SCGs

### 1. What you built and which files changed
- Updated [docs/discrepancies.md](../docs/discrepancies.md) with settled Part 4 flags (`baseline_mode`, `normal_edge_weight_mode`), unified `std` floor (`max(std, 0.01 * abs(mean) + 0.01)`), and Section 9 (Paper Eq. (3) normal-graph frequency weights vs. `generate_graph`).
- Created [src/care_rca/history_cache.py](../src/care_rca/history_cache.py) to stream `data/raw/A/uninjection/{1..4}.pkl` one file at a time (2-pass Welford + MAD) into layout-matched JSON caches (`data/processed/history_stats_2metric.json` and `history_stats_9metric.json`).
- Created [src/care_rca/feature_selection.py](../src/care_rca/feature_selection.py) implementing Eq. (2) (`th1 = 0.1`) and tracking edges absent from history.
- Created [src/care_rca/anomaly_detection.py](../src/care_rca/anomaly_detection.py) implementing `th2 = 1.0` detection, Algorithm 1 severity `alpha_I`, trace-level `trace_detector_label` (`1` if any invocation in the trace is flagged), `baseline_mode` (`"historical"` default vs. `"empirical"`), and finite-alpha verification.
- Created [src/care_rca/call_graph.py](../src/care_rca/call_graph.py) building directed `abnormal_scg` and `normal_scg` partitioned strictly by `trace_detector_label` (`normal_edge_weight_mode="frequency"` default per Paper Eq. (3) / pp. 5–6, vs. `"sum_alpha"`).
- Created [scripts/run_care_stage1.py](../scripts/run_care_stage1.py), [tests/test_care_stage1.py](../tests/test_care_stage1.py), and [results/care_stage1_summary.json](../results/care_stage1_summary.json) (`264,693 B`).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Two-pass streaming per layout keeps `peak_wset` at `1,459.68 MB` (well under 8 GB RAM) while producing exact population `mean`, `std`, and `alpha_reference`. Using `max(std, 0.01 * abs(mean) + 0.01)` consistently across selection, detection, and severity prevents zero-variance metrics (`http_status = 200.0`) from exploding to `3e12` or `inf` while still detecting small-scale CPU/memory shifts.
- **Rejected alternative**: Using the authors' `1e-10` severity floor with `0.1` detection floor, or concatenating `uninjection/3.pkl` + `4.pkl` in RAM.

### 3. How the data flows, in simple English
`load_or_build_all_history_caches()` streams `uninjection/{1,2}.pkl` into the `2metric` cache and `uninjection/{3,4}.pkl` into the `9metric` cache. For each fault case yielded by `iter_fault_cases()`, `select_affected_metrics()` picks shifted metrics per edge (`Eq. 2`), `detect_and_score_invocations()` scores each invocation under `"historical"` (with empirical fallback on missing edges) or `"empirical"` mode, marks a trace abnormal if any of its invocations exceeds `th2 = 1.0`, and `build_service_call_graphs()` constructs `abnormal_scg` and `normal_scg`. Afterward, `trace_detector_label` is evaluated against `dataset_label`.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/run_care_stage1.py
```
Observed outputs:
- `pytest -v`: `16 passed in 3.37s`
- `run_care_stage1.py` (`historical` overall, `200` cases / `1,334,893` invocations): `P=0.1209, R=0.9681, F1=0.2150`, `flagged=0.7947`, `true_abn=0.0993`, `fallback=0.0907%`, `missing_edges=10`, `max_alpha=6243255500.0175`, `median_alpha=2.0147`.
- `run_care_stage1.py` (`empirical` overall): `P=0.1470, R=0.6301, F1=0.2384`, `flagged=0.4254`, `true_abn=0.0993`, `fallback=0.0000%`, `max_alpha=632.6519`, `median_alpha=1.0000`.
- `Peak process memory (peak_wset): 1459.68 MB`; max per-set fallback `1.2548%` (`container`), well below `10%`.

### 5. What could break
- Because `uninjection/{3,4}.pkl` were collected under different background network/CPU load than several fault windows (e.g., `basic_abort_1011`), `"historical"` mode flags `80.73%` of microservice traces (`196/196` in `basic_abort_1011`, leaving an empty `normal_scg` on that case) and reaches `max_alpha = 6.24e9` across multi-metric products. Downstream Stage 2–4 modules must handle empty `normal_scg` or large weight ratios cleanly, and we will be able to compare Stage 4 RCA accuracy under both `"historical"` and `"empirical"` modes.
- 10 edges in `API/test` & `container/test` lack historical observations in `uninjection/{1,2}.pkl` and relied on the empirical fallback (`0.1525%` in `api`, `1.2548%` in `container`).

### 6. Three viva questions about this part, with answers
1. **Why did `"historical"` mode flag `80.73%` of microservice traces while `"empirical"` mode flagged `43.31%`?**
   Background metrics such as `net_send_rate` and `net_receive_rate` shifted globally between the `uninjection/{3,4}.pkl` baseline period and fault-injection runs (`basic_abort_1011`: `71.3k` historical vs `5.7k` empirical). Comparing fault invocations to historical `(mean, std)` flags that global workload shift, whereas Paper p. 3 notes using sliding-window `(mean, std)` for the `> th2` detection check.
2. **Why did we replace the authors' `1e-10` severity `std` floor with `max(std, 0.01 * abs(mean) + 0.01)`?**
   When `http_status` is always `200.0` in history (`std = 0`), a `500.0` error divided by `1e-10` yields `3e12` for a single metric and risks `inf` when multiplied across metrics in Algorithm 1. The scale-aware `1%` floor keeps `http_status` bounded (`~149.25`) while staying sensitive on small-scale metrics like `mem_use_percent`.
3. **How do invocation-level flags become a trace-level `trace_detector_label`, and how does that affect `normal_scg`?**
   A trace is marked `trace_detector_label = 1` if at least one of its invocations exceeds `th2 = 1.0` on any selected metric. Every invocation in an abnormal trace—even normal hops inside it—goes into `abnormal_scg` with its `anomaly_severity` weight, while normal traces populate `normal_scg` weighted by invocation frequency (`1.0` per invocation) per Paper pp. 5–6.

---

## Task 11: CARE Stage 1 Diagnostics (Per-Metric False Positives, Drift, `latency+http_status`, and `authors_code`)

### 1. What you built and which files changed
- Updated [docs/discrepancies.md](../docs/discrepancies.md) (Section 3) to explicitly label `std_floor_mode="project_unified"` (`max(std, 0.01 * abs(mean) + 0.01)`) as our own project choice (neither the paper nor the authors' code) and document `std_floor_mode="authors_code"`.
- Updated [src/care_rca/anomaly_detection.py](../src/care_rca/anomaly_detection.py) to add `std_floor_mode: Literal["project_unified", "authors_code"] = "project_unified"` (keeping all existing defaults unchanged).
- Added `test_authors_code_std_floor_mode_uses_0_1_detection_and_1e_10_severity` to [tests/test_care_stage1.py](../tests/test_care_stage1.py).
- Created [scripts/diagnose_stage1.py](../scripts/diagnose_stage1.py) and generated [results/care_stage1_diagnostics.json](../results/care_stage1_diagnostics.json).
- Appended this report to [docs/build_log.md](../docs/build_log.md).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Isolating each of the 9 metrics on microservice cases and measuring global metric means in `3.pkl`, `4.pkl`, and fault normal traces tests the drift hypothesis directly without tuning any thresholds against `dataset_label`. Keeping all defaults unchanged preserves reproducibility of Part 4.
- **Rejected alternative**: Tuning `th1` or `th2` against `dataset_label`, or jumping straight into Stage 2 while 33/200 cases had empty `normal_scg` under `hist_9metric_default`.

### 3. How the data flows, in simple English
`diagnose_stage1.py` loads the cached `2metric` and `9metric` historical stats, then runs three diagnostics: (1) evaluates each of the 9 metrics individually on the 165 microservice cases to measure selection frequency and normal-trace false positives; (2) compares 5 full configurations (`hist_9metric_default`, `emp_9metric_unified`, `authors_code`, `hist_latency_http_only`, `emp_latency_http_only`) across all 200 cases, counting empty normal graphs; and (3) streams `uninjection/3.pkl`, `uninjection/4.pkl`, and fault `dataset_label == 0` invocations to compare global metric means.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/diagnose_stage1.py
```
Observed outputs:
- `pytest -v`: `17 passed in 2.67s`
- `diagnose_stage1.py`:
  - `hist_9metric_default`: `P=0.1209, R=0.9681, F1=0.2150, flagged=0.7947, empty_norm=33/200 (32 microservice, 1 double_roots)`
  - `emp_9metric_unified`: `P=0.1470, R=0.6301, F1=0.2384, flagged=0.4254, empty_norm=0/200`
  - `authors_code` (`empirical` + `0.1` / `1e-10`): `P=0.1363, R=0.7143, F1=0.2289, flagged=0.5202, empty_norm=0/200, max_alpha=2.243e+04`
  - `hist_latency_http_only`: `P=0.5185, R=0.8990, F1=0.6577, flagged=0.1721, empty_norm=0/200`
  - `emp_latency_http_only`: `P=0.3863, R=0.4048, F1=0.3954, flagged=0.1040, empty_norm=0/200`
  - `Peak process memory (peak_wset): 1464.71 MB`

### 5. What could break
- Because `mem_use_amount` (`52.73%` normal-trace flag share), `mem_use_percent` (`39.90%`), `net_receive_rate` (`36.70%`), `cpu_use` (`35.38%`), and `net_send_rate` (`35.01%`) drift across collection periods (`mem_use_amount`: `9.47e8` in `3.pkl` → `9.261e8` in `4.pkl` → `9.183e8` in fault normal traces; `latency`: `3.737e4` in `3.pkl` vs `1.186e6` in `4.pkl`), `hist_9metric_default` produces `33/200` empty normal graphs (`normal_scg` has `0` edges), which would make Stage 2 normal-SCG PageRank/SBFL degenerate on those 33 cases.

### 6. Three viva questions about this part, with answers
1. **Which metrics caused the high false-positive rate in `hist_9metric_default`, and how did the diagnostic prove it?**
   `mem_use_amount` (flagging `52.73%` of normal traces on its own), `mem_use_percent` (`39.90%`), `net_receive_rate` (`36.70%`), `cpu_use` (`35.38%`), and `net_send_rate` (`35.01%`). Restricting historical detection to `latency + http_status` dropped flagged traces from `79.47%` to `17.21%`, raised F1 from `0.2150` to `0.6577`, and reduced empty normal graphs from `33/200` to `0/200`.
2. **Why do `mem_use_amount` and `mem_use_percent` drop from `52.73%`/`39.90%` false positives in historical mode to `0.04%`/`0.11%` in empirical mode?**
   Container memory footprint shifts gradually across runs (`947 MB` in `3.pkl` → `926 MB` in `4.pkl` → `918 MB` in fault windows) while staying very stable within a single 5-minute window. Thus memory looks tightly constant inside one window (empirical) yet shifted relative to older `uninjection` runs (historical).
3. **Why did `3.pkl` and `4.pkl` differ so sharply on `latency` (`3.74e4` vs. `1.19e6`) and `file_read_rate` (`16.29` vs. `1.064`)?**
   The two large `uninjection` files themselves come from different normal-operation runs with different workload mixes/tail latencies, meaning even historical normal data is non-stationary across sessions.

---

## Task 12: Named Configuration Presets (`authors` & `paper`)

### 1. What you built and which files changed
- Created [configs/profiles.yaml](../configs/profiles.yaml) and [src/care_rca/config.py](../src/care_rca/config.py) defining `authors` (main reproduction profile: `empirical` + `authors_code` floors `0.1`/`1e-10` + `sum_alpha`), `paper` (`historical` + `project_unified` floor [paper specifies no floor] + `frequency`), and `diagnostic_lat_http` (labelled diagnostic only).
- Updated [docs/discrepancies.md](../docs/discrepancies.md) (Section 10) recording the profile definitions and why `authors` was chosen as the main reproduction profile.
- Updated [scripts/run_care_stage1.py](../scripts/run_care_stage1.py) to load `authors` and `paper` via `get_profile()`, refreshing [results/care_stage1_summary.json](../results/care_stage1_summary.json).
- Created [tests/test_config.py](../tests/test_config.py) and appended this report to [docs/build_log.md](../docs/build_log.md).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Stage 1 diagnostics showed `paper` (`historical` 9-metric) flags `79.47%` of traces and creates `33/200` empty normal graphs due to cross-run drift in memory/CPU/network metrics, whereas `authors` reproduces `reference_care` with `0/200` empty normal graphs. Keeping `diagnostic_lat_http` separate preserves transparency without altering either main profile.
- **Rejected alternative**: Tuning thresholds or silently dropping 7 metrics inside `paper` or `authors`.

### 3. How the data flows, in simple English
`get_profile()` reads `configs/profiles.yaml` into an immutable `CareStage1Profile` dataclass. `run_care_stage1.py` runs Stage 1 once with `authors` (`empirical`, `authors_code`, `sum_alpha`) and once with `paper` (`historical`, `project_unified`, `frequency`), writing both summaries to `results/care_stage1_summary.json`.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/run_care_stage1.py
```
Observed outputs:
- `pytest -v`: `21 passed in 1.67s`
- `run_care_stage1.py`: `authors` (`overall: P=0.1363, R=0.7143, F1=0.2289, flagged=0.5202`), `paper` (`overall: P=0.1209, R=0.9681, F1=0.2150, flagged=0.7947`), `Peak process memory (peak_wset): 132.13 MB`.

### 5. What could break
- If `configs/profiles.yaml` and `BUILTIN_PROFILES` in `config.py` diverge, `test_yaml_profiles_match_builtin_presets` catches the mismatch immediately.
- Running `authors` with `std_floor_mode="authors_code"` keeps `1e-10` severity floor (`max_alpha = 22429.31` on `A/`); on unseen datasets with multiple zero-std shifted metrics, `1e-10` could still produce very large edge weights.

### 6. Three viva questions about this part, with answers
1. **Why did we select `authors` instead of `paper` as the main reproduction profile?**
   Diagnostics proved that `paper`'s historical 9-metric baseline produces `33/200` empty normal graphs (`normal_scg` has 0 edges) due to cross-run drift in `mem_use_amount` and `mem_use_percent`, whereas `authors` matches `reference_care` with `0/200` empty normal graphs.
2. **Why is `lat+http only` kept as a separate labelled diagnostic rather than replacing `paper` or `authors`?**
   Changing the feature set alters the paper's multi-metric formulation (`9` metrics on TrainTicket). Keeping it as `diagnostic_lat_http` makes the drift analysis reproducible while keeping `authors` and `paper` faithful.
3. **Why does `paper` use `project_unified` for its `std` floor?**
   Because the paper's equations do not specify a numerical floor when $\sigma_{\text{metric}} = 0$ (such as constant `http_status = 200`), so `project_unified` (`max(std, 0.01 * abs(mean) + 0.01)`) is an explicit, documented engineering choice rather than an unstated paper rule.

---

## Task 13 (Part 4 Stage 2): Heuristic Community Detection & Eq. (4) PageRank

### 1. What you built and which files changed
- Updated [configs/profiles.yaml](../configs/profiles.yaml), [src/care_rca/config.py](../src/care_rca/config.py), and [tests/test_config.py](../tests/test_config.py) with Stage 2 parameters (`community_heuristic_traversal`, `community_heuristic_sort`, `community_weight_threshold=1.0`, `pagerank_alpha=0.85`, `node_score_weight=0.2`, `community_score_weight=0.8`).
- Updated [docs/discrepancies.md](../docs/discrepancies.md) (Sections 1 & 2) with exact quotes and page numbers confirming: (a) the heuristic algorithm (`Algorithm 2`, Section III-C1-IV p. 7 & Section V-C p. 15) is the community method used for CARE's main results; (b) sort order uses descending (`highest weight first`) to resolve Algorithm 2 line 2 vs. p. 7 prose contradiction; and (c) Section III-C2 p. 7 does not state community supergraph directionality, so both `authors` and `paper` keep `community_graph` undirected (`nx.Graph()`).
- Created [src/care_rca/community_detection.py](../src/care_rca/community_detection.py) (`detect_communities_heuristic`) and [src/care_rca/node_ranking.py](../src/care_rca/node_ranking.py) (`build_community_supergraph`, `rank_nodes_with_communities`), with explicit `is_empty=True` / `empty_reason="empty_graph"` handling (no crashes, no silent skips).
- Created [tests/test_care_stage2.py](../tests/test_care_stage2.py) testing the hand-worked graph (`authors` vs. `paper`), tied outgoing weights under both insertion orders, empty/isolated graphs, and AST-extracted upstream comparison against `find_weighted_groups` and `global_combinational_Page_rank2` on hand-worked + tied + 6 real cases (`12` real SCGs).
- Created [scripts/run_care_stage2.py](../scripts/run_care_stage2.py) and generated [results/care_stage2_summary.json](../results/care_stage2_summary.json).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Extracting `find_weighted_groups` and `global_combinational_Page_rank2` via `ast.parse` lets the comparison test verify bit-exact agreement (`1e-12` tolerance) against `reference_care` without triggering top-level `TkAgg`/`infomap`/`adjustText` imports and skips cleanly when `reference_care/` is absent. Keeping Python's stable sort on `-outgoing_weight_sum` preserves exact tie behavior with `reference_care`.
- **Rejected alternative**: Importing `reference_care/CARE/weightedSpectrumAnalysis.py` directly (which triggers GUI/optional imports) or forcing alphabetical tie-breaking on node sort (which would diverge from `find_weighted_groups` on tied real graphs).

### 3. How the data flows, in simple English
For each case, Stage 1 builds `abnormal_scg` and `normal_scg`. `detect_communities_heuristic()` sums outgoing edge weights per node, sorts descending, and groups connected nodes across edges with `weight > 1.0` (`outgoing_only` for `authors`, `bidirectional` for `paper`). `rank_nodes_with_communities()` runs weighted PageRank on the SCG, builds an undirected community supergraph summing inter-community edge weights, runs weighted PageRank on the communities, and combines them via `(0.2 * PR(node) + 0.8 * PR(community)) / 2`. Empty graphs return `is_empty=True` and `{}` scores cleanly.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/run_care_stage2.py
```
Observed outputs:
- `pytest -v`: `25 passed in 10.47s` (`0` skipped; `3/3` hand-worked/tied comparisons and `12/12` real SCGs across `6` cases matched `reference_care` within `1e-12`).
- `run_care_stage2.py`:
  - `authors` (`outgoing_only`, `descending`, undirected `community_graph`): `empty_abn=0, empty_norm=0, mean_abn_comm=3.34, mean_norm_comm=4.78`
  - `paper` (`bidirectional`, `descending`, undirected `community_graph`): `empty_abn=0, empty_norm=33, mean_abn_comm=1.20, mean_norm_comm=2.50`
  - `Peak process memory (peak_wset): 140.17 MB`

### 5. What could break
- In `paper` mode, bidirectional traversal over high-weight historical edges merges most nodes into ~1.20 abnormal communities on average (vs. 3.34 under `authors`), and `33/200` cases still have empty `normal_scg` (`normal_scg_empty=True`) which Stage 4 spectrum analysis must handle explicitly.
- In `authors` mode, tied outgoing weights depend on `graph.nodes()` insertion order; changing invocation iteration order would alter community assignment on ties.

### 6. Three viva questions about this part, with answers
1. **Why did we keep `community_graph` undirected (`nx.Graph()`) in both `authors` and `paper` profiles?**
   Paper Section III-C2 (p. 7) states *"edges between communities defined as the sum of the weights of edges between their constituent nodes"* without specifying directed vs. undirected. Following our rule, since the paper is silent, we matched `global_combinational_Page_rank2`'s undirected `nx.Graph()` in both profiles and documented it.
2. **Why does node insertion order affect `find_weighted_groups` when two nodes tie on outgoing edge weight?**
   Python's `sorted(..., key=lambda x: -x[1])` is stable, so tied nodes stay in `graph.nodes()` insertion order. Whichever tied node is popped first claims shared neighbors (`weight > 1.0`) into its community before the second tied node runs.
3. **Why did `bidirectional` traversal in `paper` produce fewer, larger communities (`mean = 1.20`) than `authors`' `outgoing_only` (`mean = 3.34`)?**
   Expanding across both `out_edges` and `in_edges` with `weight > 1.0` allows paths to climb upstream to shared callers and back down to other branches, merging separate downstream chains into a single connected component.

---

## Task 14 (Part 4 Stage 3): Trace Prioritization (Eq. 9, Jaccard Diversity, Average Alpha)

### 1. What you built and which files changed
- Updated [docs/discrepancies.md](../docs/discrepancies.md) (Section 11) recording Eq. (9)'s misplaced `- 1` parenthesis in Paper p. 8 vs. `(highest_position - 1) / len(graph.nodes())` in `weightedSpectrumAnalysis.py` L566, negative `order_value` in `[-1.0, 1.0]` (`Paper` Fig. 3-D p. 10 prints `-0.05065`), `itertools.groupby` vs. `dict` grouping (L661), and empty-graph / zero-sum safety (L567).
- Created [src/care_rca/trace_prioritization.py](../src/care_rca/trace_prioritization.py) with `TraceCluster`, `TracePrioritizationResult`, `cluster_traces_by_sequence`, `compute_cluster_rank_scores`, `normalize_cluster_scores`, `compute_jaccard_distance`, `order_clusters_by_diversity`, `compute_trace_average_alpha`, and `prioritize_traces`. Preserves original invocation row order per trace when forming request-type sequences, leaves `score_trace = order_value + average_alpha` unrescaled and unclamped, and returns `is_empty=True` cleanly on empty graphs or empty trace tables.
- Created [tests/test_care_stage3.py](../tests/test_care_stage3.py) covering: a hand-worked 3-trace/4-node example with negative `order_value`, original invocation-row order preservation, empty-graph/empty-trace/zero-sum safety, AST-extracted upstream comparisons against `heuristic_trace_priorization` (and its helpers) on hand-worked + tied clusters (`2/2`), and 6 real TrainTicket cases / 12 SCGs (`12/12`).
- Created [scripts/run_care_stage3.py](../scripts/run_care_stage3.py) (supporting `--largest-only` and full 200-case execution) and generated [results/care_stage3_summary.json](../results/care_stage3_summary.json).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Using a `dict` keyed by `trace_id` while iterating invocations in original DataFrame row order preserves the exact sequence semantics of `reference_care` without suffering from `itertools.groupby`'s bug when a `trace_id`'s rows are non-contiguous. Leaving `order_value + average_alpha` unrescaled lets us faithfully reproduce CARE and measure scale imbalance directly before Stage 4.
- **Rejected alternative**: Sorting invocations by `(trace_id, source, target)` (which would alter request-type clustering whenever a trace's invocations appear in non-sorted order) or clamping/rescaling `order_value` or `average_alpha` (which would diverge from both the paper and `reference_care`).

### 3. How the data flows, in simple English
For each SCG (`abnormal_scg` or `normal_scg`) and its trace invocations, `cluster_traces_by_sequence()` collects each trace's `(source, target)` tuples in original DataFrame row order and groups traces with identical sequences into clusters (`cl_i`). `compute_cluster_rank_scores()` ranks SCG nodes by Stage 2 `node_scores`, maps each cluster's highest-ranked node position and mean node score into Eq. (9), and min-max normalizes cluster scores to `[0, 1]`. `order_clusters_by_diversity()` picks the highest-normalized-score cluster first (`order_value = 1.0`), then repeatedly selects the remaining cluster maximizing `normalized_score - jaccard_distance(previous_cluster_services, candidate_services)`. Finally, `compute_trace_average_alpha()` averages `anomaly_severity` across each trace's invocations and adds `score_trace = order_value + average_alpha`.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/run_care_stage3.py --largest-only
.\.venv\Scripts\python.exe scripts/run_care_stage3.py
```
Observed outputs:
- `pytest -v`: `30 passed` (`0` skipped; `14/14` Stage 3 comparisons + `15/15` Stage 2 comparisons matched `reference_care` within `1e-12`).
- `run_care_stage3.py --largest-only` (`security_delay_1025`, `authors`): `stage3_seconds=0.1331s`, `abn_clusters=541`, `norm_clusters=269`, `peak_wset=119.31 MB`.
- `run_care_stage3.py` (all 200 cases, `242,259` traces total, `peak_wset=165.20 MB`):
  - `authors` (`11.249s`, empty graphs `0/200` abnormal, `0/200` normal): `order_value` in `[-1.0000, 1.0000]` (median `0.5564`, negative `53,246/242,259 = 21.98%`); abnormal `average_alpha` (`n=126,026`) min `1.0000`, median `1.4587`, max `1,736.3474`; normal `average_alpha` (`n=116,233`) min `1.0000`, median `1.0000`, max `11.1029`, `> 1.0` in `6,317/116,233` (`5.43%`); `score_trace` min `0.0000`, median `1.8183`, max `1,737.3432` (`<= 0` in `247` traces); `|order_value| < 1% of score_trace` in `4,195/242,259` (`1.73%`), signed `order_value < 1% of score_trace` in `54,974/242,259` (`22.69%`).
  - `paper` (`10.998s`, empty graphs `0/200` abnormal, `33/200` normal): `order_value` in `[-1.0000, 1.0000]` (median `0.5714`, negative `51,214/242,259 = 21.14%`); abnormal `average_alpha` (`n=192,515`) min `1.0000`, median `3.0815`, max `3,649,712,882.2626`; normal `average_alpha` (`n=49,744`) min `1.0000`, median `1.0000`, max `1.0000`, `> 1.0` in `0/49,744` (`0.00%`); `score_trace` min `0.0000`, median `2.8163`, max `3,649,712,883.1292` (`<= 0` in `108` traces); `|order_value| < 1% of score_trace` in `32,770/242,259` (`13.53%`: `16.48%` abnormal, `2.09%` normal), signed `order_value < 1% of score_trace` in `68,570/242,259` (`28.30%`).

### 5. What could break
- Extreme unclipped `average_alpha` values (`1,736.35` in `authors` from `1e-10` severity floor; `3.65e9` in `paper` from historical drift on `project_unified` floor) swamp `order_value` (`[-1, 1]`) in `13.53%` of all traces (`16.48%` of abnormal traces) under `paper` and `1.73%` under `authors` (`|order_value| < 1% of score_trace`).
- `order_value + average_alpha` hits `0.0` (`247` normal traces in `authors`, `108` normal traces in `paper`) when `average_alpha == 1.0` and `order_value == -1.0` (`normalized_score == 0.0` and `jaccard_distance == 1.0`); Stage 4 weighted SBFL must accept zero trace weights cleanly.

### 6. Three viva questions about this part, with answers
1. **Why can a normal trace (`trace_detector_label == 0`) have `average_alpha > 1.0` under the `authors` profile (`5.43%` of normal traces, up to `11.10`)?**
   Because `authors` follows `reference_care` in using two different `std` floors: `0.1` in `detect_and_score_invocations` for anomaly detection, and `1e-10` for `anomaly_severity`. A metric with tiny variance (`< 0.1`) and a modest deviation falls below `th2 = 1.0` during detection (so the invocation and trace stay normal) while producing `alpha > 1.0` during severity scoring, whereas `paper` uses `project_unified` for both and has `0/49,744` normal traces above `1.0`.
2. **How can `order_value` be negative (`-1.0` to `< 0.0` in `21.98%` of traces under `authors`)?**
   `order_value` equals `normalized_rank - jaccard_distance(prev_services, candidate_services)`. Since normalized rank lies in `[0, 1]` and Jaccard distance also lies in `[0, 1]`, any low-ranked cluster disjoint from the previously selected cluster gets a negative diversity score (down to `-1.0`), which Paper Fig. 3-D (p. 10) also displays (`-0.05065`).
3. **Why does preserving original DataFrame row order matter for `cluster_traces_by_sequence`?**
   Request-type signatures use the ordered tuple of `(source, target)` invocations as emitted by each trace. Re-sorting invocations alphabetically or by timestamp would merge distinct execution orders into one cluster (or split identical ones), diverging from `reference_care`'s `weighted_count_services`.

---

## Task 15 (Part 4 Stage 4): Weighted Spectrum Analysis, Final Ranking & Full Evaluation

### 1. What you built and which files changed
- Updated [docs/discrepancies.md](../docs/discrepancies.md) (Section 12) documenting Eq. (10)–(11) vs. `weighted_count_services` (`invocation_else` vs. `trace_exclusion`), Stage 2 node-score cancellation in Ochiai, the double-root script's active `M2` standard SBFL formula, and Paper Tables IV–VII risk formulas and unstated tie rules.
- Updated [configs/profiles.yaml](../configs/profiles.yaml), [src/care_rca/config.py](../src/care_rca/config.py), and [tests/test_config.py](../tests/test_config.py) with `spectrum_non_coverage_mode` (`invocation_else` for `authors`, `trace_exclusion` for `paper`).
- Refactored tie ranking in [src/care_rca/sbfl.py](../src/care_rca/sbfl.py) (`rank_scored_services`) for shared reuse without duplicating tie logic, and added `"asp"` (mean `tied_service_count`) in [src/care_rca/evaluation.py](../src/care_rca/evaluation.py).
- Created [src/care_rca/weighted_spectrum.py](../src/care_rca/weighted_spectrum.py) (`WeightedServiceSpectrum`, `CareCaseResult`, `compute_graph_weighted_counts`, `compute_weighted_spectrum`, `score_ochiai_weighted`, `score_m2_weighted`, `rank_weighted_spectrum`, `run_care_case`).
- Created [tests/test_care_stage4.py](../tests/test_care_stage4.py) (`6` tests covering single-graph cancellation, `invocation_else` vs. `trace_exclusion`, empty `normal_scg` + zero `trace_score`, `M2` + `ASP`, AST-extracted upstream comparisons against `weightedSpectrumAnalysis.py` + `weighted SpectrumAnalysis-doubleRoots.py` on hand-worked + `6` real cases, and `uniform_node_scores=True`).
- Created [scripts/run_care_stage4.py](../scripts/run_care_stage4.py) and generated [results/care_stage4_summary.json](../results/care_stage4_summary.json) (`252,947` bytes).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Keeping `authors` and `paper` immutable in `configs/profiles.yaml` while passing `non_coverage_mode_override` and `uniform_node_scores` flags in `run_care_case()` cleanly isolates the two extra diagnostics from the main profiles. Sharing `rank_scored_services()` in `sbfl.py` avoids duplicating `1e-12` tie-tolerance grouping across Stages 3–4 and Plain SBFL.
- **Rejected alternative**: Tuning Stage 1 floors or rescaling Stage 3 severity to chase Paper Table IV's `89%` R@1, or duplicating tie-ranking loops inside `weighted_spectrum.py`.

### 3. How the data flows, in simple English
`run_care_case()` runs Stages 1–3 cleanly per fault case, optionally resets Stage 2 node weights to `1.0` for the uniform-node diagnostic, and passes abnormal and normal SCGs, node scores, invocations, and trace scores into `compute_weighted_spectrum()`. `compute_graph_weighted_counts()` accumulates `O_ef, O_nf` (over `at_graph`) and `O_ep, O_np` (over `nt_graph`) under either `invocation_else` (`authors`) or `trace_exclusion` (`paper`), multiplies each by its graph's `node_score`, tracks algebraic Ochiai cancellation (`O_ep_w == 0`), and ranks the union of services via Ochiai (or standard SBFL `M2` for the separate double-root run). `run_care_stage4.py` evaluates CARE variants and Plain SBFL baselines (`authors` detector, `paper` detector, `HTTP 400–599`) in one streaming pass.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/run_care_stage4.py
```
Observed outputs (`200` cases, `188/189` single-root observable, `11` double-root, `peak_wset = 159.48 MB`):
- `care_authors_ochiai`: Single-Worst `R@1=0.043, R@3=0.181, R@5=0.298, MAR=10.34, ASP=0.05`; Single-Dense `R@1=0.043, R@5=0.314, MAR=10.14`; Double-Worst `R@1=0.091, R@5=0.455, FR@2=0.000, FR@5=0.000, MAR=8.64`; separate double-root `M2`: `R@1=0.091, R@5=0.364, FR@2=0.000, MAR=9.00`.
- `care_paper_ochiai` (`33` empty normal graphs): Single-Worst `R@1=0.154, R@3=0.569, R@5=0.713, MAR=5.31, ASP=0.11`; Single-Dense `R@1=0.160, R@5=0.755, MAR=4.91`; Double-Worst `R@1=0.545, R@5=0.909, FR@2=0.000, FR@5=0.455, MAR=4.14`; separate double-root `M2`: `R@1=0.545, R@3=0.727, R@5=0.909, FR@3=0.182, FR@5=0.455, MAR=4.18`.
- Extra Diagnostics: `diagnostic_authors_trace_exclusion` Single-Worst `R@1=0.027, R@3=0.186, R@5=0.298, MAR=10.40`; `diagnostic_authors_uniform_node_scores` `R@1=0.037, R@3=0.207, R@5=0.303, MAR=10.06, ASP=0.13`; `diagnostic_paper_uniform_node_scores` `R@1=0.154, R@3=0.559, R@5=0.713, MAR=5.32, ASP=0.14`.
- True-root-cause Ochiai node-score cancellations (`211` total root causes): `authors` `52/211 (24.64%)` (`50` absent from normal graph, `2` zero normal trace score); `paper` `176/211 (83.41%)` (`140` absent from normal graph, `34` empty normal graph, `2` zero normal trace score).
- Plain SBFL baselines (Single-Worst / Single-Dense): `authors` detector `0.032 / 0.048` R@1; `paper` detector `0.043 / 0.053` R@1; `http_400_599` `0.160 / 0.670` R@1 (`Dense R@1=0.670, R@3=0.856, R@5=0.941, MAR=2.10, ASP=16.47`, matching Paper Table IV Regular Ochiai `67%, 86%, 94%, MAR=2.10` under dense ranking!); `dataset_label` (Part 3) `0.878 / 0.952` R@1.

### 5. What could break
- End-to-end `authors` (`4.3%` R@1) and `paper` (`15.4%` R@1) remain far below `reference_care/CARE/final/ochiai/all.xlsx` (`88.8%` R@1 over `188` single-root cases); see Task 16 below for diagnostics isolating Stage 1 detection from Stage 2–4 ranking.
- Under exact `==` float equality in `weightedSpectrumAnalysis.py` L142 vs. our `1e-12` tie tolerance, services whose Stage 2 weights cancel (leaving ~1e-16 trace-sum rounding jitter) differ by 1 dense rank; tests comparing `dense_rank` directly with `reference_care` pass `tie_tolerance=0.0`.

### 6. Three viva questions about this part, with answers
1. **Why does Stage 2's community+PageRank `node_score` cancel algebraically out of Ochiai when a service is absent from `normal_scg` (`83.41%` of root causes in `paper`)?**
   When $O_{ep}^w(s_i) = 0$, Ochiai becomes $\frac{w_a S_{ef}}{\sqrt{w_a S_{ef} \cdot w_a(S_{ef} + S_{nf})}} = \sqrt{\frac{S_{ef}}{S_{ef} + S_{nf}}}$, so $w_a = \text{score}_{node}(s_i)$ cancels identically from numerator and denominator. That directly explains why setting every node score to `1.0` left `paper` Single-Worst R@1 and R@5 unchanged at `15.4%` / `71.3%`.
2. **Why did `plain_sbfl_http_400_599` jump from `16.0%` Worst-Case R@1 (`MAR = 18.93`) to `67.0%` Dense R@1 (`MAR = 2.10`), matching Paper Table IV's `Regular` Ochiai?**
   For non-HTTP-error faults (such as latency or CPU faults), zero traces have `http_status` in `400..599`, so every service gets Ochiai `0.0`. Under dense ranking (`1, 1, 2`), all ~38–40 services tie at rank `1`, whereas under worst-case ranking every tied service gets rank `~38`, inflating ASP to `16.47`.
3. **Why did switching `authors` from `invocation_else` (`weighted_count_services`) to Paper Eq. (11) `trace_exclusion` barely move accuracy (`4.3%` vs `2.7%` R@1, both `29.8%` R@5)?**
   When Stage 1 detector labels flag `52.0%` of traces with low precision (`0.136`), adding multi-span traces to both `O_ef` and `O_nf` shifts `(O_ef + O_nf)` similarly across services without overcoming the noisy trace partition.

---

## Task 16 (Part 4 Stage 4 Investigation): Isolating Stage 1 vs. Stage 2–4 & `+ 1.0` Feature Rule

### 1. What you built and which files changed
- Added optional, default-unchanged diagnostic kwargs: `threshold_offset: float = 0.0` in [src/care_rca/feature_selection.py](../src/care_rca/feature_selection.py), `label_column: str = "trace_detector_label"` in [src/care_rca/call_graph.py](../src/care_rca/call_graph.py), and `feature_threshold_offset`, `trace_label_source`, `affected_metrics_by_edge` (plus direct `o_nf`/`o_np` summation avoiding negative subtraction jitter under `trace_exclusion`) in [src/care_rca/weighted_spectrum.py](../src/care_rca/weighted_spectrum.py).
- Added unit coverage for `trace_label_source="dataset_label"` and `feature_threshold_offset=1.0` in [tests/test_care_stage4.py](../tests/test_care_stage4.py).
- Created [scripts/run_stage4_investigation.py](../scripts/run_stage4_investigation.py) and generated [results/care_stage4_investigation.json](../results/care_stage4_investigation.json). Kept `authors` and `paper` main profiles unchanged.

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Splitting traces by `dataset_label` cleanly separates Stage 2–4 ranking correctness from Stage 1 anomaly detection; testing `threshold_offset=1.0` directly measures the commented `(emp_ratio - ref_ratio) > threshold * ref_ratio + 1.0` rule in [run_selecting_features.py](../reference_care/CARE/run_selecting_features.py) line 51 (referenced by `D:\features2` in [AnomalyDetection_alphacomputation.py](../reference_care/CARE/AnomalyDetection_alphacomputation.py) line 157).
- **Rejected alternative**: Guessing or fitting Stage 1 thresholds to close the gap with `all.xlsx` without empirical evidence.

### 3. How the data flows, in simple English
For each fault case, `run_stage4_investigation.py` runs four diagnostic CARE configurations (`authors` and `paper` with `dataset_label` trace splits; `authors` and `paper` with `+ 1.0` feature selection), records selected edge-metric counts and trace-level detector precision/recall against `dataset_label`, compares all `188` single-root cases case by case against [all.xlsx](../reference_care/CARE/final/ochiai/all.xlsx) (`R@1=0.888`) and [Noise/0/Ochiai.xlsx](../reference_care/CARE/final/Noise/0/Ochiai.xlsx), and records full stage-by-stage details on `assurance_abort_1011` and `auth_abort_1011`.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe scripts/run_stage4_investigation.py
```
Observed outputs (`200` cases, `peak_wset = 151.92 MB`):
- **Wiring audit**: Zero swapped abnormal/normal inputs or misaligned traces found across Stages 1–4.
- **Diagnostic 1 (`dataset_label` trace split)**:
  - `diagnostic_authors_dataset_label`: Single-Worst `R@1=0.851, R@3=0.947, R@5=0.963, MAR=1.47, ASP=0.09`; Single-Dense `R@1=0.899, R@3=0.952, R@5=0.973, MAR=1.34`; Double-Worst `R@1=0.818, R@5=1.000, FR@2=0.545, FR@5=1.000, MAR=2.09`. Matches `Noise/0/Ochiai.xlsx` on `175/188` (`93.1%`) exact ranks (`MAE=0.0087`) and `all.xlsx` on `170/188` (`90.4%`) exact ranks (`MAE=0.0991`).
  - `diagnostic_paper_dataset_label`: Single-Worst `R@1=0.894, R@3=0.968, R@5=0.984, MAR=1.28, ASP=0.09`; Single-Dense `R@1=0.947, R@3=0.979, R@5=0.989, MAR=1.17`; Double-Worst `R@1=0.909, R@5=0.909, FR@2=0.091, FR@5=0.727, MAR=2.95`.
- **Diagnostic 2 (`+ 1.0` feature selection rule)**:
  - Selected edge-metrics drop from `44,732` to `11,636` across `16,322` edges (`mem_use_amount: 4247`, `mem_use_percent: 2745`, `latency: 1792`, `http_status: 828`, `cpu_use: 654`, `net_receive_rate: 554`, `net_send_rate: 553`, `file_read_rate: 263`).
  - `diagnostic_authors_plus1`: `flagged=17.2%` (`P=0.273, R=0.473`, `empty_norm=0`), Single-Worst `R@1=0.197, R@3=0.426, R@5=0.548, MAR=7.52`; Single-Dense `R@1=0.202`; vs. `all.xlsx` `45/188` (`23.9%`).
  - `diagnostic_paper_plus1`: `flagged=37.9%` (`P=0.239, R=0.912`, `empty_norm=4`), Single-Worst `R@1=0.207, R@3=0.596, R@5=0.755, MAR=4.98`; Single-Dense `R@1=0.213`; vs. `all.xlsx` `46/188` (`24.5%`).
  - On `assurance_abort_1011` and `auth_abort_1011`: baseline `authors` ranked them `10` (`0.23571`) and `4` (`0.24209`); `+ 1.0` lifted **both** to **Rank 1** (`0.45694` and `0.80641`, vs. `all.xlsx` `0.72567` and `0.88624`); `dataset_label` also ranked both **Rank 1** (`1.00000`, matching `Noise/0/Ochiai.xlsx` `1.0`).

### 5. What could break
- Neither `+ 0.0` (`4.3%`) nor `+ 1.0` (`19.7%` under `authors`, `20.7%` under `paper`) reproduces the Stage 1 trace labels stored in the authors' missing precomputed `D:\NewLabeld_alpha_final` pickles (`all.xlsx` `88.8%` R@1). The Stage 1 detector divergence remains open because `NewLabeld_alpha_final` is not in `reference_care/` or `A.zip`.

### 6. Three viva questions about this part, with answers
1. **What did running CARE with `dataset_label` trace splits prove?**
   It isolated the gap to Stage 1: Stages 2–4 (`authors_dataset_label`) reached `85.1%` Worst / `89.9%` Dense R@1 (`175/188` exact rank match, `MAE = 0.0087` vs. `Noise/0/Ochiai.xlsx`), showing our community detection, PageRank, trace prioritization, and weighted Ochiai code are wired correctly.
2. **How did the commented `+ 1.0` feature rule in `run_selecting_features.py` change Stage 1 and Stage 4?**
   Requiring `(alpha_empirical - alpha_reference) > 0.1 * alpha_reference + 1.0` cut selected edge-metrics by `74%` (`44,732` to `11,636`), lowered flagged traces (`52.0% -> 17.2%` in `authors`, `79.5% -> 37.9%` in `paper`), lifted `assurance_abort_1011` (`10 -> 1`) and `auth_abort_1011` (`4 -> 1`), and improved Single-Worst R@1 from `4.3%` to `19.7%` (`authors`) and `15.4%` to `20.7%` (`paper`), though still far short of `88.8%`.
3. **Why did `Noise/0/Ochiai.xlsx` match `diagnostic_authors_dataset_label` at `MAE = 0.0087` (`1.0` on `assurance_abort_1011` and `auth_abort_1011`) while `all.xlsx` had `0.72567` and `0.88624`?**
   With `0%` noise (`dataset_label`), no normal traces contain the injected abort root cause (`O_ep = 0`, `O_nf = 0`), yielding Ochiai `= 1.0`; `all.xlsx` (`NewLabeld_alpha_final`) came from an imperfect Stage 1 detector where some normal/abnormal misclassifications gave non-zero `O_ep` and `O_nf`.

---

## Part 4 Closure Note

- **Decision**: Part 4 is closed. Stages 2–4 largely reproduce the authors' results when trace labels are close to ground truth (`diagnostic_authors_dataset_label`: `175/188` exact ranks and `MAE = 0.0087` vs. `Noise/0/Ochiai.xlsx`; `diagnostic_paper_dataset_label`: `89.4% / 96.8% / 98.4%` Single-Worst R@1/3/5). Their main labelled inputs (`NewLabeld_alpha_final`) are not published, so Stage 1 cannot be reproduced end-to-end (`authors` `4.3%`, `authors + 1.0` `19.7%`, `paper` `15.4%`, `paper + 1.0` `20.7%`).
- **Diagnostics preserved**: The `+ 1.0` feature selection rule (`feature_threshold_offset=1.0`), `dataset_label` CARE runs (`trace_label_source="dataset_label"`), and `diagnostic_lat_http` remain strictly labelled as diagnostics, with `authors` and `paper` main profiles unchanged.
- **Methodological disclosure**: All earlier Parts 3–4 runs and diagnostics looked at all `200` fault cases in `data/raw/A/`, including the `140` cases now held out in `configs/dataset_split.json`. No Part 5 tuning has been performed on any split.

---

## Task 17 (Part 5): Soft-CARE Module, Fixed-Seed Split & Equivalence Tests

### 1. What you built and which files changed
- Committed the fixed-seed stratified 30/70 split [configs/dataset_split.json](../configs/dataset_split.json) (`seed = 42`, `60` tuning / `140` held-out evaluation: `microservice 50/115`, `api 4/10`, `container 3/7` with `user_delay_0430` in `evaluation`, `double_roots 3/8`) and added [src/care_rca/split.py](../src/care_rca/split.py) (`load_dataset_split`).
- Created [src/care_rca/soft_care.py](../src/care_rca/soft_care.py) (`SoftCareParams`, `SoftCareCaseResult`, `FractionalGraphEdgeStats`, `compute_logistic_evidence`, `compute_trace_soft_weights`, `build_soft_call_graphs`, `prioritize_soft_traces`, `run_soft_care_case`), keeping CARE's baseline pipeline untouched and supporting independent `evidence_severity_source` (`"authors"` | `"paper"`) and `severity_mode` (`"full_double_count"` | `"severity_once"`).
- Created [tests/test_soft_care.py](../tests/test_soft_care.py) (`4` tests covering split disjointness/counts, logistic evidence & zero-weight exclusion, fractional-weight `weight > 1.0` threshold behavior + `severity_once` ablation, and `blend = 0` exact score `<= 1e-12` + rank match against CARE on all `200` cases).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Keeping `soft_care.py` separate while reusing Stages 2–4 primitives preserves CARE's verified code untouched. Decoupling `evidence_severity_source` from `ranking_profile` allows combining `paper`'s strongly separated historical severity (`median log = 5.97` vs. `0.78` on the `60` tuning cases) with `authors`'s `0`-empty-normal-graph ranking (`outgoing_only`, `invocation_else`). Including a direct `severity_once` mode isolates whether double-counting severity helps or hurts.
- **Rejected alternative**: Modifying `weighted_spectrum.py` with invasive soft-weight branches, or locking `evidence_severity_source` to always equal `ranking_profile`.

### 3. How the data flows, in simple English
For each trace $T$, `compute_trace_soft_weights()` blends `detector_label` (default `dataset_label`, with `custom_trace_labels` for controlled flips or `"detector"` for real Stage 1 outputs) with `logistic(steepness * (log(mean_severity) - midpoint))` using weight `blend`. Traces with `p > 0` enter `abnormal_scg` weighted by `p * alpha_I` (or `p` under `severity_once`) and Stage 3–4 abnormal spectrum scaled by `p`; traces with `1 - p > 0` enter `normal_scg` weighted by `(1 - p) * (alpha_I or 1)` and Stage 3–4 normal spectrum scaled by `1 - p`. Zero-weight traces are excluded from that side cleanly, making `blend = 0` identical to CARE.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
Observed outputs:
- `tests/test_soft_care.py`: `4 passed in 173.56s` (`0` failed, `0` skipped), including exact `blend = 0` score (`<= 1e-12`) and rank (`worst_case_rank`, `dense_rank`, `tied_service_count`) match across all `200` cases (`400` `(case, profile)` checks total).
- Fractional `weight > 1.0` threshold measurement on the `60` tuning cases (`midpoint=2.0, steepness=1.0, evidence=paper`):
  - `authors blend=0.0 -> 0.5`: abnormal edges `<= 1.0` rise `139/2,186 (6.4%) -> 652/5,050 (12.9%)`, normal edges `<= 1.0` rise `282/4,084 (6.9%) -> 672/5,050 (13.3%)`, mean communities shift `3.63 -> 5.10` (abn) and `3.92 -> 4.55` (norm).
  - `paper blend=0.0 -> 0.5`: abnormal edges `<= 1.0` rise `32/2,186 (1.5%) -> 360/5,050 (7.1%)`, normal edges `<= 1.0` rise `371/4,084 (9.1%) -> 781/5,050 (15.5%)`, mean communities shift `1.17 -> 2.07` (abn) and `2.77 -> 3.40` (norm).

### 5. What could break
- Scaling low-frequency edges by `p < 1` pushes `7.1%–15.5%` of edges in tuning cases at or below `community_weight_threshold = 1.0`, fragmenting communities slightly (`3.63 -> 5.10`) when traces are split softly; community detection never crashes, though rare root-cause edges with low fractional weight become singleton communities.
- Because `full_double_count` includes severity both in `p` and inside `alpha_I`/`average_alpha`, high-variance traces receive stronger multiplicative leverage than `severity_once`.

### 6. Three viva questions about this part, with answers
1. **Why must `blend = 0` match CARE's scores within `1e-12` and ranks on every case?**
   `blend = 0` sets `p = detector_label` (`0` or `1`), excluding zero-weight traces from each side, so edge weights (`1 * alpha`), Stage 3 trace scores (`1 * score_trace`), Stage 4 weighted counts, and Ochiai scores reduce algebraically to CARE without changing ranking behavior.
2. **Why is severity counted twice in `Soft-CARE` when `blend > 0`, and how do we test if that helps or hurts?**
   `mean_severity` shapes `p(T)` via logistic evidence and also multiplies `p(T)` on abnormal SCG edges (`p * alpha_I`) and Stage 4 trace sums (`p * (order_value + average_alpha)`). Setting `severity_mode="severity_once"` fixes edge increments to `p * 1.0` and Stage 3 severity to `1.0`, isolating soft membership routing from multiplicative amplification.
3. **Why does `evidence_severity_source` need to be selectable independently of `ranking_profile`?**
   On the `60` tuning cases, `paper` historical severity separates classes (`median log = 5.97` abnormal vs. `0.78` normal) much better than `authors` empirical severity (`0.10` vs. `0.02`), whereas `authors` avoids the `33/200` empty normal graphs caused by `paper`'s historical detection threshold. Decoupling lets Part 6 test `authors` ranking with `paper` evidence cleanly.

---

## Task 18 (Part 6): 5-Seed Soft-CARE Tuning (`60` Tuning Cases Only)

### 1. What you built and which files changed
- Locked and committed [configs/part6_tuning_protocol.json](../configs/part6_tuning_protocol.json) (`60` tuning cases only, `5` seeds `[101, 202, 303, 404, 505]`, noise levels `[0, 5, 10, 15, 20, 30%]`, selection metric `mean worst-case R@1` broken by lowest `MAR`).
- Created [src/care_rca/noise.py](../src/care_rca/noise.py) (`extract_trace_ground_truth_labels`, `flip_trace_labels` using SHA-256 `(seed, noise_rate, case_id)` seeds) and refactored [src/care_rca/soft_care.py](../src/care_rca/soft_care.py) (`PreparedSoftCareCase`, `prepare_soft_care_case`, `run_soft_care_from_prepared`) so Stage 1 runs once per case without changing `run_soft_care_case` or CARE's baseline path.
- Created [tests/test_part6_noise.py](../tests/test_part6_noise.py) and updated [scripts/run_part6_tuning.py](../scripts/run_part6_tuning.py) with atomic per-setting checkpoints (`results/part6_checkpoints/`), `flush=True`, `--benchmark-only`, and `2`-worker verification, producing [results/part6_tuning_results.json](../results/part6_tuning_results.json) (`158,185` bytes).

### 2. Why you did it this way, and one alternative you rejected
- **Why**: Precomputing Stage 1 once per tuning case and running `2` worker processes with per-setting JSON checkpoints kept peak RAM at `382.79 MB` per worker (`85.63 MB` parent) and completed the full 5-seed grid in `1h54m13s` while verifying `<= 1e-12` single- vs. two-worker equivalence. Evaluating `blend = 1.0` separately as `"severity only"` prevents a pure-severity model from silently replacing blended `Soft-CARE`.
- **Rejected alternative**: Repeating Stage 1 on every `(grid_point, noise, seed)` evaluation (`> 5 hours`) or changing the frozen chosen parameters after checking ablations.

### 3. How the data flows, in simple English
For each of the `60` tuning cases (`57` single-root, `3` double-root; `140` held-out cases untouched), `run_part6_tuning.py` computes Stage 1 annotations and severities once, generates deterministic trace-label flips shared identically by `Plain SBFL`, `CARE (blend = 0)`, and the `27` blended Soft-CARE configs across all `5` seeds and `6` noise levels, evaluates the `9` noise-invariant `"severity only"` (`blend = 1.0`) configs separately, and then evaluates the `3` ablations (`severity_once`, `authors_evidence`, `paper_ranking`) at the frozen winner `(blend = 0.25, midpoint = 3.5, steepness = 2.0)`.

### 4. The command to test it and the expected output
```powershell
.\.venv\Scripts\python.exe scripts/run_part6_tuning.py --benchmark-only
.\.venv\Scripts\python.exe scripts/run_part6_tuning.py --workers 2
```
Observed outputs (`60` tuning cases, `5` seeds, `elapsed = 6,848.32s`, `parent_peak = 85.63 MB`, `worker_peak = 382.79 MB`):
- **Chosen Blended Soft-CARE** (`blend = 0.25, midpoint = 3.5, steepness = 2.0`, `evidence = paper`, `ranking = authors`, `severity_mode = full_double_count`):
  - Single-root overall mean (`57` cases): **`R@1 = 0.7491`, `R@3 = 0.9281`, `R@5 = 0.9579`, `MAR = 1.689`** (Double-root `3` cases: `R@1 = 0.9222, FR@2 = 0.4889, FR@5 = 0.9333`).
  - By noise (`0 / 5 / 10 / 15 / 20 / 30%` `R@1`): `0.8596 / 0.8596 / 0.8316 / 0.8000 / 0.7263 / 0.4175` (at `30%`: `R@5 = 0.8877, MAR = 2.846`).
- **Baselines on identical flips**:
  - `CARE (blend = 0.0)`: overall **`R@1 = 0.7427`, `R@3 = 0.9070`, `R@5 = 0.9491`, `MAR = 1.778`** (by noise `R@1`: `0.8947 / 0.8912 / 0.8667 / 0.7860 / 0.7123 / 0.3053`; at `30%`: `MAR = 3.663`).
  - `Plain SBFL`: overall **`R@1 = 0.7082`, `R@3 = 0.8860`, `R@5 = 0.9333`, `MAR = 1.984`** (by noise `R@1`: `0.9474 / 0.9228 / 0.9228 / 0.8421 / 0.5088 / 0.1053`; at `30%`: `MAR = 4.411`).
- **Separate `"severity only"` (`blend = 1.0`)**:
  - Best (`midpoint = 3.5, steepness = 2.0`): **`R@1 = 0.5789`, `R@3 = 0.7895`, `R@5 = 0.8596`, `MAR = 2.719`** — **`beats_chosen_blended = False`** (severity alone does NOT win).
- **Separate ablations at `(0.25, 3.5, 2.0)`**:
  - `ablation_severity_once`: `R@1 = 0.7181, R@5 = 0.9316, MAR = 2.187` (double-root `FR@2 = 0.5111`).
  - `ablation_authors_evidence`: `R@1 = 0.7029, R@5 = 0.9491, MAR = 1.868`.
  - `ablation_paper_ranking`: `R@1 = 0.7164, R@5 = 0.9199, MAR = 2.284` (`30%` noise `R@1 = 0.5228`).

### 5. What could break
- At `0%–10%` clean/low noise, `blend = 0.25` trades `~3.5%` single-root `R@1` (`0.8596` vs `0.8947` at `0%`) in exchange for `+11.2%` `R@1` at `30%` noise (`0.4175` vs `0.3053`).
- Generalization of `(blend = 0.25, midpoint = 3.5, steepness = 2.0)` to the `140` held-out evaluation cases (including `user_delay_0430` and real Stage 1 detectors) is still untested until the Part 6 held-out run (Part 7 is the dashboard).

### 6. Three viva questions about this part, with answers
1. **Why is `blend = 1.0` evaluated once as a separate `"severity only"` method rather than averaged over `5` seeds × `6` noise levels?**
   Because `p = (1 - 1.0) * detector_label + 1.0 * evidence = evidence`, discarding `detector_label` completely, so flipped trace labels have zero effect on `p`. It lost to blended Soft-CARE (`0.5789` vs. `0.7491` `R@1`), proving trace labels remain valuable alongside severity.
2. **Why did `Soft-CARE` improve over `CARE` starting at `15%` noise (`0.8000` vs `0.7860`) and by `+11.2%` at `30%` noise (`0.4175` vs `0.3053`), while dipping slightly at `0%` noise (`0.8596` vs `0.8947`)?**
   At `0%` noise, every label is already exact, so `0.25 * evidence` shifts crisp abnormal/normal boundaries slightly; at `15–30%` noise, corrupted trace labels pull `CARE` hard into the wrong SCG, whereas `0.25 * evidence` damps high-severity false negatives and low-severity false positives.
3. **What did the three ablations show?**
   `severity_once` dropped single-root `R@1` from `0.7491` to `0.7181` (confirming CARE's raw edge/trace severity weighting complements `p`), `authors_evidence` dropped `R@1` to `0.7029` (confirming empirical severity separates classes poorly), and `paper_ranking` dropped overall `R@1` to `0.7164` due to empty normal graphs at low noise despite helping at `30%` noise (`0.5228`).


---

## Task 19 (Part 6): Held-Out Evaluation on `140` Untouched Cases

### 1. What was built and which files changed
- [configs/part6_heldout_protocol.json](../configs/part6_heldout_protocol.json): Froze `(blend = 0.25, midpoint = 3.5, steepness = 2.0)` (`ranking_profile = "authors"`, `evidence_severity_source = "paper"`, `severity_mode = "full_double_count"`, `risk_factor = "ochiai"`), designated `single_root R@1 (Soft-CARE vs CARE)` over all `132` cases (`user_delay_0430` as miss; `131` observable for `MAR`) as primary, and committed before running held-out cases (`892a542`).
- [src/care_rca/statistics.py](../src/care_rca/statistics.py): Added batched paired percentile bootstrap CIs (`10,000` resamples, `seed = 2026`), two-sided paired sign-flip permutation test (`100,000` draws, `seed = 2026`), and 12-test Holm–Bonferroni correction (`apply_holm_bonferroni`).
- [src/care_rca/heldout_eval.py](../src/care_rca/heldout_eval.py) and [scripts/run_part6_heldout.py](../scripts/run_part6_heldout.py): Implemented slice-checkpointed (`113` slices) 2-worker execution over the `140` held-out cases, generating [results/part6_heldout_results.json](../results/part6_heldout_results.json) and [results/part6_heldout_tables.md](../results/part6_heldout_tables.md) (checkpoints saved under `results/part6_heldout_checkpoints/`).
- [tests/test_part6_heldout.py](../tests/test_part6_heldout.py): Added `3` unit tests verifying frozen protocol invariants, permutation/Holm math, and `132`-vs-`131` handling of `user_delay_0430`.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Freezing the exact parameters and statistical protocol in Git (`892a542`) before reading any held-out `.pkl` eliminates post-hoc tuning bias. Computing per-case seed-averaged differences once per noise level preserves pairing across `132` (`R@K`) or `131` (`MAR`) independent cases rather than treating `5` seeds as `660` independent observations.
- **Alternative rejected**: Running Wilcoxon signed-rank alongside permutation tests or correcting across smaller subgroups separately. Wilcoxon relies on rank-magnitude symmetry assumptions that are awkward for discrete `{0, 0.2, ..., 1}` seed-averaged indicator differences; one paired sign-flip permutation test with a single 12-test Holm family per metric avoids cherry-picking tests.

### 3. How the data flows, in simple English
1. Each of the `2` worker processes loads only the `140` `evaluation` cases from [configs/dataset_split.json](../configs/dataset_split.json) once, runs Stage 1 (`authors` + `paper`), and builds identical deterministic flipped labels for `[0, 5, 10, 15, 20, 30%]` across `5` seeds (`101..505`).
2. `113` independent slices (`Plain SBFL`, `CARE (blend=0)`, `Soft-CARE`, `Severity only`, `Severity-once`, plus `authors`/`paper` real Stage 1 detectors) execute across `2` workers (`24m 47s` wall clock, max worker peak `649.38 MB`), saving compact per-slice rank JSON checkpoints immediately.
3. `summarize_heldout_checkpoints` aggregates per-case seed-averaged vectors, `10,000`-resample `95%` bootstrap CIs, `100,000`-draw sign-flip permutation p-values, 12-test Holm adjusted p-values, fault/category breakdowns, double-root metrics (`8` cases), and real-detector metrics.

### 4. Commands to test and run, and observed output
- Protocol/statistics/held-out unit tests (with slow 200-case equivalence test deselected):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`45 passed, 1 deselected in 5.24s`**.
- Full held-out evaluation (`113` slices across `2` workers):
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_part6_heldout.py --workers 2
  ```
  Observed (`24m 47s`, `worker_peak <= 649.38 MB`):
  - **Primary result (`Single-root R@1`, `132` cases, `Soft-CARE` vs `CARE`)**:
    - `0%`: `0.8258` vs `0.8258` (`Δ = +0.0000`, `Holm p = 1.00000`)
    - `5%`: `0.8076` vs `0.8364` (`Δ = -0.0288`, `Holm p = 0.69124`)
    - `10%`: `0.7667` vs `0.8061` (`Δ = -0.0394`, `raw p = 0.01443`, `Holm p = 0.12987`)
    - `15%`: `0.6879` vs `0.6758` (`Δ = +0.0121`, `Holm p = 1.00000`)
    - `20%`: `0.5742` vs `0.5273` (`Δ = +0.0470 [+0.0061, +0.0894]`, `raw p = 0.03404`, `Holm p = 0.27232`)
    - `30%`: **`0.3364` vs `0.2424` (`Δ = +0.0939 [+0.0530, +0.1364]`, `raw p = 0.00003`, `Holm p = 0.00030`)**
    - Overall average (6 levels): `0.6664 [0.6109, 0.7192]` vs `0.6523 [0.6051, 0.6975]` (`Δ = +0.0141`, `raw p = 0.21706`)
  - **Where Soft-CARE wins vs struggles**: Strong gains on `cpu` faults (`R@1` avg `0.8030` vs `0.7323`, `30%` noise `0.5030` vs `0.2788`) and at `30%` noise (`R@1 +0.0939`, `R@3 +0.1076`, `R@5 +0.1076`, `MAR -1.002`, all `Holm p <= 0.00030`), plus on `8` double-root cases (`Avg R@1 0.7542` vs `0.6917`) and noisy real Stage 1 detectors (`authors` detector `R@1 0.1061` vs `0.0379`). Trails slightly on `abort` faults (`Avg R@1 0.6508` vs `0.6667`, `Severity only = 0.3750`) and `container` cases (`0.1381` vs `0.1952`).

### 5. What could break
- Soft-CARE's gain depends on continuous severity (`alpha`) separating true from noisy traces: for `abort` faults whose signal is primarily HTTP error status rather than numeric metric magnitude shifts (`Severity only R@1 = 0.3750` on `abort` vs `0.8485` on `cpu`), `blend = 0.25` introduces slight low-noise dilution (`-3.9%` at `10%` noise) before helping at `20%–30%` noise.
- Under our uncalibrated Stage 1 real detectors (`52%` / `79%` flagged traces), all methods remain severely degraded (`<= 0.1061 R@1`), showing that Stage 1 calibration remains the main end-to-end bottleneck.

### 6. Three viva questions about this part, with answers
1. **Why do we compute bootstrap CIs and permutation tests on `132` (or `131`) per-case seed-averaged values instead of treating `5` noise seeds × `132` cases = `660` data points as independent?**
   The `5` seeds resample label noise on the *same* `132` fault cases, so those `5` outcomes per case are positively correlated. Treating `660` rows as independent would artificially shrink CIs and overstate statistical significance; averaging over seeds per case keeps the fault case as the true independent statistical unit.
2. **Why did `Soft-CARE` gain the most on `cpu` faults (`0.8030` vs `0.7323`) and `double_roots` (`0.7542` vs `0.6917`), while trailing slightly on `abort` faults (`0.6508` vs `0.6667`)?**
   CPU stress induces strong multi-metric continuous deviations relative to `uninjection` history (`Severity only` gets `0.8485` R@1 on `cpu`), giving logistic `evidence(T)` high signal even under `30%` label flips. Many `abort` injections fail cleanly without large latency/resource inflation (`Severity only = 0.3750`), so soft routing adds little extra discriminative signal when detector labels are mostly clean (`0%–10%`).
3. **Why did we keep `(blend = 0.25, midpoint = 3.5, steepness = 2.0)` even though `severity_once` scored slightly higher on single-root average (`0.6773` vs `0.6664`), especially on `cpu` (`0.8404` vs `0.8030`)?**
   The protocol froze `(0.25, 3.5, 2.0, full_double_count)` strictly from the `60` tuning cases *before* seeing held-out outputs (`severity_once` actually lost on tuning: `0.7181` vs `0.7491`), and changing parameters after looking at held-out results would invalidate our out-of-sample evaluation. Instead, we report `severity_once` honestly as an ablation finding (`R@1 0.6773`, `R@5 0.9028 vs 0.9154`).


---

## Task 20 (Part 7): Read-Only Blinded Streamlit Dashboard

### 1. What was built and which files changed
- [pyproject.toml](../pyproject.toml): Added `"streamlit>=1.40,<2.0"` dependency (installed `streamlit-1.68.0` and `altair-6.4.0` in `.venv`).
- [src/care_rca/soft_care.py](../src/care_rca/soft_care.py): Extracted `SoftCareDetailedResult` and `run_soft_care_detailed_from_prepared` so export can capture intermediate weighted SCGs and PageRank node scores without altering `run_soft_care_from_prepared`.
- [src/care_rca/dashboard_data.py](../src/care_rca/dashboard_data.py): Read-only JSON loaders, word/arrow rank movement formatter (`↑ up K`, `↓ down K`, `— same`), top-3 agreement summary, focused 1-hop service map subgraph filter, offline calm SVG call graph renderer, and Altair DataFrame builders.
- [scripts/export_dashboard_data.py](../scripts/export_dashboard_data.py): Streamed all `140` held-out cases one by one (`peak = 148.2 MB`) and exported `results/dashboard/` (`142` files, **`24.31 MB`** total — well below `50 MB`): shuffled `INC-001`..`INC-140` blind payloads across `[0% clean, 10%, 20%, 30% (seed 101), Real Stage 1 detector (authors)]`, strict `incident_index.json`, and separate `reveal_secrets.json`.
- [app/dashboard.py](../app/dashboard.py): Calm `4`-screen Streamlit UI (`Incident`, `Service map`, `Ranking`, `Results`), defaulting to `0%` noise, gating `case_id`/paths/root causes strictly behind `Reveal`, placing `Oef/Onf/Oep/Onp`, PageRank, and sample trace tables under closed-by-default `"Show details"` expanders, and stating seed (`101` vs `5`-seed Results) and synthetic `dataset_label` caveats on screen.
- [README.md](../README.md) & [tests/test_part7_dashboard.py](../tests/test_part7_dashboard.py): Documented setup, test, export, and dashboard launch commands; added unit, 140-case blinding/checkpoint-consistency, and headless `AppTest` UI tests.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Keeping all pre-Reveal incident files physically separate from `reveal_secrets.json` (and stripping `case_id`, `.pkl` filenames, observable status, and single/double-root counts from blind payloads) enforces blinding in data rather than only hiding UI columns — which also directly protects Part 8's AI explainer from seeing leaked ground truth. Using deterministic offline SVG for the service map avoids external CDNs and heavy JS dependencies on an 8 GB i5 laptop.
- **Alternative rejected**: Computing Stage 1–4 rankings live inside Streamlit callbacks or bundling `pyvis`/`plotly` CDN widgets. Live computation would expose raw `.pkl` filenames and freeze the UI for several seconds per click, while CDN widgets can fail offline.

### 3. How the data flows, in simple English
1. `scripts/export_dashboard_data.py` loads each held-out `.pkl` case one at a time, runs `CARE (blend=0)` and frozen `Soft-CARE` across `5` label conditions, strips case names/file paths/root causes into `reveal_secrets.json`, and saves the anonymized snapshot under `results/dashboard/incidents/INC-XXX.json`.
2. `app/dashboard.py` reads only `results/dashboard/` and `results/part6_heldout_results.json`.
3. Only after clicking `Reveal true root cause` does the app look up `INC-XXX` in `reveal_secrets.json` and highlight true root cause(s) across screens.

### 4. Commands to test and run, and observed output
- Export & size check:
  ```powershell
  .\.venv\Scripts\python.exe scripts/export_dashboard_data.py
  ```
  Observed: `Export complete: 140 incidents, total size = 24.31 MB` (`142` files, `Over50MB = False`, `peak = 148.2 MB`).
- Unit, blinding, saved-rank consistency, and Streamlit `AppTest` suite:
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`49 passed, 1 deselected in 8.02s`** (verifies all `140` exported incidents match `results/part6_heldout_checkpoints/` ranks across `clean_0`, `noise_20`, and `real_authors`, confirms zero leaked names/paths pre-Reveal, and verifies Reveal click toggles UI cleanly).

### 5. What could break
- If `scripts/export_dashboard_data.py` is re-run after future held-out edits without `--overwrite`, existing `INC-XXX.json` files are preserved; pass `--overwrite` when regenerating from scratch.
- A classmate visually checking the UI for 2-minute readability and multi-case `Reveal` flow is still required in a live browser (`streamlit run app/dashboard.py`).

### 6. Three viva questions about this part, with answers
1. **Why do we shuffle `INC-001`..`INC-140` and store `case_id` and `is_observable`/`is_double_root` in a separate `reveal_secrets.json` file?**
   TraceRCA case IDs embed `<root_cause>_<fault_type>_<date>`. Sorting alphabetically by `case_id` or showing counts like `double-root` or `unobservable` gives away hints before `Reveal` is clicked. Physical file separation guarantees neither the blind JSON nor Part 8's prompt builder can accidentally leak ground truth.
2. **How do we know the dashboard's numbers match our held-out evaluation?**
   `test_exported_dashboard_blinding_and_exact_match_with_heldout_results` asserts exact equality of CARE and Soft-CARE worst-case ranks across all `140` incidents in `clean_0`, `noise_20`, and `real_authors` against the exact slice checkpoints in `results/part6_heldout_checkpoints/`, and Screen 4 reads `results/part6_heldout_results.json` directly.
3. **Why does the Service map show only top suspects and 1-hop neighbors by default?**
   TrainTicket cases often contain 25–40 services and over 100 call links. Showing every edge simultaneously creates visual clutter; focusing on CARE + Soft-CARE's top-3 suspects and their direct callers/callees keeps root-cause neighborhoods clear in under two minutes while retaining a `"Show all services"` toggle for full inspection.


---

## Task 21 (Part 7 Polish): Light Theme, Plain Summary, Display Fixes, and Visual Verification

### 1. What was built and which files changed
- [.streamlit/config.toml](../.streamlit/config.toml): Added explicit Streamlit light theme (`base = "light"`, calm `#F8FAFC` / `#F1F5F9` / `#0F766E` / `#1E293B` palette).
- [src/care_rca/dashboard_data.py](../src/care_rca/dashboard_data.py): Switched default service map focus to strictly top-5 suspects and up to 12 strongest links, staggered layout rows with curved directional paths and upper/lower label placement to avoid overlap, and converted Results chart columns (`R@K (%)`, `Any R@1 (%)`, `MAR (lower is better)`) to percentages and explicit lower-is-better labels.
- [app/dashboard.py](../app/dashboard.py):
  - **Incident**: Added `"Check first: <suspect> (a suspect, not confirmed)."` banner, shortened condition labels, replaced histogram on main view with 1 plain sentence (moving chart + raw trace/link severity numbers into `Show details`), and rendered top-3 tables via responsive HTML tables (`_render_clean_table`) so zero columns clip.
  - **Service map**: Staggered non-overlapping 2-row default top-5 view fitting without scrolling (`Show all services` option preserved).
  - **Ranking**: Defaulted to Top 10 with no inner scrolling (`Show all services` option preserved), kept `Move` (`↑ up`, `↓ down`, `— same`) on one line, and moved `blend/midpoint/steepness` settings into `Show details`.
  - **Results**: Removed case identifier from banner (`"one unobservable case counts as a miss"`), added dynamic `"What this shows"` box summarizing primary R@1 noise behavior, Holm significance, non-significant overall average (`+1.4%`, `p = 0.217`), and poor real-detector results (`2.3%–10.6%`), switched subgroup bar charts to full-width 3-method grouped charts (`axis.labelLimit=240`, bottom legend), added small-sample note (`8` cases, `Severity only` highest) on Double-root, and split Real Stage 1 detector tables cleanly.
- [tests/test_part7_dashboard.py](../tests/test_part7_dashboard.py): Added `test_no_case_names_leak_in_app_code_or_pre_reveal_ui` checking all `200` `case_id`s across UI source files, blind index JSON, and rendered `AppTest` output.

### 2. Why it was done this way (including the `87,318,409` severity finding)
- Verified in `scripts/export_dashboard_data.py` & `src/care_rca/soft_care.py` (`INC-001` -> `user_abort_1011`, trace `443ad887fe3e41585ab97010572b95a9`, 1 invocation `ts-cancel-service -> ts-cancel-service`): `top_anomalous_link` came from `annotated_by_profile["authors"]` (`empirical` baseline, `istio-ingressgateway -> ts-cancel-service = 37.57`), while `max_severity` (`87,318,409.15`) came from `mean_severity_by_source["paper"]` (`uninjection` history `count = 12,001`). The `87.3M` product arises because `file_read_rate = 6052.55` vs uninjection `mean = 0.0, std = 0.0` (floored to `0.01`, ratio `605,254.61×`), multiplied across `mem_use_percent` (`5.13×`), `mem_use_amount` (`7.36×`), `net_receive_rate` (`2.44×`), and `net_send_rate` (`1.57×`). Not a calculation bug — Soft-CARE takes `log(87,318,409) = 18.285` cleanly before logistic clamping — so moving both raw figures into `Show details` with explicit profile labels eliminates UI confusion without altering any numbers.
- **Alternative rejected**: Continuing with `st.dataframe` in narrow columns or recalculating severity inside export. Browser screenshots showed `st.dataframe` clipped `Score` and `MAR ↓` columns at `1280x800`, whereas compact CSS HTML tables rendered all columns cleanly with zero horizontal overflow.

### 3. How the data flows, in simple English
Display-only changes: `app/dashboard.py` and `src/care_rca/dashboard_data.py` read the exact same frozen JSONs (`results/dashboard/` and `results/part6_heldout_results.json`), keeping algorithms, frozen parameters, rankings, and exported result files untouched.

### 4. Commands to test and verify, and observed output
- Automated suite (with slow 200-case equivalence check deselected):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`49 passed, 1 deselected in 8.07s`**.
- Live browser screenshot inspection at `1280x800` across all `4` tabs (`http://localhost:8502`, light theme active): Verified clean contrast, non-overlapping SVG labels, no clipped columns or horizontal page scrollbars on `Incident`, `Service map`, `Ranking`, and `Results` (including `By category` and `Real Stage 1 detector` tables).

### 5. What could break
- Live user review in your browser (`http://localhost:8501`) is still required before marking Checklist Rows 11 and 13 `Done`.

### 6. Three viva questions about this part, with answers
1. **Why did one trace reach raw severity `87,318,409` while Soft-CARE still produced a valid `0..1` weight?**
   CARE defines `alpha_I` as a product across affected metrics (`Eq. 2`). When `file_read_rate` was `0.0` everywhere in `uninjection` history (`std = 0` -> floor `0.01`), a burst of `6052.55` gave factor `605,254.6×`, which multiplied by other shifted resource metrics yielded `8.73e7`. Soft-CARE applies `log(mean_severity)` inside `logistic(...)`, compressing `8.73e7` to `18.285` and bounding `evidence(T)` cleanly inside `[0, 1]`.
2. **Why did we keep both `authors` link severity and `paper` trace severity unchanged?**
   Because Part 6 froze `ranking_profile = "authors"` alongside `evidence_severity_source = "paper"` on the tuning split. Changing either calculation after seeing held-out outputs would violate protocol freeze; moving both raw values into `"Show details"` with clear profile labels resolves the UI ambiguity cleanly.
3. **Why did we avoid showing `user_delay_0430` or `case_id`s on the Results screen?**
   Because `case_id` strings follow `<root_cause>_<fault_type>_<date>`, leaking case names anywhere outside `Reveal` weakens blinding checks across the interface and Part 8's prompt audit.


---

## Task 22 (Part 7 Bugfix): Prevent Stale `dashboard_data` Module on Streamlit Hot-Reload

### 1. What was built and which files changed
- [app/dashboard.py](../app/dashboard.py): Added `importlib.reload(care_rca.dashboard_data)` before importing helper functions so a running Streamlit server picking up edits to `app/dashboard.py` also refreshes `src/care_rca/dashboard_data.py`.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: When an already-running Streamlit process hot-reloaded `app/dashboard.py` after `src/care_rca/dashboard_data.py` was updated (`top_n_suspects=5`, `max_edges=12`), Python kept the old `care_rca.dashboard_data` module in `sys.modules`, raising `TypeError: select_focused_graph_elements() got an unexpected keyword argument 'top_n_suspects'` inside the `Service map` tab and halting `Ranking` and `Results`.
- **Alternative rejected**: Relying solely on manual process restarts; explicit `importlib.reload` fixes hot-reload automatically without hurting stateless helpers.

### 3. How the data flows, in simple English
Before calling helper functions in `app/dashboard.py`, Python refreshes `care_rca.dashboard_data` from disk so function signatures always match.

### 4. Command to test and expected output
- `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v` -> `49 passed, 1 deselected`.

### 5. What could break
- A pre-existing older Streamlit process listening on `8501` that has not refreshed since `.streamlit/config.toml` was added will still need one restart to pick up the new light theme.

### 6. Three viva questions about this part, with answers
1. **Why did `Service map` crashing also prevent `Ranking` and `Results` from rendering?**
   Streamlit runs `main()` top to bottom, rendering all four `with tab_*:` blocks in sequence. An unhandled `TypeError` inside `with tab_map:` aborts execution before `with tab_rank:` and `with tab_results:` are reached.
2. **Why did Streamlit reload `app/dashboard.py` without reloading `src/care_rca/dashboard_data.py`?**
   Streamlit re-executes the entrypoint script on file changes, whereas normal `import` statements reuse cached modules already loaded in `sys.modules`.
3. **Why is `importlib.reload(care_rca.dashboard_data)` safe here?**
   `care_rca.dashboard_data` holds only stateless pure functions and constant lookup dictionaries, so reloading refreshes signatures cleanly without dropping Streamlit session state.


---

## Task 23 (Part 7 Blinding & Clarity Polish): Uniform Service Naming, Plain Metrics, Fit-All Map

### 1. What was built and which files changed
- [src/care_rca/dashboard_data.py](../src/care_rca/dashboard_data.py):
  - Added `normalize_display_service_name` (strips `ts-` / `-service` and maps `istio-ingressgateway` -> `ingress` with zero collisions across all 140 held-out cases) and `normalize_incident_condition_for_display` so every UI screen and future Part 8 AI prompts use one uniform naming style without altering saved results files.
  - Added `METRIC_PLAIN_NAMES` and `format_plain_metric_list` mapping raw metric columns to plain English (`error codes`, `CPU use`, `memory use`, `disk reads`, `network traffic`, `response latency`).
  - Updated `build_service_map_svg` and `_compute_non_overlapping_coords` (`height=100%`, `preserveAspectRatio="xMidYMid meet"`, staggered multi-row grid) so `"Show all services"` (31–36 nodes) fits completely inside its SVG box.
- [app/dashboard.py](../app/dashboard.py): Applied `normalize_incident_condition_for_display` across all incident views and normalized `true_root_causes` in Reveal; replaced `"marked as failing or slow"` with `"flagged by the selected labels"`, named shifted measurements in plain words inside `Incident Summary`, added the explicit sentence explaining why label flags and strongly abnormal counts differ, and fixed `→` rendering inside `Show details` (`no -&gt;`).
- [tests/test_part7_dashboard.py](../tests/test_part7_dashboard.py): Added `test_uniform_service_naming_across_all_140_incidents_and_reveal_matching` verifying uniform names, zero collisions, clean arrows, plain metric names, and exact root-cause rank match across all 140 incidents.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: API and container cases originally used short service names (`basic`, `ticketinfo`) while microservice/double-root cases used `ts-*-service`, which hinted category before `Reveal`. Normalizing strictly at the shared presentation helper (`dashboard_data.py`) fixes every screen and prepares Part 8 without touching frozen `results/` JSONs.
- **Alternative rejected**: Re-exporting `results/dashboard/` with renamed services, which would violate the display-only constraint ("don't change algorithms, config, rankings or results files").

### 3. How the data flows, in simple English
`app/dashboard.py` passes each loaded incident condition through `normalize_incident_condition_for_display`, which rewrites all service names and link arrows to one consistent short style, translates metric names to plain English, and computes `agreement` before any tab renders. Reveal normalizes `true_root_causes` the same way so highlighted root causes still match the tables and service map identically.

### 4. Commands to test and verify, and observed output
- `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v` -> **`50 passed, 1 deselected in 9.99s`**.
- Live browser screenshots on `http://localhost:8502`: Confirmed uniform short service names on `Incident`, `Service map`, `Ranking`, and `Show details`, clean `→` arrows, plain metric words, separate-count explanation, and full 31-node `"Show all services"` map fitting cleanly inside its frame.

### 5. What could break
- Part 8's prompt builder must reuse `normalize_display_service_name` / `normalize_incident_condition_for_display` / `format_plain_metric_list` so API/container cases cannot leak naming clues into LLM prompts either.

### 6. Three viva questions about this part, with answers
1. **How did you remove category hints from service names without modifying any saved results file or breaking Reveal?**
   We verified across all 140 held-out incidents that stripping `ts-` / `-service` (`ts-basic-service -> basic`) and mapping `istio-ingressgateway -> ingress` produces zero name collisions (`len(raw) == len(normalized)` in every case), then applied `normalize_incident_condition_for_display` purely at read/render time and applied the same normalization to `true_root_causes` on Reveal.
2. **Why can "flagged by the selected labels" differ from "strongly abnormal requests" in the Incident summary?**
   Label flags come directly from the active benchmark/noise/detector trace labels, whereas strongly abnormal count comes from Soft-CARE's continuous historical trace severity score (`evidence >= 0.7`), computed independently of label noise.
3. **Why did `"Show all services"` fit cleanly once `preserveAspectRatio="xMidYMid meet"` and `height="100%"` were added?**
   Without bounding height inside the fixed-height `iframe`, a wide container scaled SVG height beyond the `iframe` viewport; matching `height="100%"` with `viewBox` keeps the entire graph bordered inside its box at any browser width.


---

## Task 24 (Part 8 Foundation): AI Incident Explainer (`fake` Dry-Run Ready + Live `gemini-3.5-flash-lite` Adapter)

### 1. What was built and which files changed
- [pyproject.toml](../pyproject.toml): Added `"google-genai>=2.25.0,<3.0"` (`google-genai-2.34.0` installed cleanly in `.venv`; `pip check` clean).
- [scripts/export_part8_suspect_evidence.py](../scripts/export_part8_suspect_evidence.py): Generated [results/dashboard/suspect_evidence.json](../results/dashboard/suspect_evidence.json) (`1.04 MB`, zero edits to Part 6 or Part 7 files), committed [configs/part8_eval_incidents.json](../configs/part8_eval_incidents.json) (`20` blind stratified incident IDs chosen without touching `reveal_secrets.json`), and created blank [results/part8_human_scoring_sheet.csv](../results/part8_human_scoring_sheet.csv) (`correct, unsupported_claim, useful_next_step, notes`).
- [src/care_rca/explainer.py](../src/care_rca/explainer.py): Implemented `RUNBOOK_NOTES_BY_SIGNAL` (drafted for approval before live use), `build_explainer_context` (Soft-CARE top 3 only + CARE agreement + per-suspect calls, flagged/normal requests, shifted signals, zero-variance history caveat; zero raw large severity figures), `run_fake_explainer`, `run_gemini_explainer` (Interactions API `client.interactions.create(model="gemini-3.5-flash-lite", ...)` guarded by `allow_live_api`), `audit_explanation` (allows negations such as `"not confirmed"` while rejecting false assertions/hallucinations), and `log_action_decision` (`Approve` / `Reject` JSONL log only).
- [app/dashboard.py](../app/dashboard.py) & [README.md](../README.md): Added blinded AI Explainer panel on `Incident` tab (default fake/offline mode clearly labelled as excluded from the `20` scores, closed `"Inspect text sent to the model"` expander, `Approve` / `Reject` local log buttons).
- [scripts/evaluate_part8_explainer.py](../scripts/evaluate_part8_explainer.py) & [tests/test_part8_explainer.py](../tests/test_part8_explainer.py): Added `20`-incident evaluation script (`--mode fake` -> [results/part8_fake_dryrun_eval.json](../results/part8_fake_dryrun_eval.json)) and `5` automated tests covering all `140` incident prompts, blinding, negations vs false claims, blank sheet, and decision logging.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Using `google-genai`'s modern Interactions API (`client.interactions.create`) matches the current `gemini-api-dev` migration rules without legacy `generate_content` or deprecated parameters (`temperature`, `top_p`, `thinking_budget`). Keeping `allow_live_api=False` by default and storing fake runs strictly in `part8_fake_dryrun_eval.json` prevents any live call or score contamination before user approval of runbook notes and `.env` setup.
- **Alternative rejected**: Passing `INC-XXX.json` directly into prompts or embedding a hardcoded runbook table mapped by `fault_type`. Sending full rankings would violate top-3 scoping, and matching by `fault_type` would leak ground truth; matching strictly by observed shifted signal keeps blinding intact.

### 3. How the data flows, in simple English
`export_part8_suspect_evidence.py` summarizes calls, flagged/normal counts, shifted signals, and zero-variance history flags per Soft-CARE top-3 suspect without saving any `case_id` or root cause. `build_explainer_context` formats those blinded clues (and signal runbooks once approved), runs either the fake test explainer or (when approved with `.env`) `gemini-3.5-flash-lite`, checks the text with `audit_explanation`, and lets the operator click `Approve` or `Reject` to append a local log line cleanly without touching any service.

### 4. Commands to test and run, and observed output
- Full test suite (with slow 200-case equivalence test deselected):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`55 passed, 1 deselected in 9.78s`**.
- Fake 20-incident dry-run check (`excluded_from_scores = True`, `0` real API calls):
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_part8_explainer.py --mode fake
  ```
  Observed: **`20/20` audit `PASS`**, written to [results/part8_fake_dryrun_eval.json](../results/part8_fake_dryrun_eval.json); [results/part8_human_scoring_sheet.csv](../results/part8_human_scoring_sheet.csv) remains blank for user scoring.
- Dependency & secret checks: `pip check` -> `No broken requirements found.`; `git log --all -S "AIza"` -> `0` matches; `.env` confirmed gitignored.

### 5. What could break
- Live `gemini-3.5-flash-lite` accuracy and rate limits remain untested until runbook notes are approved and `GEMINI_API_KEY` is placed in `.env` (check free-tier RPM/RPD limits in Google AI Studio beforehand).

### 6. Three viva questions about this part, with answers
1. **Why does the prompt builder strip `max_severity` (like `87,318,409`) and forbid claiming `"confirmed"` or `"probability"`?**
   Raw unscaled products reflect floored standard deviations rather than meaningful human scales, and CARE/Soft-CARE ranks are statistical clues rather than proof. Reporting only `[0..1]` clues, flagged/normal counts, and shifted signals prevents hallucinated confidence.
2. **How did you pick the `20` evaluation incidents without peeking at true root causes?**
   `select_20_blind_eval_incidents` stratified strictly over blind counts (`flagged_requests`, `strongly_abnormal_requests`, `care_agrees_top1`, `noise` / `real_authors` conditions) from `suspect_evidence.json` using seed `2026`, with zero imports or reads of `reveal_secrets.json`.
3. **Why does the claim auditor inspect phrase negations like `"not confirmed"` instead of banning single words?**
   Cautious explanations routinely write `"suspect (not confirmed)"` or `"not a failure probability"`. Using negative-lookbehind regexes flags unqualified positive assertions (`"is confirmed"`, `"proves that"`) while permitting accurate hedged disclaimers.


## Task 25 (Part 8 Refinements): Suspect Clues, Uncomparable Signals, Near-Tie Weak Flag & Full 140x5 Prompt Check

### 1. What was built and which files changed
- [src/care_rca/explainer.py](../src/care_rca/explainer.py): Updated `disk reads` runbook note to user-approved wording (`"Check disk I/O wait, heavy log writing or unexpected file reads; if this signal never varied in history, treat a high score with caution."`), enabled `include_runbook_notes=True` by default, added `abs(score1 - score2) < 0.001` weak-evidence check, added `"could not be compared"` wording when flagged or unflagged requests are absent, and added per-suspect `abnormality_clue>=0.7` request ratio and `strongest_clue_link`.
- [scripts/export_part8_suspect_evidence.py](../scripts/export_part8_suspect_evidence.py): Added Soft-CARE `paper` + logistic (`midpoint=3.5, steepness=2.0`) per-suspect `strong_clue_requests / total_requests`, link-level `strongest_clue_link`, and `signals_comparable` across all `140 x 5` entries while preserving [configs/part8_eval_incidents.json](../configs/part8_eval_incidents.json) unchanged.
- [app/dashboard.py](../app/dashboard.py) & [scripts/evaluate_part8_explainer.py](../scripts/evaluate_part8_explainer.py): Turned approved signal runbook notes on (`include_runbook_notes=True` by default; `--no-runbook-notes` opt-out in evaluator).
- [tests/test_part8_explainer.py](../tests/test_part8_explainer.py): Added tests for the updated `disk reads` note, `"could not be compared"` vs `"none shifted"`, top-2 score gap `< 0.001` weak evidence, prompt-builder signatures/AST having no true-answer input, and all `140 x 5 = 700` prompt leak checks.
- [docs/checklist.csv](../docs/checklist.csv): Reverted Row 16 to `In progress` and updated Rows 14 and 15.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Computing per-suspect clue counts and link-level strongest clues from the exact `paper` Stage 1 + logistic (`midpoint=3.5, steepness=2.0`) scores Soft-CARE uses keeps every clue consistent in `[0, 1]`, explains why Soft-CARE elevates suspects even on unflagged (`0`-label) cases like `INC-012`, and avoids misreporting uncomparable metrics (`normal_requests=0` or `flagged_requests=0`) as `"none shifted"`.
- **Alternative rejected**: Ranking `strongest_clue_link` by `authors` `soft_abn_weight` alone. That mixed noisy `detector_label` flips with unscaled severity sums instead of Soft-CARE's `[0, 1]` telemetry evidence clue.

### 3. How the data flows, in simple English
`export_part8_suspect_evidence.py` computes both Stage 1 profiles (`authors` for calls/flagged counts/shifts and `paper` + logistic for Soft-CARE's `[0, 1]` clues) without touching `configs/part8_eval_incidents.json`. `build_explainer_context` attaches approved runbook notes for observed shifted signals, flags top-2 score gaps below `0.001`, marks missing flagged/normal comparisons `"could not be compared"`, and formats only blinded clues into the prompt.

### 4. Commands to test and run, and observed output
- Export blind suspect evidence (`configs/part8_eval_incidents.json` untouched):
  ```powershell
  .\.venv\Scripts\python.exe scripts/export_part8_suspect_evidence.py
  ```
  Observed: `140/140` exported to [results/dashboard/suspect_evidence.json](../results/dashboard/suspect_evidence.json) (`1.43 MB`; `kept 20 eval IDs unchanged`).
- Fake 20-incident dry-run with runbook notes enabled:
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_part8_explainer.py --mode fake
  ```
  Observed: `20/20` audit `PASS` written to [results/part8_fake_dryrun_eval.json](../results/part8_fake_dryrun_eval.json) (`excluded_from_scores: true`).
- Test suite (`blend_zero_matches_care` deselected):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`56 passed, 1 deselected in 8.84s`** (`test_blend_zero_matches_care_across_all_200_cases` deselected via `-k`).

### 5. What could break
- Live `gemini-3.5-flash-lite` accuracy and free-tier rate limits remain untested until `GEMINI_API_KEY` is placed in `.env`.

### 6. Three viva questions about this part, with answers
1. **Why must unflagged or all-flagged suspects say `"could not be compared"` instead of `"none shifted"`?**
   Shift tests compare flagged requests against unflagged requests; when either group is empty, no test ran, so claiming `"none shifted"` falsely implies telemetry stayed flat.
2. **Why add per-suspect `abnormality_clue >= 0.7` counts and `strongest_clue_link` on top of flagged request counts?**
   Soft-CARE blends trace labels with continuous `paper`-baseline logistic evidence; on incidents with `0` flagged labels (`INC-012`), these telemetry clues explain why Soft-CARE ranked a service and link near the top.
3. **Why did Row 16 move back to `In progress` despite passing all `700` prompt tests?**
   Automated tests only prove the prompt builder takes no true-answer parameter and emits no `case_id`s, `.pkl` paths, or `ts-` prefixes across all `140 x 5` cases; final human inspection of the prompt and live outputs is still required.


## Task 26 (Part 8 Hardening): Per-Incident Checkpointing, Resume, 429 Backoff, and Empty-Answer Failure Handling

### 1. What was built and which files changed
- [src/care_rca/explainer.py](../src/care_rca/explainer.py): Added `EmptyModelResponseError`, `is_rate_limit_error`, optional injectable `client` in `run_gemini_explainer`, and `generated_at_utc` + `latency_seconds` + `model` metadata on returned answers. Kept `EXPLAINER_SYSTEM_INSTRUCTION`, `build_explainer_context`, and `format_explainer_prompt` unchanged.
- [scripts/evaluate_part8_explainer.py](../scripts/evaluate_part8_explainer.py): Refactored evaluation into `run_evaluation` with atomic per-incident JSON saves (`_write_json_atomic`), automatic resume skipping only finished non-empty records, exponential backoff retries on HTTP 429 / rate-limit errors (honoring `"retry in Xs"` hints when given), failure logging under `"failures"` when responses are empty or retries exhaust (exiting non-zero instead of treating empty text as a result), and incremental audit-column updates on [results/part8_human_scoring_sheet.csv](../results/part8_human_scoring_sheet.csv) in live mode.
- [tests/test_part8_explainer.py](../tests/test_part8_explainer.py): Added `test_evaluate_part8_saves_per_incident_resumes_retries_429_and_rejects_empty` using a fake failing client (`429 RESOURCE_EXHAUSTED` retry waits, per-incident save check before incident 2, whitespace-only failure recorded cleanly, and phase-2 resume calling only the failed incident 3).
- [docs/checklist.csv](../docs/checklist.csv): Updated Row 19 with the updated test result (`57 passed, 1 deselected in 26.63s`).

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Free-tier rate limits (`429 RESOURCE_EXHAUSTED`) or transient empty responses can interrupt a 20-call run midway. Atomic checkpointing after every incident plus separating valid `"results"` from `"failures"` guarantees finished API calls are never billed/repeated twice while empty responses are retried cleanly on resume.
- **Alternative rejected**: Storing empty strings inside `"results"` with a `"pass": false` flag. Keeping `"results"` strictly for valid non-empty model outputs prevents accidental scoring or resume skipping of blank outputs.

### 3. How the data flows, in simple English
For each of the 20 committed IDs in order, `run_evaluation` checks whether the output file already holds a finished non-empty answer for `(incident_id, condition_id)`. If yes, it reuses that saved entry; otherwise it calls the explainer with bounded exponential backoff on rate-limit errors, raises on empty text, records `model`, `generated_at_utc`, and `latency_seconds`, and atomically writes the checkpoint JSON (and CSV audit columns in live mode) immediately after each incident.

### 4. Commands to test and run, and observed output
- Test suite (`blend_zero_matches_care` deselected):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`57 passed, 1 deselected in 26.63s`** (`test_blend_zero_matches_care_across_all_200_cases` deselected via `-k`).
- Checkpoint + resume check in fake mode (0 real API calls):
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_part8_explainer.py --mode fake --no-resume; .\.venv\Scripts\python.exe scripts/evaluate_part8_explainer.py --mode fake
  ```
  Observed: Run 1 wrote `20/20 results (0 failures)` with `model=fake_offline_tester`, `time=...`, `0.0s`; Run 2 printed `resumed (model=fake_offline_tester, audit=PASS)` for all 20 without repeating work.

### 5. What could break
- If a persistent quota cap (`0` remaining daily requests) rejects all `max_retries + 1` attempts on an incident, that incident stays in `"failures"` and the script exits `1` after saving finished items so you can resume later once quota resets.

### 6. Three viva questions about this part, with answers
1. **Why write checkpoints to `.tmp` and swap with `Path.replace` after every incident?**
   A crash during `write_text` can leave half-written invalid JSON; writing a sibling temp file and atomically replacing preserves the previous valid checkpoint until the new file is complete.
2. **Why reject empty or whitespace responses inside both `run_gemini_explainer` and `_call_with_rate_limit_retries`?**
   If an SDK response returns empty `output_text` cleanly without throwing, failing early prevents saving a blank string as a finished result and guarantees resume will re-query that incident.
3. **Why did you inject `client` and `sleep_fn` for tests instead of sleeping real seconds?**
   Injecting a fake failing client and `sleep_log.append` verifies backoff intervals (`[3.0, 4.0]`), per-incident saving, and resume behavior deterministically offline in milliseconds without touching live API quota.


## Task 27 (Part 8 Audit & Prompt Fix): Live `INC-002` False Disagreement Finding

### 1. What happened, what was built, and which files changed
- **Observed live failure recorded**: On the user's first single live Gemini test on `INC-002` (`0% noise`, not one of the `20` evaluation incidents), the model claimed CARE at `#2` for `route-plan` `"disagrees with Soft-CARE on the top ranking"`. That claim was **false** (both CARE and Soft-CARE rank `travel-plan` at `#1` and `route-plan` at `#2`), and **the automated audit (`audit_explanation`) missed it** because it did not cross-check disagreement wording against `care_agrees_top1` and per-suspect CARE vs Soft-CARE ranks.
- [src/care_rca/explainer.py](../src/care_rca/explainer.py):
  - Prompt (`format_explainer_prompt`) + context (`build_explainer_context`): Added explicit per-suspect rank agreement (`same position as Soft-CARE` vs `differs from Soft-CARE #k`) via `same_position_as_care` so the model never has to infer equality mentally.
  - System instruction (`EXPLAINER_SYSTEM_INSTRUCTION`): Added Rule 6 requiring the model to call something a disagreement only when the given CARE and Soft-CARE ranks actually differ, and not to suggest a signal-specific check for a suspect whose signals did not shift or could not be compared unless explicitly labelled as a general check.
  - Claim audit (`audit_explanation`): Added Step 5 false-disagreement detection across sentence clauses, rejecting un-negated disagreement claims about `"the top ranking"` / `#1` when `care_agrees_top1` is `True`, or about any suspect whose CARE rank equals its Soft-CARE rank (while still allowing negated phrasing like `"do not disagree"`).
- [tests/test_part8_explainer.py](../tests/test_part8_explainer.py): Added `test_audit_flags_false_disagreement_and_prompt_states_same_position` testing both un-backticked and backticked forms of the `INC-002` false sentence (`"CARE at #2 for route-plan disagrees with Soft-CARE on the top ranking"`), prompt agreement phrasing, and negated phrasing.
- [docs/checklist.csv](../docs/checklist.csv): Updated Rows `15`, `19`, and `20`.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Both stating rank agreement per suspect explicitly in the prompt AND verifying disagreement clauses deterministically in `audit_explanation` attacks the failure at both generation time (reducing LLM comparison mistakes) and post-check time (catching false claims if the LLM still slips).
- **Alternative rejected**: Only updating the system instruction without updating the audit. Relying on LLM instruction compliance alone already let the false `INC-002` disagreement pass; deterministic audit rules catch it reliably.

### 3. How the data flows, in simple English
For each top-3 suspect, `format_explainer_prompt` writes whether CARE puts it in the exact same position (`same position as Soft-CARE`) or a different rank (`differs from Soft-CARE #k`). Rule 6 instructs the model to respect those rank labels and avoid unshifted signal-specific checks unless marked general. Afterward, `audit_explanation` scans every sentence for un-negated disagreement claims and flags them in `unsupported_claims` if CARE actually agrees at `#1` or on the named service.

### 4. Commands to test and run, and observed output
- Test suite (`blend_zero_matches_care` deselected):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`58 passed, 1 deselected in 9.37s`** (`test_blend_zero_matches_care_across_all_200_cases` deselected via `-k`).
- Fake 20-incident dry-run with updated prompt:
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_part8_explainer.py --mode fake --no-resume
  ```
  Observed: **`20/20` audit `PASS` (`0` failures)** saved to [results/part8_fake_dryrun_eval.json](../results/part8_fake_dryrun_eval.json).
- Secret & ignore check (without reading or printing `.env`):
  ```powershell
  git check-ignore -v .env; git ls-files .env
  ```
  Observed: `.gitignore:3:.env	.env`, empty `git ls-files .env` output (`.env` is ignored and untracked).

### 5. What could break
- Unusual paraphrases of disagreement (e.g., `"mismatch between the rankings"` without `"disagree"`/`"conflict"`/`"differs from CARE"`) may need additional audit patterns if seen during the 20-incident live evaluation.

### 6. Three viva questions about this part, with answers
1. **Why did the first live Gemini call make a false disagreement error on `route-plan` when `CARE rank #2` was right in the prompt?**
   Small language models sometimes misread rank context (`CARE #2` alongside Soft-CARE `#2` vs CARE's overall agreement line) and confuse `#2` with disagreement. Stating `CARE rank #2, same position as Soft-CARE` removes arithmetic/comparison burden.
2. **How does the audit avoid breaking genuine disagreement explanations or negated phrases like `"do not disagree"`?**
   Each sentence containing `disagree`/`conflict`/`differs from CARE` is checked for a preceding negation window (`not`/`no`/`do not`/`does not`), and only flagged when `care_agrees_top1` is true for top-scope claims or all mentioned top-3 suspects share equal CARE and Soft-CARE ranks.
3. **Why keep the rule allowing signal checks if labelled as `"general check"` when signals could not be compared?**
   For suspects with `0` flagged or `0` normal traces, telemetry shifts could not be tested, so claiming a fault came from e.g. CPU/latency would invent evidence; labelling a fallback inspection step as a general read-only check preserves honesty without leaving the operator empty-handed.


## Task 28 (Part 8 Final Pre-Freeze Fixes): Clause-Scoped Negation Audit & Rule 8 Check Specificity

### 1. What happened, what was built, and which files changed
- **Observed second live test feedback (`INC-002`, `0% noise`, outside the `20` eval cases)**: Ranks were accurate, and the audit flagged `"failure probability"` inside a negated phrase (earlier lookbehind only accepted `"not "` or `"not a "` directly before it), while suggested checks stopped naming specific suspects/links.
- [src/care_rca/explainer.py](../src/care_rca/explainer.py):
  - Generalized Step 2 in `audit_explanation` using clause-local negation scoping (`clause_boundary_pattern` + `clause_negation_pattern`) so negated phrases like `"not proof or failure probability"`, `"never as proof or a failure probability"`, and `"neither proof nor failure probability"` pass cleanly, while un-negated or contrastive claims (`"... high failure probability"`, `"Evidence is not proof, but `travel-plan` has a 90% failure probability"`) still fail.
  - Updated `EXPLAINER_SYSTEM_INSTRUCTION` Rule 8 requiring each proposed read-only check to name its suspect and strongest-clue link (when given), and allowing signal-specific checks only for suspects whose signals shifted (otherwise labelled explicitly as a general check). Prompt and system instruction are now frozen for the 20-incident run.
- [tests/test_part8_explainer.py](../tests/test_part8_explainer.py): Added `test_audit_accepts_multiword_negated_probability_and_rejects_real_claims` checking both accepted negated phrasing and rejected affirmative/contrastive overclaims plus Rule 8 text.
- [docs/checklist.csv](../docs/checklist.csv): Updated Rows `15` and `19`.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Splitting by punctuation/contrastive conjunctions (`but`, `however`, commas, colons, sentence breaks) lets multi-word negations like `"not proof or failure probability"` scope accurately inside their clause without accidentally exempting a later positive overclaim in the same sentence.
- **Alternative rejected**: Whitelisting `"not proof or failure probability"` as a literal substring. A literal exception would miss minor grammatical variations like `"not proof or a failure probability"` or `"neither proof nor failure probability"`.

### 3. How the data flows, in simple English
When `audit_explanation` scans an output, each matched overclaim (`is confirmed`, `proves that`, `proof that`, `definitely caused`, `% probability`, `failure probability`) checks the local clause slice between the last boundary (`.,:;!?\n()[]` or `but`/`however`/`though`/`yet`/`while`) and the match; if a negation word (`not`, `no`, `never`, `neither`, `nor`, `without`, `instead of`, `rather than`) appears inside that local clause, it is allowed, otherwise it is flagged. `EXPLAINER_SYSTEM_INSTRUCTION` Rule 8 pairs with this to ensure each read-only check names the target suspect and link.

### 4. Commands to test and run, and observed output
- Test suite (`blend_zero_matches_care` deselected):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`59 passed, 1 deselected in 25.89s`** (`test_blend_zero_matches_care_across_all_200_cases` deselected via `-k`).
- Fake dry-run & 20 eval IDs check:
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_part8_explainer.py --mode fake --no-resume; git diff configs/part8_eval_incidents.json
  ```
  Observed: **`20/20` audit `PASS` (`0` failures)** saved to [results/part8_fake_dryrun_eval.json](../results/part8_fake_dryrun_eval.json); `git diff configs/part8_eval_incidents.json` empty.

### 5. What could break
- Unusual non-standard negation structures spanning across a comma or semicolon (unlikely in concise bulleted output) could still trigger a false audit warning, which stays easy to inspect in `"unsupported_claims"`/`"overclaims"`.

### 6. Three viva questions about this part, with answers
1. **Why did `"not proof or failure probability"` fail the original fixed-width lookbehind regex?**
   Python's `re` module requires fixed-length lookbehinds, which only matched `"not "` or `"not a "` directly adjacent to `"failure probability"`; inserting `"proof or "` shifted the negation outside the lookbehind.
2. **How do you prevent a negation early in a sentence from hiding a real overclaim after `"but"`?**
   Splitting the prefix before each match on punctuation and contrastive conjunctions (`but`, `however`, `though`, `yet`) restricts negation scope strictly to the local subclause containing the phrase.
3. **Why freeze the prompt and `EXPLAINER_SYSTEM_INSTRUCTION` right before the 20-incident run?**
   Changing prompts midway across the 20 evaluation cases would make human scores (`correct`, `unsupported_claim`, `useful_next_step`) non-comparable across early and later incidents.


## Task 29 (Part 8 Live Evaluation): 20-Incident `gemini-3.5-flash-lite` Run Completed

### 1. What was built and which files changed
- [results/part8_explainer_live_eval.json](../results/part8_explainer_live_eval.json): Executed the frozen 20-incident live evaluation using `gemini-3.5-flash-lite` (`--mode gemini --allow-live-api`). All `20/20` calls succeeded with `0` API/empty failures (`2m29s` total, including rate-limit retries handled automatically on `INC-073` `34.785s` and `INC-023` `61.626s`). No answers were deleted or regenerated.
- [results/part8_human_scoring_sheet.csv](../results/part8_human_scoring_sheet.csv): Updated only `auto_audit_status` and `auto_unsupported_claims`; left all four human grading columns (`correct`, `unsupported_claim`, `useful_next_step`, `notes`) completely blank for manual scoring against [docs/part8_scoring_rules.md](../docs/part8_scoring_rules.md).
- [docs/checklist.csv](../docs/checklist.csv): Updated Rows `14`, `15`, `16`, and `20` to reflect the completed 20-incident live outputs pending human grading.

### 2. Audit breakdown & why `5/20` triggered automated audit warnings
- **Summary counts**: `20/20` succeeded, `0` failed, `15/20` passed the automated audit (`PASS`), `5/20` (`INC-136`, `INC-029`, `INC-131`, `INC-123`, `INC-052`) flagged `FAIL` in `auto_audit_status`.
- **Cause of all 5 automated `FAIL` flags (audit false positives, preserved unedited)**:
  1. On `INC-136`, `INC-029`, `INC-131`, `INC-123`, and `INC-052` (`#2`/`#3` bullets), the model placed bullets like `**CARE Rank Agreement:** Disagreement (Soft-CARE ranks it #3, while CARE ranks it #8)` or `Disagreement exists` on their own indented line without repeating the service name on that line. Because `audit_explanation` splits per line, `not mentioned_diff` caused it to misread a #2/#3 disagreement bullet as a false #1 disagreement.
  2. On `INC-052` suspect `#1` (`station`), the model wrote `(no rank disagreement)`, where `"rank "` sat between `"no "` and `"disagreement"`.
  - **Overclaims (`0/20`), blinding violations (`0/20`), missing caveats (`0/20`), ungrounded large numbers (`0/20`):** zero flagged across all `20` live outputs.

### 3. How the data flows, in simple English
Before calling the API, `docs/part8_scoring_rules.md` was committed and pushed. `evaluate_part8_explainer.py --mode gemini --allow-live-api` then sent each of the 20 blinded prompts (from `suspect_evidence.json`) to `gemini-3.5-flash-lite`, retried rate-limited calls, audited each output, saved each finished result incrementally to `part8_explainer_live_eval.json`, and updated `auto_audit_status` in `part8_human_scoring_sheet.csv` while keeping human scoring columns blank.

### 4. Commands to run and observed output
- Run live 20-incident evaluation (outside sandbox for HTTPS API access):
  ```powershell
  .\.venv\Scripts\python.exe scripts/evaluate_part8_explainer.py --mode gemini --allow-live-api
  ```
  Observed: `20/20` succeeded (`0` failures), `15/20` audit `PASS`, `5/20` audit `FAIL`; saved to [results/part8_explainer_live_eval.json](../results/part8_explainer_live_eval.json).
- Verify `.env` ignore/untracked status (without reading `.env`):
  ```powershell
  git check-ignore -v .env; git ls-files .env
  ```
  Observed: `.gitignore:3:.env	.env` and empty `git ls-files .env`.

### 5. What could break / next human action
- Automated `audit_explanation` does not carry Markdown suspect heading context across indented child bullet lines, causing false disagreement flags on multi-line suspect bullets; human review in `results/part8_human_scoring_sheet.csv` provides the authoritative verdict without modifying the frozen live outputs.

### 6. Three viva questions about this part, with answers
1. **Why freeze `docs/part8_scoring_rules.md`, prompts, system instruction, and the 20 IDs *before* running the live API calls?**
   Pre-registering evaluation items and scoring definitions avoids post-hoc metric or prompt cherry-picking after seeing live model outputs.
2. **Why did `INC-073` take `34.8s` and `INC-023` take `61.6s` while other incidents took `~2.5-3.4s`?**
   Free-tier rate limits (`429`) triggered the script's backoff/retry handler cleanly without failing the run or losing prior incidents.
3. **Why did `correct` in the human scoring sheet measure Soft-CARE more than the LLM?**
   The model is strictly constrained never to reorder suspects and only explain Soft-CARE's top-3 ranking; therefore whether #1 matches the true root cause depends primarily on Soft-CARE's ranking accuracy, while `unsupported_claim` and `useful_next_step` measure the LLM's faithfulness and usefulness.


## Task 30 (Part 8 Evaluation Results): 20-Incident Human Scoring & Audit Comparison

### 1. What was recorded and which files changed
- [results/part8_human_scoring_sheet.csv](../results/part8_human_scoring_sheet.csv): Filled in two committed steps without changing any saved live answer, prompt, or eval ID:
  - **Step 1 (committed & pushed at `55e298a` before reading `reveal_secrets.json`)**: Recorded blind `unsupported_claim`, `useful_next_step`, and `notes` verdicts (`6 yes / 14 no` for `unsupported_claim`; `20 yes / 0 no` for `useful_next_step`, noting the low bar where many checks repeat runbook notes).
  - **Step 2 (this commit)**: Filled `correct` using [docs/part8_scoring_rules.md](../docs/part8_scoring_rules.md) against `results/dashboard/reveal_secrets.json`.
  - **Attribution**: Scoring was AI-assisted (Claude reviewed the answers) and the user made the final decisions.
- [tests/test_part8_explainer.py](../tests/test_part8_explainer.py): Updated `test_committed_20_eval_incidents_scoring_sheet_and_fake_dryrun_pass_audit` to assert valid `"yes"`/`"no"` verdicts across all 20 rows while keeping fake dry-runs excluded (`59 passed, 1 deselected in 20.10s`).
- [docs/checklist.csv](../docs/checklist.csv): Updated Rows `14`, `15`, `16`, and `19`.

### 2. Totals, Label-Setting Breakdown, and Audit Gaps
- **Column totals across the 20 evaluation incidents:**
  - `correct`: **`5 yes` / `15 no`** (`25%`; reflects Soft-CARE's `#1` suspect accuracy on the stratified set, where weak/disagree cases were deliberately oversampled)
  - `unsupported_claim`: **`6 yes` / `14 no`** (`INC-029`, `INC-022`, `INC-075`, `INC-064`, `INC-006`, plus minor `INC-099`; loose wording noted on `INC-012`)
  - `useful_next_step`: **`20 yes` / `0 no`** (low bar: many checks repeat the matched signal runbook notes)
- **`correct` breakdown by label setting (`condition_id`):**
  - `clean_0`: **`3 / 9`** (`INC-136`, `INC-029`, `INC-131` correct)
  - `noise_20`: **`1 / 4`** (`INC-064` correct)
  - `noise_30`: **`0 / 4`**
  - `real_authors`: **`1 / 3`** (`INC-137` correct)
- **Automated audit vs human findings:**
  - The audit's **`5` failures** (`INC-136`, `INC-029`, `INC-131`, `INC-123`, `INC-052`) were **false disagreement alarms** (line-split check missed indented suspect headings or `"no rank disagreement"`).
  - The automated audit **missed the real errors** in **`INC-029`**, **`INC-022`**, **`INC-075`**, **`INC-064`**, and **`INC-006`** (for example invented `"baseline never varied"` / `"low-variance request distribution"`, reversed `"did not shift"` claim on `price`, wrong count scope on `INC-075`, and assuming unmentioned baselines varied normally).

### 3. How the evaluation workflow completed, in simple English
First, blinded faithfulness and usefulness were judged strictly against the text sent to `gemini-3.5-flash-lite`, committed, and pushed without opening `reveal_secrets.json`. Only then was `reveal_secrets.json` opened to check whether the `#1` ranked service matched a true root cause (`correct`). Comparing the manual verdicts against the regex audit showed regexes cannot catch semantic paraphrases such as invented variance assumptions or missed per-suspect shifts.

### 4. Commands run and observed output
- Scoring summary check:
  ```powershell
  .\.venv\Scripts\python.exe -c "import csv; from collections import Counter, defaultdict; ..."
  ```
  Observed: `correct -> yes: 5 no: 15`, `unsupported_claim -> yes: 6 no: 14`, `useful_next_step -> yes: 20 no: 0`, `correct by condition_id: {'clean_0': '3/9', 'noise_20': '1/4', 'noise_30': '0/4', 'real_authors': '1/3'}`.
- Test suite (`blend_zero_matches_care` deselected):
  ```powershell
  .\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v
  ```
  Observed: **`59 passed, 1 deselected in 20.10s`**.

### 5. What could break
- Relying on regex-only claim auditing in production would miss subtle hallucinations (`INC-029`, `022`, `075`, `064`, `006`) while triggering false disagreement warnings (`5/20`), confirming human review remains essential.

### 6. Three viva questions about this part, with answers
1. **Why were `unsupported_claim` and `useful_next_step` committed and pushed before opening `reveal_secrets.json`?**
   Seeing the true root cause first creates hindsight bias when judging whether an explanation hallucinated evidence or gave a sensible verification check; git-committing Step 1 first proves blind grading.
2. **Why did `correct` only reach `5/20` while `useful_next_step` reached `20/20`?**
   The 20 evaluation cases intentionally oversampled weak-flag, 20–30% noisy, and method-disagreement cases to stress explanations (so Soft-CARE `#1` was often wrong), whereas `useful_next_step` only required one read-only suspect-grounded check, often echoing the provided runbook hint.
3. **What does the mismatch between the regex audit (`5` false alarms, `5` missed hallucinations) teach about evaluating LLM explainers?**
   Simple regex rules guard against known overclaim patterns (`confirmed`, huge numbers, blinding leaks), but semantic errors (inventing baseline stability or misreading `"none"` across suspect vs incident scope) require structured claim verification or human evaluation.


## Task 31 (Post-Part 8 Verification): Top-3 Caveat, Fresh-Clone README Audit, & Git History Secret Scan

### 1. What was built, tested, and which files changed
- [docs/build_log.md](../docs/build_log.md): Documented that the `20` Part 8 evaluation incidents were stratified and weighted toward hard/stress cases (weak flags, method disagreement, and 20–30% label noise), so **`correct = 5/20`** (`25%`) is **not** Soft-CARE's overall held-out accuracy (**`82.6%`** R@1 at `0%` noise and **`66.6%`** R@1 averaged over all six noise levels across all `132` single-root held-out cases in [results/part6_heldout_tables.md](../results/part6_heldout_tables.md#L5-L11) / [results/part6_heldout_results.json](../results/part6_heldout_results.json)). Across those same `20` stress-weighted incidents, a true root cause appeared in Soft-CARE's **top 3** suspects for **`9/20`** cases (`INC-075`, `INC-022`, `INC-099`, `INC-136`, `INC-029`, `INC-131`, `INC-064`, `INC-100`, `INC-137`).
- **Fresh-clone test findings (cloned `origin/main` into `scratch/fresh_clone`, zero files copied from main workspace):**
  1. **Missing clone step:** `README.md` started at `.venv` creation without `git clone` / `cd`.
  2. **`python -m venv .venv` failed during install:** Default `python` on `PATH` is `Python 3.13.7` (and `py -3.11` is unregistered), causing `pip install -e ".[dev]"` to fail with `ERROR: Package 'care-rca' requires a different Python: 3.13.7 not in '<3.12,>=3.11'`. Creating `.venv` explicitly with Python 3.11.9 allowed `pip install -e ".[dev]"` to succeed cleanly.
  3. **Test run in fresh clone:** `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v` finished with **`51 passed, 8 skipped, 1 deselected in 29.62s`** (skipping `6` `reference_care/` tests and `2` `data/raw/A/` tests cleanly).
  4. **Export commands in `README.md` failed without raw data:** Both `scripts/export_dashboard_data.py` and `scripts/export_part8_suspect_evidence.py` exited `1` with `FileNotFoundError: 'data\\raw\\A\\microservice\\test\\user_abort_1011.pkl'` because `data/raw/` is excluded from Git while pre-exported `results/dashboard/*.json` are already committed.
  5. **Dashboard startup:** Starting Streamlit directly from the fresh clone (`.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py --server.port 8509 --server.headless true`) served HTTP `200` on both `/_stcore/health` (`200 ok`) and `/` (`200`) with zero copied files.
- [README.md](../README.md): Fixed all gaps above (`git clone`, explicit Python 3.11 `.venv` creation, direct `.\.venv\Scripts\python.exe` usage, expected `51 passed, 8 skipped` fresh-clone test behavior, direct Streamlit launch before optional raw-data export, and `--mode gemini --allow-live-api`).
- **Git history secret scan & decision log inspection:** Verified across all `34` commits in Git history that `.env` was never committed (`0` commits), `.env` is ignored (`.gitignore:3:.env`) and untracked, `0` real API keys or private keys appear in any commit, and inspected [results/part8_action_decisions.jsonl](../results/part8_action_decisions.jsonl) (`2` lines, untouched).
- [docs/checklist.csv](../docs/checklist.csv): Updated Row `18` (`In progress` — fixed `README.md` after recording fresh-clone failures; awaiting clean re-run on updated `README.md` to mark `Done`) and Row `20` (`Done`).

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Following only `README.md` in an isolated clone with zero copied files surfaced real environment/path assumptions (`python` 3.13 vs 3.11 and raw-data export before Streamlit) that would block a fresh user or grader.
- **Alternative rejected**: Only editing `README.md` by inspection or copying `data/raw/` into the clone, which would have hidden those failures.

### 3. How the data flows, in simple English
On a fresh clone, only code, configs, tests, and pre-exported `results/dashboard/*.json` payloads exist (`data/raw/A/` and `.env` are excluded from Git). Using Python 3.11 installs `care-rca` cleanly, runs the 51 non-raw unit tests, and lets Streamlit launch straight off `results/dashboard/`, while full `.pkl` re-export requires extracting Zenodo `A.zip` first.

### 4. Commands to verify and observed output
- Whole Git history secret scan (without reading `.env`):
  ```powershell
  git rev-list --all | Measure-Object -Line; git log --all --full-history -- .env; git log --all -G "AIza[0-9A-Za-z_-]{20,}" --oneline; git log --all -G "GEMINI_API_KEY\s*=\s*[A-Za-z0-9_-]{20,}" --oneline; git log --all -G "-----BEGIN .*PRIVATE KEY-----" --oneline; git check-ignore -v .env; git ls-files .env
  ```
  Observed: `34` commits scanned, `.env` history empty, `AIza` regex empty, private-key regex empty, `GEMINI_API_KEY=` matched only placeholder `README.md:41:GEMINI_API_KEY=your-key-from-google-ai-studio` in `09b8bdf` (plus `test-only-dummy` in `tests/test_part8_explainer.py`), `.gitignore:3:.env`, empty `git ls-files .env`.
- Fresh-clone tests & dashboard health check: `51 passed, 8 skipped, 1 deselected in 29.62s`; Streamlit `health=200 ok | root=200`.

### 5. What could break
- Because `README.md` was updated *after* running the fresh clone on commit `8eb02b1`, one quick fresh clone after this push is needed to confirm the edited README end-to-end before marking checklist Row 18 `Done`.

### 6. Three viva questions about this part, with answers
1. **Why is `correct = 5/20` on the Part 8 evaluation set much lower than Soft-CARE's held-out `R@1` (`82.6%` at `0%` noise; `66.6%` averaged over six noise levels)?**
   The 20 Part 8 cases were deliberately stratified to oversample weak-flag (`INC-012`), method-disagreement, and 20–30% noisy conditions to stress explanation behavior; a true cause still appeared in the top 3 for `9/20` of those hard cases.
2. **Why can Streamlit start cleanly on a fresh clone even though `data/raw/` is missing?**
   All dashboard JSON payloads (`results/dashboard/incident_index.json`, `incidents/*.json`, `suspect_evidence.json`, `reveal_secrets.json`) were pre-exported and committed in `results/`, so the UI never reads raw `.pkl` files at runtime.
3. **Why did `git log --all -G "GEMINI_API_KEY=..."` match commit `09b8bdf` when no real key was ever committed?**
   `README.md` includes the documentation placeholder `GEMINI_API_KEY=your-key-from-google-ai-studio`, and `.env` itself shows zero commits across all `34` revisions (`git log --all --full-history -- .env`).


## Task 32 (Fresh-Clone Verification on Updated `README.md` & Number Provenance)

### 1. What was verified and which files changed
- [docs/build_log.md](../docs/build_log.md): Corrected Task 31 (`82.6%` R@1 at `0%` noise and `66.6%` R@1 averaged over six noise levels in `results/part6_heldout_tables.md` and `results/part6_heldout_results.json`, committed & pushed at `7f94bc9`) and documented the end-to-end fresh-clone verification on commit `7f94bc9`.
- [docs/checklist.csv](../docs/checklist.csv): Marked Row `18` (`Run from a fresh clone using the README`) **`Done`**.
- **Fresh-clone verification on commit `7f94bc9` in empty `%TEMP%\sc_verify\Soft-CARE-` (zero copied files):**
  1. `git clone https://github.com/Hitesh-kumar06/Soft-CARE-.git` -> checked out `7f94bc9ced853bc777148fa05af48bd37e63dbf3`.
  2. `& "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe" -m venv .venv` -> `Python 3.11.9`, `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` -> exit code `0` (`care-rca-0.1.0` + dependencies installed cleanly).
  3. `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -v` -> exit code `0` (**`51 passed, 8 skipped, 1 deselected in 21.66s`**).
  4. `.\.venv\Scripts\python.exe -m streamlit run app/dashboard.py --server.port 8510 --server.headless true` -> exit code `0` (**`health=200 ok | root=200`**).

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Cloned into a short `%TEMP%\sc_verify\` path because a deeply nested `.gemini/.../scratch/...` path exceeded Windows `MAX_PATH` (`WinError 206`) on Streamlit's bundled sample skill directory inside `.venv`. Zero files were copied from the project workspace.
- **Alternative rejected**: Reusing the old clone folder or enabling git/filesystem symlinks instead of verifying the updated `README.md` from an empty directory.

### 3. How the fresh clone runs, in simple English
A fresh user clones the GitHub repository, creates a Python 3.11 `.venv` using the exact `README.md` command, installs `care-rca` and test tools cleanly, runs `pytest` (`51` core tests pass while `8` raw-data/reference-repo tests skip cleanly), and opens Streamlit directly off the committed `results/dashboard/*.json` payloads.

### 4. Commands run and observed output
- Clone + setup (`7f94bc9`): `Python 3.11.9`, `Successfully installed ... care-rca-0.1.0` (exit `0`).
- Tests: `51 passed, 8 skipped, 1 deselected in 21.66s` (exit `0`).
- Dashboard probe: `health=200 ok | root=200` (`Uvicorn server started on :::8510`, exit `0`).

### 5. What could break
- Users installing into paths longer than `~85` characters on Windows without `LongPathsEnabled` can hit `WinError 206` inside `streamlit`'s deep asset paths.

### 6. Three viva questions about this part, with answers
1. **Why did `pytest` skip `8` tests on the fresh clone even though all `51` active unit tests passed?**
   `data/raw/A/` (`.pkl` traces) and `reference_care/` (authors' repo) are gitignored; tests that verify equivalence against those external directories skip automatically with explicit reasons when absent.
2. **Why did a deeply nested `.venv` trigger `WinError 206` during `pip install` while `%TEMP%\sc_verify\Soft-CARE-` succeeded?**
   Windows enforces a 260-character path limit by default unless `LongPathsEnabled` is turned on in the registry, and `streamlit` bundles deeply nested skill asset directories.
3. **Why re-test the updated `README.md` in an empty folder after fixing it rather than marking Row 18 `Done` immediately?**
   Checklist Rule 4 requires the check to pass *after* the final edit before changing status to `Done`, ensuring the documented instructions genuinely work end-to-end.


## Task 33 (User Browser & AI Reviewer Sign-Off): Checklist Rows 13, 16, and 17 Marked `Done`

### 1. What was recorded and which files changed
- [docs/checklist.csv](../docs/checklist.csv): Marked Rows `13`, `16`, and `17` **`Done`** with exact manual/reviewer evidence; changed nothing else.
  - **Row 13 (`Keep the true root cause hidden until Reveal`):** You verified in your browser across three incidents that the true cause stayed hidden until `Reveal` and hid again after switching incidents.
  - **Row 16 (`Never receive the true root cause`):** You confirmed the model text showed no true cause, and an AI reviewer checked the agent code and all `20` saved prompts ([results/part8_explainer_live_eval.json](../results/part8_explainer_live_eval.json)).
  - **Row 17 (`Change no system and wait for approval`):** You verified `Approve`/`Reject` only logged locally ([results/part8_action_decisions.jsonl](../results/part8_action_decisions.jsonl)), and an AI reviewer checked the agent code.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Per `AGENTS.md` Checklist Rule 4, Rows `13`, `16`, and `17` remained `In progress` until you completed the browser switching, prompt inspection, and `Approve`/`Reject` checks yourself.
- **Alternative rejected**: Marking user-verified checklist items `Done` earlier based solely on automated tests.

### 3. How the verification works, in simple English
Browser checks verified live Streamlit state resets `Reveal` on incident switch, while independent review of the agent code and all 20 saved prompts confirmed read-only behavior and zero leaked ground-truth labels.

### 4. Check command and expected output
- Verify checklist CSV parses cleanly with 21 data rows and updated statuses:
  ```powershell
  .\.venv\Scripts\python.exe -c "import csv; r=list(csv.DictReader(open('docs/checklist.csv', encoding='utf-8'))); print([(i+1, x['The final project should'], x['Status']) for i, x in enumerate(r) if i+1 in (13, 16, 17)])"
  ```
  Expected output: Rows `13`, `16`, and `17` all report `Done`.

### 5. What could break
- Only updating docs leaves all code, prompts, tests, and saved evaluation outputs untouched; future UI changes to incident selection should still keep resetting `Reveal` state cleanly.

### 6. Three viva questions about this part, with answers
1. **How does the dashboard ensure switching incidents never leaves the previous incident's true root cause revealed?**
   The `Reveal` checkbox/toggle is keyed per `incident_id` (and isolated from `incident_index.json` / `incidents/INC-*.json`), so switching to another incident resets to unrevealed by default.
2. **Why require both automated prompt tests (`140 x 5`) and manual inspection of the `20` live prompts before closing Row 16?**
   Tests confirm absence of `case_id`s, `.pkl` paths, `ts-` prefixes, and true-answer parameters, while human/reviewer inspection confirms no subtle indirect hint or prompt phrasing leak entered the live requests.
3. **Why does the AI explainer stop at writing `Approve`/`Reject` to `results/part8_action_decisions.jsonl`?**
   Root-cause suggestions are probabilistic clues (`5/20` `#1` accuracy on hard eval cases), so autonomous remediation would be unsafe; logging decisions read-only keeps a human engineer in full control.


## Task 34 (Research README Rewrite & Held-Out Top-1 Chart)

### 1. What was built and which files changed
- [scripts/plot_heldout_top1_chart.py](../scripts/plot_heldout_top1_chart.py): Added a CPU-only Pillow chart generator reading [results/part6_heldout_results.json](../results/part6_heldout_results.json) directly to plot Single-Root Top-1 Recall across `0%`–`30%` noise (`Plain SBFL`, `CARE (blend=0)`, `Soft-CARE (blend=0.25)`, and `Severity only (blend=1, ignores labels)`) and highlight the Holm-significant `30%` gain (`33.6%` vs `24.2%`, `Holm p = 0.00030`).
- [docs/images/top1_vs_noise.png](../docs/images/top1_vs_noise.png): Generated `1200 x 680` anti-aliased PNG chart from the saved held-out results.
- [docs/images/dashboard.png](../docs/images/dashboard.png): Saved user's browser screenshot (`1024 x 489`, showing `INC-001`, `0%` noise clean `dataset_label` run).
- [README.md](../README.md): Rewrote as a modest, source-grounded research README with all `9` sections, a factual comparison table (`Plain SBFL` vs. `CARE` vs. `Soft-CARE`), Mermaid pipeline diagram, verified IEEE TSE publication metadata (Crossref DOI `10.1109/TSE.2025.3645143`, Vol. `52`, No. `2`, pp. `691–715`, Feb. `2026`), Zenodo record `20416438` own metadata (*CARE Experimental Dataset Mirror*, Panahandeh), secondary `R@3` / `R@5` / `MAR` averages with unadjusted p-values, plain limitations (including `<= 11%` real-detector Top-1 and experimental AI explainer errors), relative links only, and verified setup steps.
- [docs/checklist.csv](../docs/checklist.csv) left unchanged as instructed; changes not pushed pending user approval.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Using `Pillow` (already installed in `.venv` via `streamlit`) avoided modifying `pyproject.toml` while producing a crisp, reproducible PNG chart directly from `results/part6_heldout_results.json` on CPU.
- **Alternative rejected**: Adding `matplotlib` to `pyproject.toml` or embedding a hand-edited static chart.

### 3. How the chart data flows, in simple English
`plot_heldout_top1_chart.py` reads the exact `r1.mean` and `paired_tests_12_holm` fields in `results/part6_heldout_results.json`, draws the four method curves on a `2400 x 1360` canvas with proportional noise spacing, annotates the Holm-significant `30%` point, and downsamples cleanly to `docs/images/top1_vs_noise.png` for `README.md`.

### 4. Commands to test and observed output
- Generate chart: `.\.venv\Scripts\python.exe scripts/plot_heldout_top1_chart.py` -> `Saved chart to docs\images\top1_vs_noise.png`.
- Relative link + test suite check: verified after final edits.

### 5. What could break
- Relative Markdown links or image paths in `README.md` break if files in `docs/`, `configs/`, `results/`, or `app/` are renamed without updating `README.md`.

### 6. Three viva questions about this part, with answers
1. **Why does the three-sentence summary highlight both the `30%` synthetic noise result and the `~11%` real-detector ceiling?**
   Highlighting only synthetic label-flip gains would misrepresent deployable accuracy; stating the `10.61%` / `3.79%` / `2.27%` real-detector Top-1 scores upfront clarifies that Stage 1 anomaly detection (`precision = 0.1211`) remains the main practical bottleneck.
2. **Why label the six-level average `R@3` (`+2.40` pp, `p = 0.00226`) and `R@5` (`+2.02` pp, `p = 0.00604`) differences as secondary with unadjusted p-values?**
   Under our pre-registered protocol (`configs/part6_heldout_protocol.json`), Single-Root `R@1` is the sole primary endpoint and Holm–Bonferroni correction (`12` tests) was applied per metric; reporting secondary overall `R@3`/`R@5` p-values explicitly as unadjusted prevents cherry-picking.
3. **Why describe the Part 8 AI explainer as "experimental" rather than "claim-audited"?**
   Although regex checks verified `0` blinding leaks and `0` huge raw numbers, human scoring caught `6/20` unsupported claims (`INC-029`, `INC-022`, `INC-075`, `INC-064`, `INC-006`, minor `INC-099`), while the regex audit missed `5` of those and raised `5` false disagreement alarms.


## Task 35: Decision to Stop Soft-CARE v2 & Exploratory Stage 1 `latency + http_status` Check (`60` Tuning Cases Only)

### 1. What was decided, analyzed, and which files changed
- **Decision:** Stopped **Soft-CARE v2** before Phase A or any new tuning. All v1 code, frozen configs (`blend=0.25, midpoint=3.5, steepness=2.0`), held-out results, and `README.md` claims remain completely unchanged.
- **Files changed:** [docs/build_log.md](../docs/build_log.md) only (no source code, configs, or saved result files created or modified).
- **Why Soft-CARE v2 was stopped (based strictly on the `60` tuning cases, `140` held-out cases untouched):**
  1. **Tight & risky `0%`-noise vs. `30%`-noise trade-off:** At `0%` clean `dataset_label` on the `57` single-root tuning cases, `CARE` reaches Top-1 on `51/57` (`0.8947`) vs. `Severity only (v1)` on `33/57` (`0.5789`) (`Both=32`, `CARE only=19`, `Severity only=1`, `Neither=5`; double-root `3` cases: `Both=2`, `Neither=1`). Across `Severity only (v1)`'s `25` misses (`24` single-root + `1` double-root), **`11` cases** (`7` API/container 2-metric `delay`, `3` microservice `delay`, `1` borderline microservice `cpu`) had weak continuous fault severity (`abn_ev_mean = 0.002–0.470`, `abn_frac_ge_0.5 = 0.00–0.49`) even at `0%` noise, causing high clean-label miss disagreement (`r_miss(0%) = 0.51–1.00`), while **`10`** others lost to caller/topology confounding despite separated evidence, and only **`3`** `abort` misses (`admin-order_abort_1015`, `verification-code_abort_1015`, `verification-code_abort_1023`) were caused directly by high normal-trace evidence saturation (`norm_frac_ge_0.5 = 0.67–0.81`). Because `11` clean `delay`/`cpu` cases already disagree with evidence at `0%` noise, an adaptive blend risking false escalation on those cases threatens the `0%–10%` non-regression gate.
  2. **`std == 0` exposure vs. small-shift hiding:** Across the `60` tuning cases, `60/60` cases (`10,213/42,032` edge-metric instances = `24.3%`) hit `hist_std == 0.0` (`file_write_rate`: `4,566/4,566`, `http_status`: `3,826/5,035`, `file_read_rate`: `1,821/4,566`). Although `0/4,223` observed non-zero tuning deviations fell below `max(sigma_emp, 0.05*|mu_hist|, 1.0)`, that floor would hide any shift `<= 1.0` on fractional utilization metrics or `<= 5%` of large-scale baselines.
  3. **Real Stage 1 detector failure comes from drifted resource metrics, not `std == 0`:** On `274,102` normal (`dataset_label=0`) tuning invocations (`62,216` normal traces), `authors` flagged `49.65%` of normal traces (`33.44%` of normal invocations) and `paper` flagged `78.26%` of normal traces (`66.65%` of normal invocations). Most false-alarm invocations came from `mem_use_amount` (`42.4%` `authors` / `71.2%` `paper`), `mem_use_percent` (`0%` / `54.1%`), `cpu_use` (`28.3%` / `38.4%`), `net_send_rate` (`29.4%` / `37.9%`), and `net_receive_rate` (`32.8%` / `33.8%`), whereas `file_read_rate` (`2.0%` / `1.3%`) and `http_status` (`0.4%` / `1.2%`) were minor. Consequently, replacing only `std == 0` severities could not plausibly recover `real_authors` CARE (`3/57` = `5.3%` Top-1) to within `0.05` of `Severity only` (`0.5789`) unless `blend` saturated near `1.0`.
- **Exploratory Stage 1 check (`latency + http_status` only, existing `th1=0.1, th2=1.0`, `60` tuning cases only, no tuning):**
  - **`authors` (all metrics vs. `latency+http_status`):** Trace flagged dropped `51.94% -> 11.19%`, precision improved `0.1723 -> 0.4346`, recall dropped `0.6667 -> 0.3622` (empirical mean absorbs failures), CARE single-root Top-1/3/5 moved `0.0526/0.2105/0.3333 -> 0.1228/0.3684/0.4035` (`MAR 8.9123 -> 8.0877`).
  - **`paper` (`paper` all metrics vs. `diagnostic_lat_http`):** Trace flagged dropped `80.61%` (`10` all-flagged cases) `-> 21.52%` (`0` all-flagged cases), precision jumped `0.1595 -> 0.5654` (`3.5x`), recall remained `0.9577 -> 0.9067`, and CARE single-root Top-1/3/5 jumped `0.1404/0.5965/0.7719 -> 0.4211/0.7368/0.8070` (`MAR 4.6667 -> 3.0702`), with `abort` Top-1 rising `0.0000 -> 0.4444` and `delay` Top-1 rising `0.0476 -> 0.3333`.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Pre-committing strict `AND` keep rules (`+3.5` points over CARE & v1, `0%–10%` non-regression, asymmetric sweeps, `real_authors` viability) and running a 1-minute diagnostic on the `60` tuning cases exposed why Soft-CARE v2 would overfit or fail its Stage 1 goals, saving ~`1` hour of unnecessary tuning while pointing directly to the real Stage 1 bottleneck (`mem`/`cpu`/`net` drift).
- **Alternative rejected**: Running Phase A/Phase B sweeps for adaptive blending first despite knowing `11` clean `delay`/`cpu` cases lacked strong severity and `49.65%`–`78.26%` normal-trace false alarms came from resource metrics rather than `std == 0`.

### 3. How the exploratory analysis works, in simple English
Using [configs/dataset_split.json](../configs/dataset_split.json) (`tuning` split only), read-only Python scripts evaluated frozen `CARE` and `Severity only` case-by-case, attributed every `dataset_label = 0` Stage 1 false-alarm invocation to its triggering metric and `(source -> target)` edge, and compared `authors` and `paper` Stage 1 detectors with `allowed_metrics = None` vs. `("latency", "http_status")` using existing thresholds.

### 4. Command to test / reproduce and expected output
Read-only inline checks over `split.tuning` verified `57` single-root + `3` double-root cases without modifying any source, config, or result file (`git status --short` shows only `docs/build_log.md` modified plus untracked `results/part8_action_decisions.jsonl`).

### 5. What could break
- Restricting Stage 1 strictly to `latency + http_status` improves `paper` historical detection to `42.1%` CARE Top-1 on the `60` tuning cases, yet still misses faults that manifest mainly in CPU/resource usage (`50.0%` `cpu` Top-1) and leaves `43.5%` trace false positives (`precision = 0.5654`). Because this was evaluated on the `60` tuning cases only, generalization to unseen runs is not established.

### 6. Three viva questions about this part, with answers
1. **Why stop Soft-CARE v2 before running Phase B instead of tuning adaptive blend weights anyway?**
   On the `60` tuning cases, `11/21` `delay` faults had weak severity (`abn_frac_ge_0.5 <= 0.30`) at `0%` noise while `97%` of `authors` Stage 1 false alarms came from drifted/noisy `mem`/`cpu`/`net` metrics rather than `std == 0`. Adaptive blending cannot recover `real_authors` without collapsing to `Severity only`, nor boost low-noise `delay` cases where evidence is absent.
2. **Why did dropping resource metrics help `paper` (`14.0% -> 42.1%` CARE R@1) far more than `authors` (`5.3% -> 12.3%`)?**
   `paper` uses `uninjection` historical baselines (`hist_mean, floored_std`), where `latency` and `http_status` stay stable across runs while `mem`/`cpu`/`net` drift badly (`78.26% -> 21.52%` flagged, recall `0.9067`). `authors` uses `empirical` window statistics, so removing resource metrics raises precision (`0.1723 -> 0.4346`) at the cost of recall (`0.6667 -> 0.3622`) because fault-window empirical means absorb sustained latency/error shifts.
3. **Why did `abort` faults jump from `0.0000` to `0.4444` CARE R@1 under `diagnostic_lat_http`?**
   Under all-9-metric `paper`, `abort` cases flagged `90.69%` of traces (many cases `100%` flagged, emptying or saturating the normal SCG). Restricting to `latency + http_status` kept `1.0000` recall on `abort` (`http_status` `4xx`/`5xx`) while cutting false flags from `90.69%` to `33.05%` (`precision 0.2455 -> 0.6737`).


## Task 36: Post-Hoc Exploratory Check of `diagnostic_lat_http` (`latency + http_status`) Across the `140` Evaluation Cases

> **POST-HOC AND EXPLORATORY ONLY:** The `140` evaluation cases were previously inspected in Parts 3–4, Part 6 v1, and Part 8. Frozen Soft-CARE v1 results ([results/part6_heldout_results.json](../results/part6_heldout_results.json)) remain the primary project results.

### 1. What was built, run, and which files changed
- [docs/posthoc_detector_protocol.md](../docs/posthoc_detector_protocol.md): Frozen and committed (`183f8fa`) **before** executing the run (`paper` historical baseline, `project_unified` floor, `latency + http_status` only, `th1 = 0.1`, `th2 = 1.0`, zero tuning).
- [scripts/run_posthoc_lat_http.py](../scripts/run_posthoc_lat_http.py) & [tests/test_posthoc_lat_http.py](../tests/test_posthoc_lat_http.py): Single-pass `140`-case post-hoc runner (`117.16s`, `159.18 MB` peak RAM) comparing `diagnostic_lat_http` against the frozen `paper` checkpoints (`results/part6_heldout_checkpoints/real_paper__*.json` and `severity_only__constant.json`).
- [results/posthoc_lat_http_results.json](../results/posthoc_lat_http_results.json) & [results/posthoc_lat_http_tables.md](../results/posthoc_lat_http_tables.md): Saved exploratory outputs, per-fault-type metrics, `Fixed`/`Broken` lists, and Holm–Bonferroni paired permutation tests.
- [docs/build_log.md](../docs/build_log.md) & [docs/checklist.csv](../docs/checklist.csv) (Row `20` updated with latest `62 passed` full `pytest` output; primary v1 results/configs unchanged).

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Freezing and committing the protocol before running `diagnostic_lat_http` once prevents post-run threshold/metric tweaking while reusing frozen `authors` Stage 2–4 ranking and `paper` baseline checkpoints isolates the Stage 1 metric-restriction effect cleanly.
- **Alternative rejected**: Retuning `th1`/`th2` or `midpoint`/`steepness` on the `140` evaluation cases, which would invalidate even an exploratory comparison.

### 3. How the data flows, in simple English
`run_posthoc_lat_http.py` streams each of the `140` evaluation `.pkl` files, computes `paper` and `diagnostic_lat_http` trace labels, feeds `diagnostic_lat_http` labels into `Plain SBFL`, `CARE (blend=0)`, and frozen `Soft-CARE v1`, compares against saved `real_paper` and `severity_only` checkpoints, lists fixed/broken cases, and runs `100,000`-resample sign-flip permutation tests + `10,000`-resample bootstrap CIs via `statistics.py`.

### 4. Command to test and expected output
- Unit tests: `.\.venv\Scripts\python.exe -m pytest tests/test_posthoc_lat_http.py -v` -> `2 passed in 3.88s`.
- Full test suite after code edits: `.\.venv\Scripts\python.exe -m pytest -q` -> `62 passed in 867.49s (0:14:27)`.
- Single post-hoc run: `.\.venv\Scripts\python.exe scripts/run_posthoc_lat_http.py` -> `Done in 117.16s, peak RAM=159.18 MB`.

### 5. What could break
- Despite jumping from `0.0455` (`paper`) to `0.3712` (`CARE`) and `0.4167` (`Soft-CARE v1`) on single-root `R@1` (`Holm p = 0.00003`), **`Severity only` (`0.5152`, ignoring labels) still beats every label-based method**, driven especially by `cpu` faults (`0.8485` vs. `0.5758` `Soft-CARE` / `0.4242` `CARE`). Moreover, `soft_care_frozen - care_blend_0` (`+0.0455`, `p = 0.21008`) is not statistically significant, and all `140` cases were previously seen.

### 6. Three viva questions about this part, with answers
1. **Why commit `docs/posthoc_detector_protocol.md` before running `run_posthoc_lat_http.py`?**
   Committing the fixed config (`th1=0.1, th2=1.0`, zero tuning) ahead of execution proves the evaluation methods and statistical tests were fixed before seeing the `140`-case numbers, even though the study remains post-hoc because the `140` cases were previously inspected.
2. **Why did `diagnostic_lat_http` gain `+40` to `+46` single-root fixes while breaking only `0`–`1` case?**
   Dropping drifted resource metrics (`mem_*`, `cpu_use`, `net_*`) removed `23` all-flagged cases and raised Stage 1 trace precision nearly `5x` (`0.1043 -> 0.4908`) while preserving `0.8939` recall (`1.0000` on `abort`).
3. **Why does `Severity only` still beat `CARE` and `Soft-CARE` under `diagnostic_lat_http`?**
   `diagnostic_lat_http` misses `15%` of `cpu` traces (`recall = 0.8513`) and still flags `46%` overall (`precision = 0.4908`, `12.55%` flagged on `cpu`), whereas `Severity only` uses `paper` continuous 9-metric severity (`cpu` `R@1 = 0.8485` vs. `CARE 0.4242`, `Holm p = 0.01892` for `CARE - Severity only`).


## Task 37: Descriptive Tuning-Only Blend & Sensitivity Study (Option B, 60 Tuning Cases)

### 1. What was built and which files changed
- Committed protocol first: [configs/tuning_blend_study_protocol.json](configs/tuning_blend_study_protocol.json) (commit `f6b72a5`). Left `src/care_rca/` and frozen Soft-CARE v1 configs/results untouched; left all `140` held-out evaluation cases untouched.
- Added [scripts/run_tuning_blend_study.py](scripts/run_tuning_blend_study.py): ordered checkpointed 2-worker runner over the `60` tuning cases (`57` single-root observable, `3` double-root) and `5` seeds (`101, 202, 303, 404, 505`), generating `68` per-setting JSON checkpoints under `results/tuning_blend_study_checkpoints/` and aggregating `results/tuning_blend_study_results.json` and `results/tuning_blend_study_tables.md`.
- Added [scripts/plot_tuning_blend_heatmap.py](scripts/plot_tuning_blend_heatmap.py): renders [docs/images/tuning_blend_noise_heatmap.png](docs/images/tuning_blend_noise_heatmap.png) (paper `m=3.5, s=2.0` anchor panel and optimistic authors `m=3.5, s=2.0` comparison panel).
- Added [tests/test_tuning_blend_study.py](tests/test_tuning_blend_study.py): `3` unit tests verifying tuning-split isolation, strict vs. raw `beat_both` rules, and synthetic heatmap rendering.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: To map Soft-CARE's sensitivity across `blend` (`0.00–1.00`), `midpoint` (`0.5, 2.5, 5.5` plus anchor `3.5`), and `steepness` (`0.25, 1.0, 4.0` plus anchor `2.0`) under the `paper` profile (`as currently implemented, before the archived Stage 1 comparison`) alongside an optimistic `authors` anchor comparison (`m=3.5, s=2.0`), using paired `10,000`-resample bootstrap intervals (seed `2026`) and strict beat-both criteria. Per-setting checkpoints and priority ordering ensured informative baselines and the anchor finished early and safely on 8 GB RAM (`137.88 MB` parent peak, `455.94 MB` max worker peak; total wall clock `5778.76s` / `1h 37m 9s`).
- **Alternative rejected**: Replacing frozen Soft-CARE v1 or re-tuning on all `200` cases, which would contaminate the frozen held-out evaluation.

### 3. How the data flows, in simple English
`run_tuning_blend_study.py` loads `configs/dataset_split.json` (`tuning` IDs only) and `configs/tuning_blend_study_protocol.json`, runs informative CARE/Severity-only/anchor checkpoints before the remaining `(midpoint, steepness)` grid cells in a 2-worker pool, computes per-case `Top-1` (`R@1`) and `MAR`, bootstrap `95%` CIs, seed ranges, and strict/raw beat-both flags into `results/tuning_blend_study_results.json` and `results/tuning_blend_study_tables.md`, and `plot_tuning_blend_heatmap.py` draws the heatmap PNG.

### 4. Command to test and expected output
- Unit tests: `.\.venv\Scripts\python.exe -m pytest tests/test_tuning_blend_study.py -v` -> `3 passed in 1.88s`.
- Fast suite: `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -q` -> `64 passed, 1 deselected in 17.97s`.
- Sweep (resumable command): `.\.venv\Scripts\python.exe scripts/run_tuning_blend_study.py --workers 2` -> `68/68` checkpoints completed in `5778.76s` (last line `[65/65] paper__b0.9_m5.5_s4.0 (188.92s CPU) | elapsed=96.1m | ETA=0.0m | peak=451.96MB`).
- Heatmap: `.\.venv\Scripts\python.exe scripts/plot_tuning_blend_heatmap.py` -> `Saved heatmap to docs\images\tuning_blend_noise_heatmap.png`.

### 5. What could break
- Under the `paper` profile (`61` settings across `10` `(midpoint, steepness)` pairs), `0` cells pass the strict beat-both rule (`18` raw-only), and `CARE (b=0)` achieves the highest 6-noise average single-root `R@1 = 0.7772` (`MAR = 1.762`), while `Severity only (b=1)` reaches `0.456–0.474` on `paper` and `0.474` on `diagnostic_lat_http` (where `m5.5, s=1.0, b=0.90` gets raw-only `0.4912` vs CARE `0.4386` and SevOnly `0.4737`).
- Under `authors` (`m=3.5, s=2.0`, optimistic v1 comparison), only `1` cell is strictly beat-both (`b=0.75`, `diagnostic_lat_http`: `0.6316` vs CARE `0.4561` `[+0.0526, +0.3158]` and SevOnly `0.5789` `[-0.0175, +0.1228]`), with `4` raw-only cells (`b=0.10/0.25` at `15%–20%` noise).
- Double-root results cover only `3` tuning cases and `paper` `real_paper` Stage 1 results remain subject to the archived Stage 1 comparison.

### 6. Three viva questions about this part, with answers
1. **Why did `0` blended cells pass the strict beat-both rule under the `paper` profile?**
   Under `paper`, `CARE (b=0)` already holds higher `R@1` from `0%` (`0.965`) through `30%` noise (`0.551`) while `paper` `Severity only (b=1)` reaches only `0.456–0.474`, so blending toward severity pulls accuracy down except in tiny `10%–15%` noise or `lat+http` gains (`+0.7` to `+2.1` pp) whose paired bootstrap CIs cross zero.
2. **Why does the `authors` comparison show one strict beat-both cell while `paper` shows none?**
   On `diagnostic_lat_http` under `authors`, `CARE (0.4561)` and `Severity only (0.5789)` are complementary enough that `b=0.75` reaches `0.6316` (`+17.5` pp over CARE, exceeding the `>= +5 pp` margin over both comparators), whereas `paper` CARE (`0.4386`) and SevOnly (`0.4737`) leave much less complementary headroom.
3. **Why must v1 comparisons on these `60` cases be labelled optimistic?**
   Because frozen Soft-CARE v1 (`b=0.25, m=3.5, s=2.0`, reproducing `avg6_R1 = 0.7491`) was originally selected on these same `60` tuning cases, so evaluating it here reflects in-sample tuning performance rather than an unseen held-out test.


## Task 38: Post-Hoc Held-Out Evaluation Under the `paper` Ranking Profile (`140` Previously Seen Cases)

### 1. What was built and which files changed
- Added and committed protocol [configs/posthoc_paper_heldout_protocol.json](configs/posthoc_paper_heldout_protocol.json), runner [scripts/run_posthoc_paper_heldout.py](scripts/run_posthoc_paper_heldout.py), and unit tests [tests/test_posthoc_paper_heldout.py](tests/test_posthoc_paper_heldout.py) at commit `3f2a16e` before executing the sweep.
- Ran `.\.venv\Scripts\python.exe scripts/run_posthoc_paper_heldout.py --workers 2` (`58` checkpoint slices covering `Plain SBFL`, `CARE (b=0)`, frozen Soft-CARE v1 params `b=0.25, m=3.5, s=2.0`, and `Severity only (b=1)` across `6` synthetic noise levels, `real_paper`, and `diagnostic_lat_http` under `paper` ranking). Generated [results/posthoc_paper_heldout_results.json](results/posthoc_paper_heldout_results.json), [results/posthoc_paper_heldout_tables.md](results/posthoc_paper_heldout_tables.md), and `59` JSONs under `results/posthoc_paper_heldout_checkpoints/` (`58` slices + `detector_stats.json`). Left `src/care_rca/`, frozen `part6_*`, and `README.md` untouched.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: To test how frozen Soft-CARE v1 parameters behave on the `140` evaluation cases when CARE and Soft-CARE use the `paper` ranking profile (`as currently implemented, before comparison with archived NewLabeld_alpha_final`) instead of `authors`, reporting all `4` methods and all `8` conditions side by side with `authors` v1 without claiming which profile is right. Explicit post-hoc warnings reflect that these `140` cases were previously viewed and that results would be rerun if archived Stage 1 checks change the `paper` profile.
- **Alternative rejected**: Overwriting `results/part6_heldout_results.json` or re-tuning `b, m, s` on the `140` cases under `paper`.

### 3. How the data flows, in simple English
`run_posthoc_paper_heldout.py` prepares the `140` `evaluation` cases under `paper` and `diagnostic_lat_http` profiles in `2` worker processes, runs all `58` slices with atomic checkpoints, and aggregates bootstrap `95%` CIs, `12`-test Holm–Bonferroni sign-flip permutation p-values, double-root metrics (`8` cases), subgroup averages, and the side-by-side table against [results/part6_heldout_results.json](results/part6_heldout_results.json).

### 4. Command to test and expected output
- Unit tests: `.\.venv\Scripts\python.exe -m pytest tests/test_posthoc_paper_heldout.py -v` -> `2 passed in 5.03s`.
- Fast suite: `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -q` -> `66 passed, 1 deselected in 17.27s`.
- Held-out run (resumable command): `.\.venv\Scripts\python.exe scripts/run_posthoc_paper_heldout.py --workers 2` -> `58/58` slices completed in `704.64s` (`11m 53s` process wall, parent peak `644.33 MB`, max worker peak `660.14 MB`).

### 5. What could break
- Under the `paper` ranking profile, `CARE (b=0)` is much stronger on synthetic noise (`Avg R@1 = 0.7126` vs. `0.6523` `authors`), while `Severity only (b=1)` is weaker (`0.4545` vs. `0.5152` `authors`). Consequently, frozen Soft-CARE v1 parameters (`b=0.25, m=3.5, s=2.0`) score **significantly lower** than `CARE (b=0)` on the `6`-noise average (`0.6598 vs. 0.7126`, `Δ = -0.0528`, `95% CI [-0.0859, -0.0212]`, `raw p = 0.00183`) and on `MAR` (`2.711 vs. 2.199`, `Δ = +0.512`), beating `CARE` non-significantly only at `30%` noise (`0.4894 vs. 0.4682`, `Holm p = 0.67743`), `real_paper` (`0.1818 vs. 0.1591`), and `diagnostic_lat_http` (`0.4545 vs. 0.3788`).
- All `140` cases are post-hoc, and the `paper` profile has not yet been verified against archived `NewLabeld_alpha_final` Stage 1 files.

### 6. Three viva questions about this part, with answers
1. **Why did Soft-CARE v1 (`b=0.25, m=3.5, s=2.0`) lose to CARE under `paper` ranking when it matched or helped under `authors` at high noise?**
   Under `paper` ranking, `CARE (b=0)` degrades more gradually across `5%–30%` noise (`0.8136 -> 0.4682`, `avg6 = 0.7126`), whereas `paper` `Severity only` drops to `0.4545`, so mixing `25%` severity evidence tuned on `authors` pulls clean and moderate-noise accuracy down (`-5.8` to `-8.5` pp).
2. **How do `paper` and `authors` compare on `Severity only` (`b=1`)?**
   Under `authors` ranking, `Severity only` reaches `0.5152` single-root `R@1` (`MAR = 3.053`) and `0.8750` double-root `Any R@1`; under `paper` ranking, `Severity only` reaches `0.4545` single-root `R@1` (`MAR = 4.298`) and `0.6250` double-root `Any R@1`. Neither profile is claimed to be the "right" one before the archived Stage 1 check.
3. **Why must results wait for the archived Stage 1 comparison (`NewLabeld_alpha_final`)?**
   Because `paper` was implemented from the paper text (with fallback/floor choices where the paper is silent); comparing against the authors' archived Stage 1 outputs could reveal mismatches requiring a rerun of the `paper`-profile study.


## Task 39: Dataset B Zip-Streaming Adapter & Pre-Localization Gates 1–3 (`data/raw/B.zip`)

### 1. What was built and which files changed
- Added `gate_failure_rule` to [configs/dataset_b_protocol.json](configs/dataset_b_protocol.json).
- Added [scripts/dataset_b_loader.py](scripts/dataset_b_loader.py): zip-streaming CSV loader and two-pass (`Welford` + `MAD`) latency history cache builder (`data/processed/dataset_b_history_cache/history_stats_latency.json`) reading directly from `data/raw/B.zip` without extracting the `6.81 GB` `historical_data.csv` and without editing `src/care_rca/`.
- Added [scripts/run_dataset_b_gates.py](scripts/run_dataset_b_gates.py): runs Gates 1–3 strictly without ranking, saving [results/dataset_b_gates.json](results/dataset_b_gates.json) and [results/dataset_b_gates.md](results/dataset_b_gates.md).
- Added [tests/test_dataset_b_loader.py](tests/test_dataset_b_loader.py): `3` unit tests on tiny zipped CSV fixtures (`test_parse_root_cause_and_case_loading`, `test_history_overlap_check_and_streaming_stats`, `test_gates_2_and_3_flag_missing_root_and_report_splits`).

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: To keep `src/care_rca/` and Dataset A code untouched while verifying memory-safe (`< 4 GB` RAM) zip streaming, historical vs. fault-window timestamp overlap, root-cause presence, and Stage 1 splits before any ranking is computed. Scanning candidate `+08:00` minute prefixes inside `check_historical_window_overlap` avoided parsing all `81.18M` strings with `pd.to_datetime`.
- **Alternative rejected**: Extracting `B.zip` (`12.66 GB` uncompressed) to disk or running `pd.to_datetime` on every one of `81,177,418` rows (timed out past `900s`).

### 3. How the data flows, in simple English
`run_dataset_b_gates.py` checks `data/raw/B.zip` MD5 (`3dc940749e433e8497d1dc972812b2a9`), collects the `33` fault windows (`min/max` timestamps), streams `B/PreparedData/historical_data.csv` (`81.18M` rows) in `2M`-row chunks to measure overlap (Gate 1), builds `history_stats_latency.json` (`34` edges) in two streaming passes, loads each of the `33` case CSVs one at a time to verify `docker_00x` presence (Gate 2), and runs Stage 1 (`latency` only) under `authors` and `paper` profiles without ranking (Gate 3).

### 4. Command to test and expected output
- Unit tests: `.\.venv\Scripts\python.exe -m pytest tests/test_dataset_b_loader.py -v` -> `3 passed in 2.91s`.
- Gates 1–3: `.\.venv\Scripts\python.exe scripts/run_dataset_b_gates.py` -> completed in `711.05s`, peak `peak_wset = 1613.25 MB` (`1.58 GB` < `4 GB`); Gate 1 overlap = `27/33`, Gate 2 missing root causes = `0` (`33/33` present), Gate 3 `all_flagged = 0` and `zero_flagged = 0` under both profiles.

### 5. What could break
- **Gate 1 historical overlap (`27 / 33` fault windows):** `historical_data.csv` (`2020-04-21 00:00:00.017000+08:00` to `2020-04-26 05:59:37.759000+08:00`) overlaps `16` tight `5`-minute fault windows by `419`–`9,922` rows and spans `19.42M`–`19.44M` historical rows across the `11` Apr 23–25 cases (`15docker_001`..`25docker_002`), whose min–max windows span `12`–`30` hours. Only `6` cases (`7docker_003`, `11docker_001`, `14docker_007`, `27docker_006`, `29docker_005`, `32docker_002`) have `0` overlap.
- Gate 2 passed (`33/33` present) and Gate 3 produced non-trivial normal/abnormal splits on all `33` cases (`authors` `0.6%–73.3%` abnormal; `paper` `6.0%–88.6%` abnormal).

### 6. Three viva questions about this part, with answers
1. **Why run Gate 1 timestamp-overlap checks before building the history cache?**
   To detect baseline leakage before seeing any ranking results: `historical_data.csv` covers the full `6`-day period (`81.18M` rows) and overlaps `27/33` fault windows (`16` small boundary overlaps plus `11` multi-hour spans), meaning `paper`'s historical baseline is not strictly isolated from those windows.
2. **How did `run_dataset_b_gates.py` stay at `1.58 GB` peak RAM while scanning `6.81 GB` (`81.18M` rows) inside `B.zip`?**
   It streamed `B/PreparedData/historical_data.csv` directly from the zip in `2M`-row chunks (`category` service columns), checked only candidate `+08:00` minute prefixes with `pd.to_datetime`, and merged chunk `Welford` / `MAD` statistics in O(edges = `34`) memory.
3. **Why did `15docker_001`..`25docker_002` each overlap ~`19.4M` historical rows?**
   Each of those `11` files starts on `2020-04-23` (`12:47`–`22:47`) and ends on `2020-04-24`/`25` (`00:52`–`04:52`), so their `[min, max]` window brackets `12` to `30` hours of `historical_data.csv`.



## Task 40: Dataset B Gate 1 Diagnosis, Two-Cluster Comparison (`15`–`25`), and Protocol Amendment

### 1. What was built and which files changed
- Added [scripts/diagnose_dataset_b_gate1.py](scripts/diagnose_dataset_b_gate1.py) (reproducing [results/dataset_b_gate1_diagnosis.md](results/dataset_b_gate1_diagnosis.md)) and [scripts/check_dataset_b_cluster_copies.py](scripts/check_dataset_b_cluster_copies.py) (verifying cluster 1 vs. cluster 2 across cases `15`–`25`).
- Amended [configs/dataset_b_protocol.json](configs/dataset_b_protocol.json) (without modifying `src/` or any frozen thresholds/parameters):
  - Recorded `gate_1_recorded_outcome` (`27` of `33` overlap by original first-to-last window, `6` do not; active-minute overlap concentrated at cluster edges plus `1,160` interior rows in `4docker_004`; `0` shared `trace_id`s and `0` full-row matches across all `33` cases; no case excluded and no pass threshold added).
  - Recorded `primary_n25_gate1_breakdown` (`5` no overlap, `15` edge overlap, `5` two-cluster cases: `15`, `16`, `18`, `20`, `22`).
  - Documented `cases_15_to_25_two_cluster_note`, `historical_data_note` (`hourly` counts repeat across days, used as released), and `loader_and_two_cluster_behavior` (`source=NaN` rows dropped; merged clusters share `trace_id` and pool edge statistics).
  - Declared `evaluation_runs`: `primary_run` (released files, both clusters, no rows removed) plus two declared secondary runs (`cluster_1_only_15_to_25` and `cluster_2_only_15_to_25`), keeping `N=25` primary and `N=33` separate reporting sets unchanged.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Gate 1 diagnosis showed `0` copied traces/rows between `historical_data.csv` and any fault case (`419`–`9,922` edge overlap rows explained the initial alarm), while `check_dataset_b_cluster_copies.py` proved `15`–`25` have identical `trace_id`s shifted by `+12.0h`/`+30.0h` with genuine `latency` differences (`cluster 1 = 0.0` vs. positive in `cluster 2` across `10,434`–`44,500` rows per case). Keeping the released files as primary and declaring `cluster 1 only` and `cluster 2 only` as secondary runs avoids silently altering released data while bounding any dual-cluster sensitivity.
- **Alternative rejected**: Filtering out cluster 2 as a "duplicate" or dropping overlapping cases from `primary`, which would discard non-identical latency data (`10k`–`44.5k` rows/case) and contradict the `gate_failure_rule`.

### 3. How the data flows, in simple English
`diagnose_dataset_b_gate1.py` inspects all `33` cases (percentiles, active minutes, >5-min clusters, Stage 1 selected edges) and streams `B/PreparedData/historical_data.csv` (`81.18M` rows) in `2M`-row chunks to tally hourly/minute counts, `>5`-minute gaps, active-minute vs. full-window overlap, and exact `trace_id`/row matches. `check_dataset_b_cluster_copies.py` splits cases `15`–`25` at `>5`-minute gaps, sorts matching rows by `(trace_id, ts, source, target, succ, latency)`, and counts mismatches per column.

### 4. Command to test and expected output
- Cluster check: `.\.venv\Scripts\python.exe scripts/check_dataset_b_cluster_copies.py` -> prints all `11` cases (`15`–`20` offset `12.0h`, `21`–`25` offset `30.0h`, `0` mismatches on `trace_id/source/target/succ`, `10,434`–`44,500` `latency` mismatches) and `ALL_11_EXACT_COPIES: False`.
- Unit tests: `.\.venv\Scripts\python.exe -m pytest tests/test_dataset_b_loader.py -v` -> `3 passed in 2.58s`; `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -q` -> `69 passed, 1 deselected in 26.84s`.

### 5. What could break
- Because `source=NaN` entry spans (`626` rows/cluster in `15docker_001`) are dropped by `load_dataset_b_case_from_zip` and history passes, entry-only nodes with no other calls would be omitted; and in `15`–`25`, pooling both clusters under one `trace_id` means either cluster can trigger `trace_detector_label = 1` across both clusters.

### 6. Three viva questions about this part, with answers
1. **Why did `15docker_001`–`25docker_002` show `~19.4M` overlapping historical rows in Gate 1 when active-minute overlap is only `0`–`69,146`?**
   Each file has two `5`-minute clusters separated by `12` or `30` hours, so the continuous `[min, max]` window spanned an entire day of `historical_data.csv` (`~1.2M`–`1.8M` rows/hour) in between.
2. **Are the two clusters in cases `15`–`25` exact time-shifted duplicates?**
   No (`ALL_11_EXACT_COPIES: False`). While `100%` of `trace_id`s, `(source, target)` edges, `succ`, and constant time offsets (`+12h`/`+30h`) match, `10,434`–`44,500` rows per case have `latency = 0.0` in Cluster 1 and positive latency in Cluster 2.
3. **Why declare `cluster 1 only` and `cluster 2 only` before running ranking?**
   So sensitivity to the two-cluster merging in `15`–`25` is pre-registered rather than analyzed post-hoc, while leaving the unmodified released files as the single primary result.



## Task 41: Dataset B Ranking Runner, Cluster Selector & Synthetic Tests (Pre-Run)

### 1. What was built and which files changed
- Updated [scripts/dataset_b_loader.py](scripts/dataset_b_loader.py): added `filter_dataframe_by_cluster` and `cluster_mode` (`"all" | "cluster_1" | "cluster_2"`) preserving original CSV row order, plus `validate_history_cache_payload` (`built_by` tag on newly built caches and `compute_std_floor` invariant verification across all `34` edges).
- Added [scripts/run_dataset_b_ranking.py](scripts/run_dataset_b_ranking.py): Dataset B runner executing `primary_full`, `cluster_1_only_15_to_25`, and `cluster_2_only_15_to_25` via existing `src/care_rca/` functions (`compute_trace_spectrum`, `rank_services`, `run_care_case`, `prepare_soft_care_case`, `run_soft_care_detailed_from_prepared`, `evaluate_case`, `summarize_evaluations`, `compute_paired_bootstrap_ci`). Checks `blend == 0` parity against `run_care_case` on every case, keys checkpoints to `(git_commit, protocol_sha256, code_digest, history_cache_sha256)`, enforces `4.0 GB` peak RAM guard, records misses/failures with reasons (matching Dataset A: `R@K` + CIs include misses as `0.0`; `MAR` + CI exclude `rank=None`), and validates/records cache metadata.
- Updated [tests/test_dataset_b_loader.py](tests/test_dataset_b_loader.py): added `3` synthetic-only tests (`test_cluster_filtering_preserves_order_and_selects_right_rows`, `test_care_blend_zero_parity_assertion_and_checkpoint_key`, `test_synthetic_ranking_runner_handles_misses_failures_and_metadata`).

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Reusing `src/care_rca/` directly guarantees zero algorithmic drift between Dataset A and Dataset B, asserting `run_care_case == blend=0` catches any profile/tie regression immediately, and version-keyed checkpoints prevent reusing stale results after protocol or code changes.
- **Alternative rejected**: Caching intermediate DataFrames in RAM across all runs or reimplementing SBFL/CARE scoring loops inside `scripts/run_dataset_b_ranking.py`.

### 3. How the data flows, in simple English
`run_dataset_b_ranking.py` validates `B.zip` MD5 and the `34`-edge latency history cache, builds a commit/protocol/code/cache checkpoint key, loads each case one at a time via `load_dataset_b_case_from_zip` (applying `cluster_mode` to `15`–`25` on secondary runs while reusing unchanged `22` single-cluster results), runs all `4` methods x `2` profiles via `src/care_rca/`, asserts `CARE == blend=0`, aggregates `N=25` and `N=33` with `10,000`-resample bootstrap CIs, and writes JSON + Markdown reports.

### 4. Command to test and expected output
- Synthetic unit tests only (no real Dataset B run yet):
  `.\.venv\Scripts\python.exe -m pytest tests/test_dataset_b_loader.py -v` -> `6 passed`
  `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -q` -> `72 passed, 1 deselected`
- History cache validation: `validate_history_cache_payload(..., expected_edge_count=34)` -> `True ok edges= 34 keys_sorted= True`.

### 5. What could break
- If a two-cluster case (`15`–`25`) loses its root cause when filtered to `cluster_1` or `cluster_2`, that run marks it `status="miss"` (`miss_reason="root_cause_absent_from_services"`), counting `0` in `R@K` and omitting it from `MAR`; if `B.zip` or `history_stats_latency.json` fails schema/MD5 checks, the run stops or rebuilds the cache rather than using corrupt stats.

### 6. Three viva questions about this part, with answers
1. **Why preserve original CSV row order when selecting `cluster_1` or `cluster_2`?**
   Because CARE Stage 3 (`cluster_traces_by_sequence`) builds each trace's `(source, target)` invocation sequence in DataFrame row order; re-sorting by timestamp could change trace sequence clustering and alter results unrelated to cluster filtering.
2. **How are misses and failed cases treated in `R@K`, `MAR`, and `95%` bootstrap CIs?**
   Matching Dataset A, `R@1/@3/@5` and their bootstrap CIs resample over all `N` cases (`25` or `33`) with misses/failures (`rank=None`) scored `0.0`, while `MAR` and its bootstrap CI resample only over observable cases (`rank is not None`), recording every miss/failure explicitly.
3. **Why key checkpoints to both Git commit, protocol SHA-256, code digest, and cache SHA-256?**
   So editing `src/care_rca/`, `scripts/`, `configs/dataset_b_protocol.json`, or rebuilding the history cache immediately invalidates old checkpoints rather than silently mixing stale results with new code.



## Task 42: Dataset B Out-of-Sample Ranking Execution (Primary + Secondary Runs)

### 1. What was built and which files changed
- Executed [scripts/run_dataset_b_ranking.py](scripts/run_dataset_b_ranking.py) once from clean commit `b04b26b5e8f21e210c2ade207901163dc5b670d5` (`git_dirty=False`), generating:
  - [results/dataset_b_ranking_primary.json](results/dataset_b_ranking_primary.json)
  - [results/dataset_b_ranking_secondary.json](results/dataset_b_ranking_secondary.json)
  - [results/dataset_b_ranking_report.md](results/dataset_b_ranking_report.md)
- Zero code edits (`src/`, `scripts/`, `tests/`, `configs/` untouched) and zero manual edits to generated result files.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: To execute the frozen, pre-registered protocol (`N=25` primary and `N=33` separate, plus declared `cluster_1_only_15_to_25` and `cluster_2_only_15_to_25` secondary runs) once against verified cache [history_stats_latency.json](data/processed/dataset_b_history_cache/history_stats_latency.json) (`34` edges) without retuning parameters or excluding cases.
- **Alternative rejected**: Retuning `midpoint`/`steepness` from `9`-metric Dataset A defaults to `1`-metric Dataset B latency or pruning cases `15`–`25` out of the primary run.

### 3. How the data flows, in simple English
`run_dataset_b_ranking.py` validated `B.zip` MD5 (`3dc940749e433e8497d1dc972812b2a9`) and `history_stats_latency.json` (`34` edges, `rebuilt=False`), ran all `33` `primary_full` cases plus `2 x 11` cluster-filtered secondary evaluations across `4` methods and `2` profiles via `src/care_rca/`, verified `run_care_case == blend=0` parity on every case, and wrote `R@1/@3/@5`, `MAR`, hit counts, and `10,000`-resample bootstrap CIs with `0` misses and `0` failures.

### 4. Command to test and expected output
- Command run: `.\.venv\Scripts\python.exe scripts/run_dataset_b_ranking.py`
  - Runtime: `366.81s`, peak RAM (`peak_wset`): `252.09 MB`
  - `primary_full` (`N=25` primary, `worst_case` `R@1` [95% CI]):
    - `authors`: `plain_sbfl 6/25 (24.0%)`, `care_blend_0 13/25 (52.0%)`, `soft_care_frozen 14/25 (56.0%)`, `severity_only 7/25 (28.0%)`
    - `paper`: `plain_sbfl 3/25 (12.0%)`, `care_blend_0 7/25 (28.0%)`, `soft_care_frozen 7/25 (28.0%)`, `severity_only 12/25 (48.0%)`
  - `primary_full` (`N=33` total):
    - `authors`: `plain_sbfl 6/33 (18.2%)`, `care_blend_0 13/33 (39.4%)`, `soft_care_frozen 14/33 (42.4%)`, `severity_only 7/33 (21.2%)`
    - `paper`: `plain_sbfl 3/33 (9.1%)`, `care_blend_0 7/33 (21.2%)`, `soft_care_frozen 7/33 (21.2%)`, `severity_only 12/33 (36.4%)`

### 5. What could break
- Only `latency` exists in Dataset B (`soft_care` parameters `midpoint=3.5, steepness=2.0` were frozen from 9-metric Dataset A); `historical_data.csv` has `27/33` window edge/span overlap (`0` shared `trace_id`s); and `15`–`25` merge two non-identical clusters in `primary_full`.

### 6. Three viva questions about this part, with answers
1. **Did `cluster_1_only_15_to_25` or `cluster_2_only_15_to_25` change any case counts for misses?**
   No — all `25/25` (`N=25`) and `33/33` (`N=33`) cases remained observable (`status="ok"`, `0` misses and `0` failures) across all three runs.
2. **How did `run_dataset_b_ranking.py` verify `blend = 0` matches CARE on Dataset B?**
   It ran both `run_care_case` and `run_soft_care_detailed_from_prepared(blend=0.0)` per `(case, profile)` and asserted identical ranked service ordering, scores within `1e-12`, `worst_case_rank`, `dense_rank`, and `tied_service_count`.
3. **What was the peak memory during execution?**
   `252.09 MB` (`0.246 GB`), well under the `4.0 GB` protocol ceiling and `8 GB` hardware limit.



## Task 43: README Dataset B, `paper`-Reading Clarification & Walkthrough Update

### 1. What was built and which files changed
- Updated [README.md](README.md):
  - Added the descriptive Dataset B section (`primary_full` `N=25` / `N=33`, `cluster_1_only_15_to_25` and `cluster_2_only_15_to_25`, Gate 1 `27/33` first-to-last overlap / `0` shared `trace_id`s, `15`–`25` two-cluster `latency` issue, and note that Dataset B results are below published CARE results and are not a reproduction).
  - Updated `paper` profile descriptions to state explicitly that `paper` is our reading of the CARE paper, `std_floor_mode = project_unified` is our own choice, and the CARE paper is inconsistent on the `th2` baseline (sliding window on p. 3 vs. historical severity on pp. 3–5).
  - Updated `Reproducing the Results` and `Project Structure` to include `run_posthoc_paper_heldout.py`, Dataset B scripts (`run_dataset_b_gates.py`, `check_dataset_b_cluster_copies.py`, `run_dataset_b_ranking.py`) with a warning that they can overwrite committed `results/` files, and clarified `pytest -q` vs. `-k "not blend_zero_matches_care"`.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: To align the public README accurately with every saved result, clarify `paper` profile assumptions vs. paper inconsistencies, and prevent contributors from overwriting committed `results/` files unintentionally.
- **Alternative rejected**: Adding a Dataset B link without reporting numbers or omitting the two-cluster/not-a-reproduction caveats.

### 3. How the data flows, in simple English
No code or data pipelines changed; `README.md` now points directly to saved Dataset A (`part6_heldout_results.json`, `posthoc_paper_heldout_results.json`, `posthoc_lat_http_results.json`) and Dataset B (`dataset_b_gates.md`, `dataset_b_gate1_diagnosis.md`, `dataset_b_ranking_report.md`) reports.

### 4. Command to test and expected output
- Link and status check across `README.md` and Git working tree (`git status --short`), confirming `results/part8_action_decisions.jsonl` remains untracked and `0` secrets/raw data exist in `git ls-files`.

### 5. What could break
- Running Dataset B or Part 6 scripts from `README.md` without committing or saving existing outputs first will overwrite committed files under `results/` (explicitly warned above the Dataset B commands).

### 6. Three viva questions about this part, with answers
1. **Why is the `paper` preset called "our reading" instead of an exact implementation of the CARE paper?**
   Because the paper leaves zero-variance `std` floors, PageRank `alpha=0.85`, community supergraph directionality, and tie-breaking unspecified, contradicts itself on Algorithm 2 sort order (`ascending` vs. highest-weight-first prose), and is inconsistent on the `th2` baseline (`sliding time window` on p. 3 vs. historical severity on pp. 3–5).
2. **Are Dataset B results a reproduction of CARE Table V?**
   No. Our Dataset B runs sit below CARE's published `72%` Table V `R@1` (`52.0%` under `authors` CARE and `28.0%` under `paper`-reading CARE at `N=25`) and remain strictly descriptive (`latency`-only telemetry, no per-trace ground-truth labels, `27/33` boundary-window overlap, and merged two-cluster files in `15`–`25`).
3. **Which sensitive or large files stay out of Git?**
   `.env`, `data/` (`A.zip`, `B.zip`, extracted `.pkl`s, history caches), `reference_care/`, and `results/part8_action_decisions.jsonl` (`git ls-files` verified `0` tracked `.env` or raw files).


## Task 44: Streamlit Community Cloud Deployment Prep (Session-Only Decisions, Results Disclosures & Citations)

### 1. What was built and which files changed
- [requirements.txt](requirements.txt): Added a minimal 4-package dependency list (`streamlit>=1.40,<2.0`, `altair>=5.0,<7.0`, `pandas>=2.1,<2.3`, `networkx>=3.2,<3.5`) for Streamlit Community Cloud so the cloud builder does not install heavy offline pipeline packages (`infomap`, `scikit-learn`, `python-louvain`).
- [app/dashboard.py](app/dashboard.py):
  - Added a `<repo_root>/src` `sys.path` guard at startup so `care_rca.dashboard_data` and `care_rca.explainer` import cleanly without `pip install -e .`.
  - Changed `Approve` / `Reject` buttons to default to **session-only mode** (`st.session_state`), displaying `"Nothing is saved to disk or applied to any system."` unless `CARE_LOCAL_ACTION_LOG=1` is explicitly set in the local environment.
  - Updated the `Results` tab `What this shows (140 held-out cases)` card to load saved figures directly from [results/part6_heldout_results.json](results/part6_heldout_results.json), [results/posthoc_paper_heldout_results.json](results/posthoc_paper_heldout_results.json), [results/care_stage4_summary.json](results/care_stage4_summary.json), and [results/care_stage4_investigation.json](results/care_stage4_investigation.json), explicitly stating: (1) Soft-CARE shows **no significant average gain** under the `authors` profile (`66.6%` vs. `65.2%`, `raw p=0.217`), (2) Soft-CARE did **worse** than CARE under our post-hoc reading of the `paper` profile (`66.0%` vs. `71.3%`, `-5.3` pp, `raw p=0.0018`), and (3) Stage 1 **does not reproduce the authors' results** (`4.3%` `authors` / `15.4%` `paper` reading end-to-end on `188` observable cases vs. `85.1%` / `89.4%` with `dataset_label`).
  - Labeled the explorer as an **academic, non-commercial demo** in the top caption, sidebar, and page footer, citing Li et al. (IEEE/ACM IWQoS 2021), Panahandeh et al. (IEEE TSE 2026), and Zenodo dataset mirror `20416438`.
- [tests/test_part7_dashboard.py](tests/test_part7_dashboard.py): Added assertions confirming the updated `Results` disclosures, academic/citation labels, and default session-only `Approve` (`"Nothing is saved"`) behavior.
- [docs/checklist.csv](docs/checklist.csv): Updated Row `19` (`Use readable names and pass its tests`, `In progress`).

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: Keeping `requirements.txt` scoped to UI runtime dependencies (`streamlit`, `altair`, `pandas`, `networkx`) with a `<repo_root>/src` `sys.path` guard ensures fast, C++-free Streamlit Cloud builds under Python `3.11` while keeping `pyproject.toml` intact for local experiments. Making `Approve`/`Reject` session-only unless `CARE_LOCAL_ACTION_LOG=1` avoids misleading public visitors or filling ephemeral cloud container disk.
- **Alternative rejected**: Putting `-e .` inside `requirements.txt`, which would force Streamlit Community Cloud to resolve `pyproject.toml` (`infomap`, `python-louvain`, `scikit-learn`, `google-genai`) unnecessarily.

### 3. How the data flows, in simple English
On Streamlit Community Cloud, Python `3.11` installs the four UI packages from `requirements.txt`, adds `src/` to `sys.path`, loads the pre-exported JSON summaries and blinded incident files from `results/`, runs `run_fake_explainer` offline when `GEMINI_API_KEY` is absent, and keeps `Approve`/`Reject` clicks in browser session memory only unless `CARE_LOCAL_ACTION_LOG=1` is set.

### 4. Commands to test and expected output
- Clean Python `3.11` deployment check (`sc_cloud_test`, `git archive HEAD` + `requirements.txt` + `app/dashboard.py`, no `pip install -e .`, no `.env`, no `data/`, `CARE_RCA_INSTALLED: False`): `APPTEST_CLEAN_VENV: PASS`.
- Full unit suite excluding slow 200-case check: `.\.venv\Scripts\python.exe -m pytest -k "not blend_zero_matches_care" -q` -> `72 passed, 1 deselected`.
- Live headless HTTP probe on `app/dashboard.py`: `health=200 ok | root=200`.

### 5. What could break
- Streamlit Community Cloud requires manually selecting `Python 3.11` in **Advanced settings...** on initial deploy and leaving **Secrets** empty so `GEMINI_API_KEY` is never exposed to public visitors.

### 6. Three viva questions about this part, with answers
1. **Why add `requirements.txt` when the repository already has `pyproject.toml`?**
   `pyproject.toml` declares full research dependencies (`infomap`, `scikit-learn`, `python-louvain`, `openpyxl`, `google-genai`) that `app/dashboard.py` never imports; using a minimal `requirements.txt` avoids unnecessary build risk on Streamlit Community Cloud while `src/` on `sys.path` lets the app import `care_rca.dashboard_data` and `care_rca.explainer` directly.
2. **What prevents a public visitor from modifying repository files or calling Gemini?**
   `GEMINI_API_KEY` is left unset in Streamlit Cloud Secrets so the live Gemini option never renders, and `Approve`/`Reject` only write to `st.session_state` unless `CARE_LOCAL_ACTION_LOG=1` is explicitly enabled.
3. **Why show the `paper`-profile post-hoc result and Stage 1 non-reproduction directly on the Results tab?**
   So any visitor viewing the `authors` `30%`-noise chart immediately sees the full context: no overall average gain under `authors`, lower average accuracy under our `paper`-profile reading, and low real-detector `R@1` because Stage 1 does not reproduce the authors' unpublished precomputed inputs.


## Task 45: Dashboard Stage 1 Wording Fix & Claim Search

### 1. What was built and which files changed
- [app/dashboard.py](app/dashboard.py): Replaced `"the authors' precomputed Stage 1 inputs are unpublished"` (and the fallback `"unpublished inputs"`) with `"we have not yet been able to access the authors' archived Stage 1 files, so they are not compared"`.
- [tests/test_part7_dashboard.py](tests/test_part7_dashboard.py): Added assertion verifying the updated Stage 1 wording appears in rendered pre-Reveal UI output.
- Left [README.md](README.md), [docs/discrepancies.md](docs/discrepancies.md), [docs/checklist.csv](docs/checklist.csv), and all historical entries in [docs/build_log.md](docs/build_log.md) untouched per instruction, while reporting exact line locations found.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: To reflect accurately that the authors' archived Stage 1 files (`NewLabeld_alpha_final`) exist on external links we have not yet accessed rather than calling them unpublished.
- **Alternative rejected**: Editing historical `build_log.md` entries or changing `README.md` / `docs/discrepancies.md` without explicit approval.

### 3. How the data flows, in simple English
No calculation logic changed; `_render_results_screen` renders the updated phrasing inside the `What this shows (140 held-out cases)` card using the same saved JSON numbers.

### 4. Command to test and expected output
- `.\.venv\Scripts\python.exe -m pytest tests/test_part7_dashboard.py -q` -> `5 passed`.

### 5. What could break
- Until the archived `NewLabeld_alpha_final` pickles are safely inspected and compared, Stage 1 divergence remains open.

### 6. Three viva questions about this part, with answers
1. **Why change "unpublished" to "we have not yet been able to access the authors' archived Stage 1 files, so they are not compared"?**
   Because the CARE authors later shared Google Drive archive links (`issue #2` in the CARE repo) that we have not yet finished downloading/inspecting under our pickle-safety rules, so calling them "unpublished" would overstate non-availability.
2. **Where else does the "not published / unpublished" Stage 1 wording appear in the repo?**
   In [README.md](README.md) (Limitation 4, line 212), [docs/discrepancies.md](docs/discrepancies.md) (line 202), [docs/checklist.csv](docs/checklist.csv) (Row 4, line 5), and historical `build_log.md` entries (lines 621, 635, 1715).
3. **Why leave historical `build_log.md` entries unchanged?**
   Build logs record what was known and verified at the time each task ran; later corrections belong in new entries or current user-facing docs rather than rewriting history.


## Task 46: Fix Outdated Stage 1 Wording in README, Discrepancies & Checklist

### 1. What was built and which files changed
- [README.md](README.md) (Limitation 4): Replaced `"not published"` wording on `D:\NewLabeld_alpha_final` with `"the authors' precomputed D:\NewLabeld_alpha_final pickles are not in reference_care/ or A.zip (the author later shared the archived files via Google Drive, but we have not yet been able to access them, so Stage 1 has not been compared)"`.
- [docs/discrepancies.md](docs/discrepancies.md) (Section 13): Updated the Stage 1 bullet to keep `"not in reference_care/ or A.zip"` while noting the author's later Google Drive share that has not yet been accessed and compared.
- [docs/checklist.csv](docs/checklist.csv) (Row 4): Updated `What to improve` with the same accurate wording (`Status` remains `In progress`).
- Left all historical entries in [docs/build_log.md](docs/build_log.md) unchanged.

### 2. Why it was done this way, and one alternative that was rejected
- **Why**: To ensure public documentation reflects that the archived Stage 1 files were shared via Google Drive rather than calling them unpublished, while keeping the historical `build_log.md` record intact.
- **Alternative rejected**: Rewriting past `build_log.md` entries retrospectively.

### 3. How the data flows, in simple English
No code, configs, or saved results changed; documentation across `README.md`, `docs/discrepancies.md`, and `docs/checklist.csv` now aligns with `app/dashboard.py`.

### 4. Command to test and expected output
- Verify zero remaining `"unpublished"` / `"not published"` matches outside historical `docs/build_log.md` lines and verify `docs/checklist.csv` parses with `21` rows.

### 5. What could break
- Stage 1 comparison remains pending until those archived Google Drive files are safely downloaded and verified.

### 6. Three viva questions about this part, with answers
1. **Why keep the statement that `NewLabeld_alpha_final` is not in `reference_care/` or `A.zip`?**
   Because a fresh reader cloning the upstream repository or downloading Zenodo `A.zip` still will not find `NewLabeld_alpha_final` inside either bundle; those pickles sit in separate external Google Drive archives.
2. **Why keep Checklist Row 4 (`Reproduce CARE and explain any gaps`) `In progress`?**
   Because while Stages 2–4 match closely under `dataset_label`, Stage 1 end-to-end (`4.3%` vs. `88.8%`) has not yet been compared against the archived Stage 1 files, and Dataset B (`N=25`) did not reproduce Table V (`72%`).
3. **Why append a new build log section rather than editing Task 17/Task 44?**
   `docs/build_log.md` serves as an append-only audit trail of what was true at the time of each task.
