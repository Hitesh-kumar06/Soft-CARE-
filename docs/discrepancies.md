# Paper vs. Reference Code Discrepancies

This document records every place where the CARE paper (`IEEE Transactions on Software Engineering`, 2026) and the authors' `reference_care/` repository disagree, plus specific implementation checks.

**Status**: Recorded for user review. **No config flags are settled yet.**

---

## 1. Community Function Called & Heuristic Community Detection (Algorithm 2)

### Which community function the paper and main script use
- **Paper**:
  - **Section III-C1-IV (p. 7)**: *"To accomplish this, we propose a heuristic community detection method outlined in Algorithm 2."*
  - **Section V-C (p. 15)**: *"Considering both accuracy and overhead, the heuristic algorithm emerges as the best choice for our context-aware root cause localization approach."* (Table XII on p. 16 shows `Heuristic` with Ochiai achieves `72%`, `84%`, `84%`, matching Table V's main CARE results on p. 13.)
- **Code**:
  - `reference_care/CARE/weightedSpectrumAnalysis.py` lines 66–67 calls `find_weighted_groups(at_graph)` and `find_weighted_groups(nt_graph)`.
  - `reference_care/CARE/weighted SpectrumAnalysis-doubleRoots.py` lines 60–62, `CARE/Alpha_graph_SpectrumAnalysis-HITS.py` lines 60–62, `CARE/Alpha_graph_SpectrumAnalysis-Betweenness Centrality.py` lines 61–63, and `Second-Dataset/weightedSpectrumAnalysis/Alpha_graph_SpectrumAnalysis.py` lines 72–74 all likewise call `find_weighted_groups(...)`.
  - `apply_Louvian` (line 230) and `apply_infomap` (line 193) are defined in `weightedSpectrumAnalysis.py` but never called in `process_file`.
  - `GNNCummunity(...)` is only called in `CARE/GNN_Parallelization/GNN_SpectrumAnalysis.py` lines 68–70 and `Second-Dataset/GNN-based/GNN_SpectrumAnalysis.py` lines 78–80.
  - Thus our heuristic community detector is the exact method used for both the paper's main results and the authors' main scripts.

### Discrepancy 1A: Node sort order inside `find_weighted_groups`
- **Paper** (Section III-C1-IV & Algorithm 2 line 2, p. 7): Algorithm 2 pseudocode states `N <- nodes in SCG sorted in ascending order based on their w`, whereas the prose on p. 7 states *"Starting with the highest-weight node"*.
- **Code** (`reference_care/CARE/weightedSpectrumAnalysis.py` line 250; `Second-Dataset/weightedSpectrumAnalysis/Alpha_graph_SpectrumAnalysis.py` line 273): Sorts in **descending** order (`sorted(outgoing_weight_sums.items(), key=lambda x: -x[1])`), matching the paper's prose rather than Algorithm 2 line 2.
- **Settled Stage 2 flag**: `community_heuristic_sort: "descending"` in both `authors` and `paper` profiles (resolving the paper's internal contradiction in favor of highest-weight-first as written in the prose).

### Discrepancy 1B: Traversal direction inside `find_weighted_groups`
- **Paper** (Section III-C1, p. 6; Section III-C1-IV & Algorithm 2 lines 13–17, p. 7): States *"we explicitly control the traversal of the SCG to include both incoming and outgoing edges"* and *"traverses both successors and predecessors of each node to capture bidirectional anomaly propagation."*
- **Code** (`reference_care/CARE/weightedSpectrumAnalysis.py` lines 264–273; `Second-Dataset/weightedSpectrumAnalysis/Alpha_graph_SpectrumAnalysis.py` lines 288–297): Iterates **only over `graph.out_edges(current_node, data=True)`**. The bidirectional `successors` / `predecessors` loop is **commented out** on lines 269–273 (and lines 293–297 in `Second-Dataset`).
- **Settled Stage 2 flag**: `community_heuristic_traversal: "outgoing_only"` (`authors`) | `"bidirectional"` (`paper`).

---

## 2. Combining Node & Community PageRank (`global_combinational_Page_rank2`)

### How `global_combinational_Page_rank2` actually combines the two scores
- **Paper** (Section III-C2, Equation 4, p. 7):
  $$\text{Score}_{\text{node}}(n) = \frac{th_1 \cdot PR(n) + th_2 \cdot PR(\text{community}[n \in \text{nodes}])}{2}, \quad th_1 = 0.2,\; th_2 = 0.8$$
- **Code** (`reference_care/CARE/weightedSpectrumAnalysis.py` lines 293–343):
  - Line 299 computes `pagerank_scores = nx.pagerank(graph, weight='weight')`.
  - Line 301 creates `community_graph = nx.Graph()` (**undirected**) and sums edge weights between communities (lines 321–325).
  - Line 332 computes `community_rankings = nx.pagerank(community_graph, weight='weight', alpha=0.85)`.
  - Line 342 computes `((0.2 * pagerank_scores[node]) + (0.8 * group_score)) / 2` — **this formula matches Equation (4)**.

### Discrepancy 2: Community super-graph directionality & alternative functions
- **Paper** (Section III-C2, p. 7): *"In an SCG, each community is treated as a supervertex, with edges between communities defined as the sum of the weights of edges between their constituent nodes."* The paper **does not state** whether the community supergraph is directed or undirected.
- **Code**:
  - `global_combinational_Page_rank2` (`weightedSpectrumAnalysis.py` line 301) builds `community_graph` as an **undirected** `nx.Graph()`, whereas `Alpha_graph_SpectrumAnalysis-HITS.py` (line 314) and `Alpha_graph_SpectrumAnalysis-Betweenness Centrality.py` (line 307) build `community_graph` as a **directed** `nx.DiGraph()`.
  - By contrast, `global_combinational_Page_rank` (line 435), `global_combinational_Page_rank_louvan` (line 470), and `GNN_SpectrumAnalysis.py`'s `global_combinational_Page_rank_Louvain_GNN` (lines 544–551) **multiply** `rank * community_rankings[community]` instead of Eq. (4), and call `nx.pagerank(graph, alpha=0.85, weight='modified_weight')` where `'modified_weight'` does not exist on edges (falling back to unweighted PageRank).
- **Settled Stage 2 decision**: Because the paper says nothing about community supergraph directionality, **both `authors` and `paper` keep `community_graph` undirected (`nx.Graph()`)** and combine scores via Equation (4) (`0.2` node + `0.8` community, divided by `2`).

---

## 3. Source of Mean and Std for Anomaly Detection and Anomaly Severity

### Where `mean` and `std` actually come from in the code
- **Paper**:
  - **Feature selection** (Section II, Eq. 2, p. 3): Uses historical data ($\alpha_{\text{reference}}$) vs. sliding window ($\alpha_{\text{empirical}}$).
  - **Invocation anomaly detection** (Section II, p. 3): States $\frac{|\text{metric} - \mu_{\text{metric}}|}{\sigma_{\text{metric}}} > th_2$ ($th_2 = 1$), *"where $\mu_{\text{metric}}$ and $\sigma_{\text{metric}}$ are calculated within a sliding time window."*
  - **Anomaly severity $\alpha$** (Section II, p. 3 & Section III-B2 Algorithm 1, p. 5): States *"where $\mu_{\text{metric}}$ and $\sigma_{\text{metric}}$ represent the mean and standard deviation of metric in **historical data** for $S_1 \to S_2$"*.
- **Code** (`reference_care/CARE/AnomalyDetection_alphacomputation.py` & `Second-Dataset/weightedSpectrumAnalysis/AnomalyDetection.py`):
  - `run_selecting_features.py` (lines 45–53, 153–191) **does** use historical data (`D:\uninjection` / `D:\historical_data.csv`) for feature selection.
  - However, in `AnomalyDetection_alphacomputation.py` line 84, `cache = ""` (empty string). Therefore in `anomaly_detection_3sigma` (lines 58–63), `if token in cache:` is always `False`, so `mean` and `std = max(std, 0.1)` fall back to the **current fault window (`empirical`)** itself.
  - In `anomaly_severity_assignment` (lines 111–115), there is no cache or history argument at all: `mean = np.mean(empirical, axis=0)` and `std = np.maximum(np.std(empirical, axis=0), 1e-10)` come exclusively from the **current fault window (`empirical`)**. (Line 117 `alpha[empirical == mean] = 0` is also overwritten immediately by line 119 `alpha[alpha <= 1] = 1`.)
- **Settled Part 4 flags**:
  - `baseline_mode: "historical" | "empirical"` (default: `"historical"` per Paper Section II & Algorithm 1; `"empirical"` reproduces `AnomalyDetection_alphacomputation.py`'s empty `cache = ""` fallback).
  - `std_floor_mode: "project_unified" | "authors_code"` (default: `"project_unified"`, **our own project choice — neither the paper nor the authors' code**):
    - **Paper**: Does not specify a numerical floor on $\sigma_{\text{metric}}$ when $\sigma_{\text{metric}} = 0$.
    - **Authors' code (`std_floor_mode="authors_code"`)**: Uses three different floors across stages: `max(std, mean * 0.01 + 0.01)` in `CARE/run_selecting_features.py` line 48, `max(std, 0.1)` in `AnomalyDetection_alphacomputation.py` line 63 for detection, and `max(std, 1e-10)` in `AnomalyDetection_alphacomputation.py` line 112 for severity. (Running `"authors_code"` mode pairs `baseline_mode="empirical"` with `std_floor_mode="authors_code"`.)
    - **Project choice (`std_floor_mode="project_unified"`)**: Applies `max(std, 0.01 * abs(mean) + 0.01)` consistently across feature selection, detection, and severity so `0.1` does not mask small-scale metrics (`cpu_use`, `mem_use_percent`) and `1e-10` does not explode zero-variance `http_status` (`200.0 -> 500.0`) to `3e12`.

---

## 4. Louvain and Infomap Graph Directionality & Weights

- **Paper** (Section III-C1, p. 6): *"To ensure that both forward and backward propagation directions are considered, we convert the edges of our SCG to bidirectional edges for the Louvain and Infomap algorithms."*
- **Code** (`reference_care/CARE/weightedSpectrumAnalysis.py`):
  - `apply_Louvian` (lines 234–237): Converts via `graph.to_undirected()` (which keeps one edge attribute dictionary on bidirectional collisions rather than summing weights) and calls `community.best_partition(graph_undirected)` **without** `weight='weight'`, ignoring anomaly severity weights.
  - `apply_infomap` (line 199): Initializes `infomap.Infomap("-d -s 1234")` where `-d` runs **directed** Infomap rather than converting edges to bidirectional.
- **Proposed flags (PENDING USER DECISION)**:
  - `louvain_weighted: true | false`
  - `community_bidirectional_edges: true | false`

---

## 5. GNN Community Detection Loss and Node Scoring

- **Paper** (Section III-C1-III, pp. 6–7): Defines $L = L_{\text{BCE}} + L_{\text{Modularity}} + \lambda_{\text{reg}} L_{L2}$ where $y_{ij}$ is node similarity, modularity uses node weights $w_u, w_v$, and $L_{L2} = \|E\|_2^2$.
- **Code** (`reference_care/CARE/GNN_Parallelization/GNN.py` lines 79–97; `GNN_SpectrumAnalysis.py` lines 544–552):
  - `GNN.py` line 79 uses `labels = torch.eye(...)` (identity matrix) for BCE.
  - `GNN.py` line 92 indexes the edge-weight vector `edge_weight[u]` and `edge_weight[v]` by node IDs `u, v`.
  - `GNN.py` line 97 uses unsquared `torch.norm(embeddings, 2)` for L2 regularization.
  - `GNN_SpectrumAnalysis.py` line 546 calls `nx.pagerank(graph, alpha=0.85, weight='modified_weight')` (attribute not set) and line 551 multiplies `rank * community_rankings[community]` instead of Eq. (4).
- **Proposed flag (PENDING USER DECISION)**: Not planned for core CPU pipeline unless GNN ablation is added later.

---

## 6. M2 Risk Evaluation Formula & TrainTicket Service Count

### Discrepancy 6A: M2 Risk Evaluation Formula
- **Paper** (Section III-D, Table III, p. 9): Prints $\text{M2} = \frac{O_{ef}^2}{(O_{ef}+O_{nf})(O_{ef}+O_{ep})}$.
- **Code** (`reference_care/CARE/weightedSpectrumAnalysis.py` line 119; `MicroRank/online_rca.py` line 91): Uses the standard SBFL M2 formula $\frac{O_{ef}}{O_{ef} + O_{np} + 2 O_{ep} + 2 O_{nf}}$.
- **Proposed flag (PENDING USER DECISION)**: `m2_formula: "paper_table3" | "standard_sbfl"` (requires explicit choice because Table III's printed M2 looks like an Ochiai-without-sqrt formula, while the code matches classic SBFL M2).

### Discrepancy 6B: TrainTicket Service Count
- **Paper** (Section IV-A1, p. 10): States the TrainTicket dataset includes **41 microservices**.
- **Code** (`reference_care/trainticket_config.py` lines 17–58): Lists **40** service names in `INVOLVED_SERVICES` (note: CARE's SCG scripts build nodes dynamically from trace `source`/`target` pairs rather than reading `INVOLVED_SERVICES`).

---

## 7. Additional Check: Abnormal-Trace Labelling Across Methods

- **Paper** (Section IV, p. 9): Regular SBFL uses HTTP status codes when available and falls back to anomaly detection when absent; CARE uses trace-level anomaly detection (`Li et al. [2]`).
- **Code**:
  - `CARE/*.py`: Uses only `data['predict'] == 1.0`.
  - `Regular/SpectrumAnalysis.py` (lines 44–45): Uses only `http_status` in `400..599` (single-root TrainTicket).
  - `Regular/Spectrumanalysis_doubleRoots.py` (line 32) & `Second-Dataset/Regular/SpectrumAnalysis.py` (lines 34–40): Use only `predict == 1.0`.
  - `MicroRank/online_rca.py` (lines 160–165) & `Second-Dataset/Micro-Rank/online_rca.py` (lines 175–179): Use the union of `predict == 1.0` and `http_status` 400–599 (or `succ == 0`).
- **Proposed flag (PENDING USER DECISION)**: `abnormal_trace_rule: "predict_only" | "http_error_only" | "union"` (for CARE vs. baseline runs).

---

## 8. Trace Anomaly Severity Aggregation (TrainTicket vs. Second-Dataset)

- **Paper** (Section III-C3, p. 8): Defines trace anomaly severity as the **average** anomaly severity of its service invocations: $\frac{\sum_{I \in \text{trace}} \alpha_I}{\text{num}(I)}$.
- **Code**:
  - `reference_care/CARE/weightedSpectrumAnalysis.py` lines 665–670 (`traces_score_based_alpha`): Computes the **average** (`total_alpha_product / group_length`), matching the paper.
  - `reference_care/Second-Dataset/weightedSpectrumAnalysis/Alpha_graph_SpectrumAnalysis.py` line 667 (`traces_score_based_alpha`): Computes the **sum** (`sum(item['alpha_product'] for item in group)`) instead of the average.
- **Proposed flag (PENDING USER DECISION)**: `trace_severity_agg: "mean" | "sum"` (paper default: `"mean"`).

---

## 9. Normal Service Call Graph Edge Weights (Eq. (3) vs. `generate_graph`)

- **Paper** (Section III-B3, Equation (3), pp. 5–6):
  $$\text{Weight}_{a \to b} = \sum_{\text{for each } I = a \to b} \alpha_I$$
  And on **pp. 5–6**: *"It is important to note that, as $\alpha_I$ equals one for normal service invocations, the weights assigned to the normal edges in our SCGs are based on the frequency of each edge in the collected data."*
- **Code** (`reference_care/CARE/weightedSpectrumAnalysis.py` lines 61 & 158–179): Calls `nt_graph = generate_graph(normal_traces)` (line 61), which sums `entry['alpha_product']` (line 175) for normal traces just like `at_graph`. If `alpha_product` is computed with a tighter `std` floor than detection or differs on any metric inside a normal trace, `sum(alpha_product)` can exceed edge frequency.
- **Settled Part 4 flag**: `normal_edge_weight_mode: "frequency" | "sum_alpha"` (default: `"frequency"` per the paper; `"sum_alpha"` reproduces `generate_graph(normal_traces)`).

---

## 10. Named Configuration Presets & Main Reproduction Profile Decision

Defined in [configs/profiles.yaml](file:///c:/Users/NARAYANA/Downloads/CARE_RCA_Project/configs/profiles.yaml) and [src/care_rca/config.py](file:///c:/Users/NARAYANA/Downloads/CARE_RCA_Project/src/care_rca/config.py):

| Profile | Role | `baseline_mode` | `std_floor_mode` | `normal_edge_weight_mode` | `allowed_metrics` |
| --- | --- | --- | --- | --- | --- |
| `authors` | **Main reproduction profile** | `empirical` | `authors_code` (`0.1` det / `1e-10` sev) | `sum_alpha` | All case metrics (`null`) |
| `paper` | Paper-text comparison profile | `historical` | `project_unified` (paper gives no `std` floor) | `frequency` | All case metrics (`null`) |
| `diagnostic_lat_http` | Labelled diagnostic only | `historical` | `project_unified` | `frequency` | `["latency", "http_status"]` |

**Why `authors` is the main reproduction profile**: Stage 1 diagnostics ([care_stage1_diagnostics.json](file:///c:/Users/NARAYANA/Downloads/CARE_RCA_Project/results/care_stage1_diagnostics.json)) showed that the `paper` 9-metric historical baseline flags `79.47%` of all traces (`80.73%` in microservice cases) and yields `33/200` empty normal graphs (`32` microservice, `1` double_roots) due to cross-run baseline drift in `mem_use_amount` (`52.73%` normal-trace false-positive rate on its own), `mem_use_percent` (`39.90%`), `net_receive_rate` (`36.70%`), `cpu_use` (`35.38%`), and `net_send_rate` (`35.01%`). Meanwhile, `authors` reproduces `reference_care`'s actual Stage 1 implementation (`0/200` empty normal graphs). `diagnostic_lat_http` is kept strictly as a labelled diagnostic rather than a main profile.

---

## 11. Stage 3 Trace Prioritization (Section III-C3, Eq. (9) & Diversity Search)

- **Paper** (Section III-C3, p. 8):
  - Clusters traces by request type (covered services and invocation order).
  - Equation (9) prints $\text{Rank}(cl_i) = \frac{L(\max(\text{Score}_{\text{node}}(s \in cl_i)) - 1)}{|SCG|} + \frac{\text{Mean}(\text{Score}_{\text{node}}(s \in cl_i))}{|SCG|\sum(\text{Score}_{\text{node}}(s \in SCG))}$, normalizes $\text{Rank}(cl_i)$, greedily selects the next cluster maximizing normalized rank minus Jaccard distance to the previously selected cluster, and sets $\text{score}_{\text{trace}} = \text{average\_alpha} + \text{ordered\_result}$.
- **Code** (`reference_care/CARE/weightedSpectrumAnalysis.py` lines 525–671):
  - **Eq. (9) `- 1` parenthesis**: Line 566 computes `(highest_position - 1) / len(graph.nodes())` (subtracting `1` from the 1-based position `L(...)`, fixing the paper's misplaced `- 1` inside `L(...)`). Both `authors` and `paper` use `(L(max(...)) - 1) / |SCG|`.
  - **Negative `order_value`**: Line 584 computes `normalized_cluster_scores[cls_id] - jaccard_distance`, which ranges over `[-1.0, 1.0]` (matching the negative score `-0.05065` printed in Paper Fig. 3-D, p. 10). Both profiles keep `order_value + average_alpha` unclamped and unrescaled.
  - **Trace grouping (`itertools.groupby` vs `dict`)**: Line 661 uses `itertools.groupby(traces, key=lambda x: x['trace_id'])`, which silently splits non-contiguous `trace_id` rows; our implementation groups by `trace_id` via a dictionary while preserving original row order when building invocation sequences.
  - **Empty-graph / zero-sum safety**: Line 567 crashes with `ZeroDivisionError` if `graph` is empty or `total_score_sum == 0`; our implementation returns `is_empty=True` cleanly on empty graphs/traces and sets the second Eq. (9) term to `0.0` when `total_score_sum == 0`.

---

## 12. Stage 4 Weighted Spectrum Analysis & Evaluation (Section III-D & Section IV-C/D)

### Discrepancy 12A: `O_nf` / `O_np` Trace Non-Coverage Counting (`weighted_count_services` vs. Eq. 11)
- **Paper** (Section III-D, Equations 10 & 11, p. 8):
  - Eq. (10): $O_{ef}(s_i) = O_{ep}(s_i) = \text{score}_{node}(s_i) \times \sum_{s_i \in T} \text{score}_{trace}(T)$ ($T = AN$ for $O_{ef}$, $T = N$ for $O_{ep}$).
  - Eq. (11): $O_{nf}(s_i) = O_{np}(s_i) = \text{score}_{node}(s_i) \times \sum_{s_i \notin T} \text{score}_{trace}(T)$ ($T = AN$ for $O_{nf}$, $T = N$ for $O_{np}$), summing only over traces $T$ that do **not** invoke $s_i$.
- **Code** (`reference_care/CARE/weightedSpectrumAnalysis.py` lines 620–636, `weighted_count_services`):
  - Loops over every invocation row `trace` in `traces`: `if trace['source'] == service or trace['target'] == service: unique_trace_ids_e.add(trace['trace_id']) else: unique_trace_ids_n.add(trace['trace_id'])`.
  - Because each trace spans multiple invocations, almost every trace containing `service` also contains other invocations where neither endpoint is `service`. Consequently, `weighted_count_services` adds that `trace_id` to **both** `unique_trace_ids_e` and `unique_trace_ids_n`, inflating $O_{nf}$ and $O_{np}$ whenever a trace has $> 1$ invocation.
- **Settled Stage 4 flag**: `spectrum_non_coverage_mode: "invocation_else"` (`authors`, matching `weighted_count_services`) | `"trace_exclusion"` (`paper`, matching Eq. 11 $s_i \notin T$). Also evaluated as a separate labelled diagnostic on `authors` (`authors + trace_exclusion`).

### Discrepancy 12B: Weight Cancellation & Single-Graph Services (Eq. 10–11 vs. Ochiai)
- **Paper** (p. 8) & **Code** (`weightedSpectrumAnalysis.py` lines 96–110):
  - `O_ef, O_nf` multiply only over `at_graph.nodes()` using `at_node_scores.get(node, 1)`; `O_ep, O_np` multiply only over `nt_graph.nodes()` using `nt_node_scores.get(node, 1)`; Ochiai (L104–126) scores `set(at_graph.nodes()) | set(nt_graph.nodes())` with `.get(node, 0)`.
  - If a service appears **only in `at_graph`** (or `nt_graph` is empty, or $O_{ep}^w = 0$), `at_node_scores[node]` cancels out completely in Ochiai ($\frac{w_a S_{ef}}{\sqrt{w_a S_{ef} \cdot w_a(S_{ef} + S_{nf})}} = \sqrt{\frac{S_{ef}}{S_{ef} + S_{nf}}}$). If a service appears in both graphs with $O_{ep}^w > 0$, $w_a$ still cancels from $(O_{ef}^w + O_{nf}^w)$, acting only via $w_n / w_a$ on $S_{ep}$. A service **only in `nt_graph`** has $O_{ef}^w = O_{nf}^w = 0$ and scores `0.0`.

### Discrepancy 12C: Double-Root Risk Evaluation Formula (`weighted SpectrumAnalysis-doubleRoots.py`)
- **Paper** (Section IV-D p. 12 & Tables VI–VII p. 13): Evaluates four risk factors (`Ochiai`, `M^2`, `Dstar2`, `RussellRao`) on the 11 double-root cases, reporting `M2` best at FR@2 (`55%`) and `Ochiai` at FR@5 (`82%`) / R@K.
- **Code** (`reference_care/CARE/weighted SpectrumAnalysis-doubleRoots.py` lines 117–130): `Ochiai`, `Dstar2`, and `RussellRao` are commented out; **standard SBFL M2** (`O_ef / (O_ef + O_np + 2*O_ep + 2*O_nf)`) is active (see also Discrepancy 6A on Paper Table III's printed M2 formula). We report Ochiai across all 200 cases and report standard SBFL M2 separately for double-root cases.

### Discrepancy 12D: Paper Tables IV–VII Risk Formulas & Tie Rules
- **Risk formulas stated**:
  - **Table IV** (p. 13, TrainTicket single-root): `Ochiai`, `M^2`, `Dstar2`, `RussellRao` (headline CARE results in abstract/Section V-C use `Ochiai`: `R@1=89%, R@3=97%, R@5=99%, ES=0.05, MAR=1.26, ASP=0.02`; `Regular` Ochiai: `R@1=67%, R@3=86%, R@5=94%, ES=0.29, MAR=2.10, ASP=15.48`).
  - **Table V** (p. 13, Second Dataset — China Mobile Zhejiang, 33 microservice faults, not TrainTicket): `Ochiai`, `M^2`, `Dstar2`, `RussellRao` (`CARE` Ochiai: `72%, 84%, 84%, MAR=2.56`).
  - **Tables VI & VII** (p. 13, TrainTicket double-root, 11 cases): `Ochiai`, `M^2`, `Dstar2`, `RussellRao` (`CARE` Ochiai: `R@1=82%, R@3=91%, R@5=100%, FR@2=45%, FR@3=64%, FR@5=82%, MAR=2.36`; `CARE M^2`: `R@1=91%, FR@2=55%, FR@3=73%, FR@5=82%, MAR=2.32`).
- **Tie rule**: **not stated** in the paper for Tables IV, V, VI, or VII (Paper Section IV-B p. 11 defines `ASP` as the count of services sharing the same rank, without stating whether tied services receive dense, minimum, average, or worst-case rank; `reference_care` scripts use `dense` ranking `1, 1, 2` on exact equality `prev_score == score`). Our evaluation reports headline `worst_case_rank` and `dense_rank` separately with `tie_tolerance = 1e-12`.

---

## 13. Part 4 Closure Summary (Reproduction Verdict)

- **Stages 2–4**: Largely reproduce the authors' results when trace labels are close to ground truth (`diagnostic_authors_dataset_label` achieves `85.1%` Worst-Case / `89.9%` Dense R@1 across `188` single-root cases, matching `reference_care/CARE/final/Noise/0/Ochiai.xlsx` on `175/188` (`93.1%`) ranks with `MAE = 0.0087`, and `170/188` (`90.4%`) vs. `all.xlsx`; `diagnostic_paper_dataset_label` achieves `89.4% / 96.8% / 98.4%` Worst-Case `R@1/R@3/R@5`).
- **Stage 1**: The authors' main precomputed labelled inputs (`D:\NewLabeld_alpha_final`, summarized in `reference_care/CARE/final/ochiai/all.xlsx` at `R@1 = 0.888`) are not published in `reference_care/` or `A.zip`, and neither the active Stage 1 script (`cache = ""`) nor the commented `+ 1.0` rule reproduces those trace labels (`4.3%` and `19.7%` Single-Worst R@1 under `authors`; `15.4%` and `20.7%` under `paper`). Therefore, Stage 1 cannot be reproduced end-to-end from the public scripts alone.
- **Labelled diagnostics**: Both the `+ 1.0` feature selection runs (`diagnostic_authors_plus1`, `diagnostic_paper_plus1`) and `dataset_label` trace-split runs (`diagnostic_authors_dataset_label`, `diagnostic_paper_dataset_label`) remain strictly labelled as diagnostics alongside `diagnostic_lat_http`; the main `authors` and `paper` profiles remain unchanged.


---

## 14. Limitation: Soft-CARE Severity Evidence Under Zero-Variance and Drifted History

Across the `paper` historical profile (`242,259` traces across all `200` cases, using `project_unified` floor `max(std, |mean| * 0.01 + 0.01)`), **`10,803` traces (`4.46%`) across `152/200` incidents** exceed `mean_severity = 1,000` (`5,302` across `107/140` held-out cases; `5,501` across `45/60` tuning cases). Of those `10,803` traces, **`3,178` (`29.4%`) carry `dataset_label = 0`** (`1,479` in held-out, `1,699` in tuning), meaning normal-labeled traces can receive `evidence` near `1.0`.

- **Causes observed in read-only trace scans**:
  1. **Zero-variance uninjection history**: **`5,352` of the `10,803` traces** involve an edge metric with historical `std == 0.0` (`http_status`: `4,204`; `file_read_rate`: `1,170`). When `file_read_rate` is `0.0` everywhere in `uninjection` history (`floored_std = 0.01`), normal fluctuations multiply Eq. (2)'s product into `10^5–10^8` (e.g., `INC-001` / `user_abort_1011` Trace #1 reaches `87,318,409.15` on a normal-labeled trace, yielding `evidence = 1.0`).
  2. **Cross-run baseline drift**: Shifts in resource metrics between `uninjection` (`3.pkl`/`4.pkl`) and fault test runs trigger high `paper` severity on `dataset_label = 0` traces (e.g., `cpu_use` is the top driver in `941` normal-labeled traces `> 1,000`, and `net_send_rate` in `696`).
- **Scope in frozen Soft-CARE**: Extreme raw values (`87.3M` vs `1,000`) do not directly scale Soft-CARE edge or trace weights because frozen Soft-CARE uses `ranking_profile = "authors"` (`1 / 242,259` trace `> 1,000` empirically) and compresses `paper` severity via `log(mean_severity)` inside `logistic(...)` (`1,000 -> 0.9989`, `87.3M -> 1.0000`).
- **Untested hypothesis**: Giving `evidence ≈ 1.0` (`p(T) ≈ 0.25`) to those normal-labeled traces while also giving `evidence ≈ 1.0` to `7,625` abnormal-labeled traces may help explain why frozen Soft-CARE trails CARE slightly at `5%–10%` noise (`-2.9%` / `-3.9%` R@1) while outperforming CARE at `30%` noise (`+9.4%` R@1, `Holm p = 0.0003`). **This link is an untested hypothesis, not an established finding**, because no post-freeze ablation separating zero-variance or drifted metrics from `evidence` has been evaluated on the held-out split.
