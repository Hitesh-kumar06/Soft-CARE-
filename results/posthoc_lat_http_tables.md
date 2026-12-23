# Post-Hoc Exploratory Check: `paper` Stage 1 Detector with `latency + http_status` Only

> **POST-HOC AND EXPLORATORY ONLY:** The `140` evaluation cases were previously inspected in Parts 3–4, Part 6 v1, and Part 8. Frozen Soft-CARE v1 results (`results/part6_heldout_results.json`) remain the primary results.

## 1. Stage 1 Detector Trace Performance (`140` Evaluation Cases)

| Detector | Subset | Cases | Flagged | Precision | Recall | All-Flagged Cases |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `paper` | Overall | 140 | 78.98% | 0.1043 | 0.9750 | 23 |
| `paper` | `fault=delay` | 61 | 75.03% | 0.0838 | 0.9219 | 6 |
| `paper` | `fault=abort` | 40 | 86.51% | 0.1734 | 1.0000 | 16 |
| `paper` | `fault=cpu` | 39 | 79.09% | 0.0858 | 0.9994 | 1 |
| `diagnostic_lat_http` | Overall | 140 | 15.39% | 0.4908 | 0.8939 | 0 |
| `diagnostic_lat_http` | `fault=delay` | 61 | 14.06% | 0.3971 | 0.8186 | 0 |
| `diagnostic_lat_http` | `fault=abort` | 40 | 23.75% | 0.6316 | 1.0000 | 0 |
| `diagnostic_lat_http` | `fault=cpu` | 39 | 12.55% | 0.4607 | 0.8513 | 0 |

## 2. Single-Root Results (`132` Cases; `131` Observable MAR; Worst-Case Rank)

| Detector | Method | R@1 | R@3 | R@5 | MAR |
| --- | --- | ---: | ---: | ---: | ---: |
| `paper (all)` | `plain_sbfl` | 0.0455 | 0.1515 | 0.2424 | 11.7023 |
| `paper (all)` | `care_blend_0` | 0.0455 | 0.1439 | 0.2576 | 11.2443 |
| `paper (all)` | `soft_care_frozen` | 0.0682 | 0.2500 | 0.3864 | 9.1145 |
| `paper (all)` | `severity_only` | 0.5152 | 0.7348 | 0.8409 | 3.0534 |
| `diagnostic_lat_http` | `plain_sbfl` | 0.3409 | 0.6591 | 0.7500 | 3.8855 |
| `diagnostic_lat_http` | `care_blend_0` | 0.3712 | 0.6439 | 0.7727 | 3.7710 |
| `diagnostic_lat_http` | `soft_care_frozen` | 0.4167 | 0.7348 | 0.8030 | 3.4198 |
| `diagnostic_lat_http` | `severity_only` | 0.5152 | 0.7348 | 0.8409 | 3.0534 |

## 3. Double-Root Results (`8` Cases; Separate Reporting)

| Detector | Method | Any R@1 | Any R@3 | Any R@5 | FR@2 | FR@3 | FR@5 | MAR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `paper (all)` | `plain_sbfl` | 0.0000 | 0.1250 | 0.3750 | 0.0000 | 0.0000 | 0.0000 | 9.4375 |
| `paper (all)` | `care_blend_0` | 0.0000 | 0.1250 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 9.1250 |
| `paper (all)` | `soft_care_frozen` | 0.2500 | 0.5000 | 0.6250 | 0.0000 | 0.0000 | 0.0000 | 7.6875 |
| `paper (all)` | `severity_only` | 0.8750 | 1.0000 | 1.0000 | 0.2500 | 0.6250 | 0.7500 | 2.5000 |
| `diagnostic_lat_http` | `plain_sbfl` | 0.5000 | 0.8750 | 1.0000 | 0.2500 | 0.2500 | 0.6250 | 3.1875 |
| `diagnostic_lat_http` | `care_blend_0` | 0.6250 | 0.8750 | 1.0000 | 0.2500 | 0.2500 | 0.6250 | 3.3750 |
| `diagnostic_lat_http` | `soft_care_frozen` | 0.7500 | 1.0000 | 1.0000 | 0.1250 | 0.2500 | 0.7500 | 3.0000 |
| `diagnostic_lat_http` | `severity_only` | 0.8750 | 1.0000 | 1.0000 | 0.2500 | 0.6250 | 0.7500 | 2.5000 |

## 4. Exploratory Paired Tests (Single-Root)

| Family | Metric | Comparison | Mean Diff | 95% Bootstrap CI | Raw p | Holm p |
| --- | --- | --- | ---: | --- | ---: | ---: |
| Detector upgrade (3) | R1 | `plain_sbfl: lat_http - paper` | +0.2955 | [+0.2197, +0.3788] | 0.00001 | 0.00003 |
| Detector upgrade (3) | R1 | `care_blend_0: lat_http - paper` | +0.3258 | [+0.2424, +0.4091] | 0.00001 | 0.00003 |
| Detector upgrade (3) | R1 | `soft_care_frozen: lat_http - paper` | +0.3485 | [+0.2652, +0.4318] | 0.00001 | 0.00003 |
| Detector upgrade (3) | MAR | `plain_sbfl: lat_http - paper` | -7.8168 | [-8.9237, -6.7405] | 0.00001 | 0.00003 |
| Detector upgrade (3) | MAR | `care_blend_0: lat_http - paper` | -7.4733 | [-8.6641, -6.3435] | 0.00001 | 0.00003 |
| Detector upgrade (3) | MAR | `soft_care_frozen: lat_http - paper` | -5.6947 | [-6.7252, -4.6870] | 0.00001 | 0.00003 |
| Within lat+http (4) | R1 | `soft_care_frozen - care_blend_0` | +0.0455 | [-0.0152, +0.1061] | 0.21008 | 0.21008 |
| Within lat+http (4) | R1 | `soft_care_frozen - plain_sbfl` | +0.0758 | [+0.0000, +0.1515] | 0.07519 | 0.15038 |
| Within lat+http (4) | R1 | `soft_care_frozen - severity_only` | -0.0985 | [-0.1818, -0.0152] | 0.03584 | 0.10752 |
| Within lat+http (4) | R1 | `care_blend_0 - severity_only` | -0.1439 | [-0.2348, -0.0530] | 0.00473 | 0.01892 |
| Within lat+http (4) | MAR | `soft_care_frozen - care_blend_0` | -0.3511 | [-0.7634, +0.0534] | 0.10105 | 0.20210 |
| Within lat+http (4) | MAR | `soft_care_frozen - plain_sbfl` | -0.4656 | [-0.8702, -0.0687] | 0.02695 | 0.10780 |
| Within lat+http (4) | MAR | `soft_care_frozen - severity_only` | +0.3664 | [-0.3130, +1.0076] | 0.30023 | 0.30023 |
| Within lat+http (4) | MAR | `care_blend_0 - severity_only` | +0.7176 | [-0.0078, +1.4122] | 0.05616 | 0.16848 |
