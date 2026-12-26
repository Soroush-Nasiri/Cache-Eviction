# Phase 2 validation results

**Decision tree** recorded the fewest misses at 1,024 slots (70,282 of 200,000). Each policy warms up on 600,000 requests. The learned policies use W = 50,000, H = 1,000 and the 16 oldest residents. These results use the validation stream that also served for tuning.

[Reproduce the experiments](../../README.md#run-from-this-directory) · [All CSV tables](tables/) · [All PNG figures](figures/) · [Error analysis](../README.md)

## Primary comparison at 1,024 slots

| Policy | Misses | Miss rate | Saved vs LRU | Gain (pp) | µs/request | Peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Decision tree | 70,282 | 35.1410% | 1,408 | 0.7040 | 1.727 | 20.15 |
| Logistic regression | 70,411 | 35.2055% | 1,279 | 0.6395 | 3.460 | 20.14 |
| LRU | 71,690 | 35.8450% | 0 | 0.0000 | 0.109 | 0.20 |
| LFU | 97,903 | 48.9515% | -26,213 | -13.1065 | 0.336 | 0.40 |

Positive gain means fewer misses than LRU at the same capacity. Time is the median of 5 runs after warm-up. Peak memory measures Python allocations during a separate replay, excluding the input trace and any pre-fitted pipeline. Time and memory depend on the machine.

Measurements used Python 3.13.5 on `macOS-26.3-arm64-arm-64bit-Mach-O`.

## Miss rates by capacity

| Policy | 512 slots | 1,024 slots | 2,048 slots |
| --- | ---: | ---: | ---: |
| LRU | 40.2095% | 35.8450% | 31.7770% |
| LFU | 53.6445% | 48.9515% | 44.3955% |
| Logistic regression | **38.9630%** | 35.2055% | **31.4450%** |
| Decision tree | 38.9915% | **35.1410%** | 31.4715% |

![Validation miss rate by policy and capacity](figures/miss_rate.png)

## Results by experiment

| Experiment | Data | Figures |
| --- | --- | --- |
| Four policies at three capacities | [Misses, gain and cost](tables/baselines.csv) | [Gain vs LRU](figures/gain_vs_lru.png) · [Time](figures/us_per_request.png) · [Memory](figures/peak_mib.png) |
| Ten consecutive blocks | [All policies and capacities](tables/validation_blocks.csv) | [Miss rates over time](figures/validation_blocks.png) |
| Model selection | [Full grid](tables/tuning.csv) · [Selected runs](tables/horizons.csv) · [Candidate sweeps](tables/candidate_counts.csv) | [Sensitivity](figures/sensitivity.png) |
| Classifiers on the internal training holdout | [Metrics](tables/classifiers.csv) · [Split checks](../../models/decision_tree/results/summary/leakage_checks.csv) | [Tree diagnostics](../../models/decision_tree/results/summary/classifier_metrics.png) |
| Returns after eviction | [Counts](tables/summary.csv) · [Distance bins](tables/return_distance.csv) | [Return curves](figures/return_distance.png) |
| Errors by object history | [Feature groups](tables/feature_errors.csv) | [Conditional rates](figures/feature_errors.png) |
| Stability of the learned policies | [Per block](tables/stability_blocks.csv) · [Capacity totals](tables/stability_summary.csv) | [Differences](figures/stability.png) |
| Ranking | [Candidate groups](tables/ranking.csv) · [Paired choices](tables/ranking_paired.csv) | [Own and shared candidates](figures/ranking.png) |

CSV rates are fractions. Columns ending in `_pp` use percentage points. In the tuning table, `eligible` marks rows allowed to win. Balanced tree rows are controls. The first eligible minimum wins ties. The three horizons use separately fitted models. The candidate sweeps keep those models fixed.

## Data and model details

[Pilot](../../results/pilot/) · [Window sweep](../../results/window_sweep/) · [Eight predictors](../../results/eight_features/) · [Five predictors](../../results/five_features/)

[LRU and LFU](../../models/lru_lfu/) · [Logistic regression](../../models/logistic_regression/) · [Decision tree](../../models/decision_tree/) · [Tree feature usage](../../models/decision_tree/results/summary/feature_usage_all_horizons.csv)
