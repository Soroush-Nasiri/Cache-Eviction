# Decision tree validation

Over 200,000 validation requests per run, the equal-weight tree had fewer misses than LRU in 9 of 9 comparisons, tied in 0 and had more misses in 0. These measurements use the same stream as tuning.

| Horizon | Slots | Misses | Tree | LRU | Gain (pp) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 512 | 78,677 | 39.3385% | 40.2095% | +0.8710 |
| 100 | 1024 | 70,711 | 35.3555% | 35.8450% | +0.4895 |
| 100 | 2048 | 63,114 | 31.5570% | 31.7770% | +0.2200 |
| 1000 | 512 | 77,983 | 38.9915% | 40.2095% | +1.2180 |
| 1000 | 1024 | 70,282 | 35.1410% | 35.8450% | +0.7040 |
| 1000 | 2048 | 62,943 | 31.4715% | 31.7770% | +0.3055 |
| 10000 | 512 | 78,285 | 39.1425% | 40.2095% | +1.0670 |
| 10000 | 1024 | 70,271 | 35.1355% | 35.8450% | +0.7095 |
| 10000 | 2048 | 62,801 | 31.4005% | 31.7770% | +0.3765 |

Gain is the LRU miss rate minus the tree miss rate in percentage points.

![Miss rate by capacity](miss_rate_vs_capacity.png)

![Change from LRU](improvement_over_lru.png)

## Chronological holdout

All 3 internal splits passed both checks. Each training label must end before the first holdout decision. No eviction decision may appear in both parts.

| Horizon | Train rows | Held out | Last train | First held | Guard | Overlap |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 50080 | 12528 | 491917 | 492065 | True | 0 |
| 1000 | 49872 | 12512 | 490051 | 491183 | True | 0 |
| 10000 | 48096 | 12304 | 474334 | 484336 | True | 0 |

The fixed classifier uses a chronological holdout within training. Last train and first held give request indices. Overlap counts shared decisions. AP is average precision.

![Classifier metrics](classifier_metrics.png)

## Classifier metrics

The classifier uses a probability threshold of 0.5. The eviction policy uses the ranking of reuse probabilities, with the oldest candidate first on a tie.

| Horizon | ROC AUC | AP | Log loss | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 0.7392 | 0.0331 | 0.0760 | 0.0000 | 0.0000 | 0.0000 |
| 1000 | 0.8550 | 0.3122 | 0.1890 | 0.5426 | 0.1102 | 0.1832 |
| 10000 | 0.8915 | 0.7626 | 0.3257 | 0.7413 | 0.6357 | 0.6844 |

## Cache policy selection

For each horizon, the grid selects the equal-weight configuration with the lowest validation miss rate. Balanced runs remain separate. The policy fits all training candidates and reuses the selected configuration across capacities.

| Horizon | Criterion | Depth limit | Min. leaf |
| ---: | ---: | ---: | ---: |
| 100 | gini | 6 | 64 |
| 1000 | gini | 6 | 64 |
| 10000 | entropy | 8 | 64 |

The sweep varies the number of oldest residents scored on each eviction. Feature importance measures the share of impurity reduction in the fitted policy tree.

![Candidate sweep](tail_size_sweep.png)

![Feature importance](feature_importance.png)
