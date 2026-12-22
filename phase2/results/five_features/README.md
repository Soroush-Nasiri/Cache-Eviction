# Five predictors of cache reuse

**Proposal sections 2, 3 and 5 · Phase 2 data analysis**

The [training profile](profile.json) covers **3,906 LRU eviction decisions** with 16 candidates each. Of 62,496 candidate rows, **2,961 (4.74%)** returned in the next 1,000 requests. All results below use the training prefix with W = 50,000. The unit is a candidate at a decision. A single object can occur in many decisions.

**Frequency is the strongest individual predictor in this sample.** Its median was 14 for candidates that returned and 2 for the others. Some gap features carry information even when their rank correlation with the label is nearly zero.

## From eight features to five

We retained two direct measures of reuse, two summaries of gap history and one indicator of earlier activity. [The eight-feature study](../eight_features/) explains the exclusions.

- We still use recency to select the 16 candidates. Within that group, `recency` had only 0.00016 bits of marginal information, below the shifted-label median of 0.00021.
- `normalized_recency` almost reverses the order of `mean_gap` (Spearman ρ = −0.9997). It added 0.00059 bits conditional on grouped mean gap.
- `is_singleton` equals `frequency == 1`. Dropping it reduces duplication. A linear model could still benefit from that particular threshold, which can be checked later on validation.

| Feature in training order | Definition at the decision | Observed rows | Coverage |
| --- | --- | ---: | ---: |
| `frequency` | Occurrences in the preceding W requests | 62,496 | 100% |
| `last_gap` | Distance between the two most recent occurrences in W | 38,088 | 60.94% |
| `mean_gap` | Mean distance between consecutive occurrences in W | 38,088 | 60.94% |
| `std_gap` | Population SD of at least two consecutive gaps in W | 25,178 | 40.29% |
| `seen_before_window` | 1 if the ID occurred before the start of W | 62,496 | 100% |

Gap lengths use request positions. The older-history flag requires storing IDs beyond W. This memory cost belongs in future policy comparisons. The raw CSV stores zeros for unavailable gaps. Frequency reconstructs availability and preserves 14 genuine zero values of `std_gap`.

## Associations with the label

Pearson and Spearman use observed rows for each feature. Total mutual information (MI) includes a separate group for unavailable history. The last column estimates additional MI given the **grouped** frequency, so it may include residual differences within a frequency group.

| Feature | Pearson r | Spearman ρ | MI on observed rows, bits | Total MI, bits | MI given frequency group, bits |
| --- | ---: | ---: | ---: | ---: | ---: |
| `frequency` | +0.365 | +0.264 | 0.06414 | 0.06414 | 0 |
| `last_gap` | −0.063 | +0.024 | 0.02088 | 0.03273 | 0.00393 |
| `mean_gap` | −0.075 | −0.002 | 0.05074 | 0.05093 | 0.00474 |
| `std_gap` | −0.082 | −0.051 | 0.05176 | 0.05604 | 0.00611 |
| `seen_before_window` | +0.170 | +0.170 | 0.02448 | 0.02448 | 0.00401 |

![Pearson and Spearman correlations among predictors and with the label](correlations.png)

**Gap features overlap.** Last and mean gap have Pearson r = 0.869. They are identical on the 12,910 rows with exactly two occurrences. Mean gap and gap SD have Spearman ρ = 0.845 where both are available. Correlated predictors can make individual logistic coefficients difficult to interpret. Measure the effect of removing one at a time during validation.

[Descriptive statistics](descriptive.csv) · [Pearson](pearson.csv) · [Spearman](spearman.csv) · [Pairwise counts](pairwise_counts.csv) · [Label associations](label_associations.csv)

Treating missing values as raw zeros changes the gap SD rank correlation from −0.051 to +0.194. Those zeros capture how much history exists. Compare [encoded Pearson](pearson_encoded.csv) and [encoded Spearman](spearman_encoded.csv) with the observed matrices.

## What mutual information adds

![Mutual information separated into gap availability and measured values](mutual_information.png)

Label entropy is 0.27516 bits per candidate. Frequency accounts for 23.31% of this entropy under the chosen grouping. For gap SD, 0.03519 of 0.05604 bits (about 63%) comes from whether two gaps exist. Frequency already determines this. Individual MI estimates overlap and cannot be summed.

We use empirical joint frequencies and base-2 logarithms. Binary values keep their two states. Frequency uses count groups. Gap values use up to 20 quantile groups with tied edges merged. For an availability indicator A, total MI equals `I(A; Y) + P(A=1) × I(group; Y | A=1)`. The MI ordering was stable for 5, 10, 20 and 40 target quantiles. Sparse bins can inflate estimates. The 200 label shifts preserve decision groups and serve as a noise reference only.

[MI decomposition and conditional estimates](mutual_information.csv) · [Sensitivity to binning](mi_sensitivity.csv)

## Return patterns and stability

![Fraction of candidates returning by frequency, flag and gap quintiles](return_rates.png)

The middle fifth of observed mean gaps had a **14.57%** return rate. The lowest and highest fifths had rates of **0.71%** and **2.77%**. The rise and fall explain why the rank correlation is near zero. A tree can isolate a middle range with two thresholds. A single monotone transformation in logistic regression cannot capture that shape on its own.

![Earlier history within frequency groups and correlations over five training blocks](history_and_time.png)

Of the 24,408 singletons, 8,335 had an earlier record outside W. Their return rate was **1.39%** (116/8,335) versus **0.49%** (79/16,073) among first observations. Even without a gap, frequency and older history are available. Across five consecutive request blocks, frequency kept the strongest absolute rank correlation with the label (0.251 to 0.282).

[Return rates with bin boundaries](return_rates.csv) · [Frequency and earlier history](frequency_by_history.csv) · [Correlations by time](spearman_by_time.csv)

## Comparing candidates at the same miss

![Relative feature values for returning and non-returning candidates at the same eviction](within_decision.png)

At 2,113 decisions both outcomes occurred. We paired each returning candidate with every non-returning one at the same miss. Across 42,263 pairs the returning candidate had a higher frequency **82.19%** of the time, tied in **5.27%** and had a lower frequency in **12.54%**. Only 14,078 pairs had gap SD available on both sides.

This is a [pair comparison](within_decision.csv). Decisions with more opposite-label pairs receive more weight. Candidates repeat and label horizons overlap. These percentages measure descriptive ordering. Classifier accuracy and changes in cache miss rate require separate evaluation.

[Reproduction commands](../../README.md) · [Logistic regression preprocessing](../../models/logistic_regression/) · [Decision tree preprocessing](../../models/decision_tree/)
