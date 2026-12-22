# Eight-feature study · Proposal sections 2 and 3

This exploratory comparison uses the same 62,496 candidates as the
[final five-feature analysis](../five_features/). The [profile](profile_ml_w50000_h1000.json)
records the training settings. The model folders default to the selected five.

Run from `phase2/` after installing the analysis dependencies.

```sh
python3 -m src.build_dataset --ml -W 50000 -H 1000
python3 -m src.analyze_features --full
python3 -m src.mutual_information --full
python3 -m src.preprocessing
```

| Predictor | Value available before decision t |
| --- | --- |
| `recency` | t minus the most recent request position, capped at W+1 if absent. |
| `frequency` | Number of occurrences in [t−W, t). |
| `last_gap` | Distance between the two most recent occurrences in the window. |
| `is_singleton` | 1 if frequency equals one. |
| `mean_gap` | Mean of all consecutive gaps in the window. |
| `std_gap` | Population standard deviation of at least two gaps, with divisor equal to the gap count. |
| `seen_before_window` | 1 if the object occurred strictly before t−W. Requires tracking older IDs. |
| `normalized_recency` | Recency divided by mean gap. |

The training CSV encodes missing gaps and ratios as zero. For descriptive
analysis, `last_gap`, `mean_gap` and `normalized_recency` require frequency ≥ 2
(38,088 rows). `std_gap` requires frequency ≥ 3 (25,178 rows). This rule
preserves 14 genuine zero standard deviations. No ninth indicator is needed.

## Reading the results

- [Feature correlations](correlations.png)
  show Pearson linear correlations above the diagonal and Spearman rank
  correlations below. The table at right compares each feature to the binary
  label. Each pair uses its own [sample count](pairwise_counts.csv).
  A constant feature gives an undefined correlation. For example, all rows
  with an observed gap have `is_singleton = 0`.
- [Label associations](label_associations.csv)
  compare observed correlations with those from the zero-encoded matrix.
  The two analyses answer different questions. For example, the Spearman
  coefficient for gap dispersion changes from −0.051 among observed values
  to +0.194 with placeholders. The latter also reflects history availability.
- [Grouped return rates](return_rates.png)
  reveal non-monotone relationships. Mean gap has a rank correlation near
  zero, yet the middle fifth returned 14.57% of the time compared with
  0.71% and 2.77% in the lowest and highest fifths. Exact cutoffs and counts
  are in [return_rates.csv](return_rates.csv).
- [History within frequency groups](frequency_by_history.csv)
  distinguishes objects observed before the window. Among singletons, the
  return rate was 1.39% with older history and 0.49% without it.
- [Five consecutive training blocks](spearman_by_time.csv)
  show that frequency has the largest absolute rank correlation with the
  label throughout (0.251 to 0.282). Mean gap and normalized recency have
  almost opposite rankings (ρ = −0.9997 overall). Recency varies little
  among the 16 oldest residents, so dividing by mean gap mostly reverses its order.

These are descriptive comparisons of sampled LRU candidates. Rows share
decisions, objects recur, and label windows overlap. The results do not
assume independent observations or establish improvements in cache miss
rate. See the [selection rationale](../five_features/) for the five shared inputs.

## Mutual information with the return label

Run `python3 -m src.mutual_information --full` from `phase2/` after building the
eight-feature training CSV at W = 50,000 and H = 1,000. The script writes the
[comparison](mutual_information.csv),
[figure](mutual_information.png) and
[bin sensitivity results](mi_sensitivity.csv).

The empirical label entropy is 0.27516 bits per candidate. We compute
mutual information from the observed joint proportions of the feature
groups and the binary label, using logarithms to base 2. Binary flags retain
both values. Frequency uses the same count groups as the return-rate plot.
The continuous predictors use 20 quantile groups on their available rows,
merging duplicate edges to keep ties together. Changing the target count to
5, 10 or 40 preserves the ordering by total information here. The estimates
depend on binning and can be biased upward in finite samples.

The figure compares two quantities.

- The table shows `observed_mi_bits`, Pearson and Spearman on the same
  observed rows for each feature. These subsets have different base rates.
- The bars use all 62,496 rows. Missing history forms a separate category.
  For an availability indicator A, the chain rule gives
  `total_bits = I(A; Y) + P(A=1) × I(binned value; Y | A=1)`.
  The first term is `availability_bits`, the second is `weighted_value_bits`.
  The `standalone_bits` check merges the 14 true zero dispersions with
  placeholders as in the raw column, while retaining positive values in
  their original bins. The total for gap SD changes by under 0.00001 bits.

Frequency ranks first with 0.06414 bits, or 23.31% of label entropy.
About 63% of the 0.05604 bits for gap SD comes from having enough history.
Both gap availability and the singleton flag follow from frequency.
Mean gap has a near-zero rank correlation but carries 0.05074 bits among
rows with a gap. The grouped return rates show why this is possible.

The `given_*` columns measure additional information conditional on a
single binned feature via the difference between joint and marginal MI.
Normalized recency adds only 0.00059 bits given mean gap. Conditional
estimates are especially sensitive to sparse group combinations. Individual
MI values overlap and cannot be summed to estimate model performance.

For a noise comparison, the script cyclically shifts the label sequence by
200 offsets evenly spaced from 50 to 3,856 decisions, keeping each block of
16 labels intact. Recency's 0.00016 bits falls below the shifted median
(0.00021). These shifts are descriptive checks only. Assess actual eviction
benefits using validation replay.

## Preprocessing for the two baselines

Run `python3 -m src.preprocessing` from `phase2/` to reproduce the
[training statistics](preprocessing.csv),
[example transformations](preprocessing_examples.csv)
and [skewness comparison](preprocessing.png).
The command fits the transformations on the 62,496 raw training candidates.
It leaves the CSV unchanged and does not fit a classifier.

| Raw features | Logistic regression | Decision tree |
| --- | --- | --- |
| `recency` | Standardize | Keep observed values |
| `frequency`, `last_gap`, `mean_gap`, `normalized_recency` | Apply log(1 + x), then standardize | Keep observed values |
| `std_gap` | Take square root, then standardize | Keep observed values |
| `is_singleton`, `seen_before_window` | Keep binary | Keep binary |
| Undefined gaps and ratios | Use 0 after standardization | Use −1 |

First recover missing values from raw frequency. An observed gap needs at
least two occurrences, and dispersion needs three. For logistic regression,
fit the mean and population SD of each transformed numeric column on its
observed training values. The zero used for missing values then contributes
zero to the linear score. The availability threshold for dispersion has no
separate indicator in this eight-feature baseline. For a tree, −1 is below
every valid input and can be separated by a split. The 14 genuine zero
dispersions remain distinguishable from undefined values in both pipelines.

The logistic transformations reduce extreme magnitudes and make numeric
scales more comparable under regularization. Square root reduces observed
gap SD skewness from 1.29 to 0.08, while log(1 + x) gives −1.42.
The tree uses ordered thresholds, so it needs no scale normalization.
These are initial choices. Compare policies on validation before drawing
conclusions about miss rate.
