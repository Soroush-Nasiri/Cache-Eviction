# Decision Tree audit report (H=1000)

## Verdict

- Feature set is **valid and usable** for the tree baseline.
- Decision-tree preprocessing and online replay logic are **consistent** with dataset semantics.
- On validation replay, the tuned tree is **better than LRU** at all three capacities.

## Feature-quality checks

- Selected features: `frequency`, `last_gap`, `mean_gap`, `std_gap`, `seen_before_window`.
- Data profile (`results/five_features/profile.json`): 62,496 rows, 2,961 positives (4.7379%).
- Label association (`results/five_features/label_associations.csv`):
  - strongest linear signal: `frequency` (pearson 0.3646)
  - next useful signal: `seen_before_window` (0.1697)
  - gap features keep directional/availability signal
- MI ranking (`results/five_features/mutual_information.csv`) confirms selected features carry most available information from the five-feature set.

## Logic-consistency checks

- Missing gaps are encoded as `-1` for tree splits (same as `TreePreprocessor`).
- Online policy computes features from rolling history only (no future leakage).
- Eviction tie-break is LRU when scores are equal.

## Added tests

New file: `tests/test_decision_tree_policy.py`

- `test_internal_score_matches_sklearn_probability`
- `test_feature_encoding_uses_tree_sentinels`
- `test_equal_scores_keep_lru_tie_break`

All tests pass:

- `python -m unittest discover -s tests -v`
- 23 tests, all passed.

## Classifier metrics (internal train/validation split)

From `models/decision_tree/results/h1000/metrics.csv`:

- accuracy: 0.9501
- precision: 0.5426
- recall: 0.1102
- f1: 0.1832
- pr_auc: 0.3122
- roc_auc: 0.8550
- log_loss: 0.1890

## Replay tuning and final validation results

Tuning grid (`tuning.csv`) best params:

- criterion: gini
- class_weight: None
- max_depth: 6
- min_samples_leaf: 64

Tail-size sweep (`tail_size.csv`): miss rate improves from 0.35845 (tail=1) to 0.35141 (tail=16).

Final replay (`replay_results.json`):

- capacity 512: miss_rate 0.389915
- capacity 1024: miss_rate 0.351410
- capacity 2048: miss_rate 0.314715

## Better than LRU?

Using `models/lru_lfu/results.json` baseline:

- 512: 0.402095 -> 0.389915 (improvement: 0.01218 absolute)
- 1024: 0.358450 -> 0.351410 (improvement: 0.00704 absolute)
- 2048: 0.317770 -> 0.314715 (improvement: 0.003055 absolute)

So yes, the tree policy improves miss rate over LRU on validation in this setup.
