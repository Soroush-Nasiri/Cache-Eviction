# Decision Tree Final Validation Report

## Data split and leakage checks

- Train/validation split is chronological by `request_index` decisions.
- Leakage guard: only training decisions satisfying `t + H < first_validation_request` are kept.
- Replay tuning uses train warm-up + validation evaluation (no test split usage).

Leakage check table: `leakage_checks.csv`.

## Main result

Decision Tree improves miss rate over LRU on all tested capacities and horizons.

### Capacity=1024 summary

- H=100: Tree=0.352065, LRU=0.358450, improvement=0.006385
- H=1000: Tree=0.351410, LRU=0.358450, improvement=0.007040
- H=10000: Tree=0.351355, LRU=0.358450, improvement=0.007095

## Feature usage

Feature order/importance and split counts are exported in:
- `feature_usage_all_horizons.csv`
- `../h100/feature_usage.json`, `../h1000/feature_usage.json`, `../h10000/feature_usage.json`

## Figures

- `miss_rate_vs_capacity.png`
- `improvement_over_lru.png`
- `tail_size_sweep.png`
- `feature_importance.png`
- `classifier_metrics.png`
