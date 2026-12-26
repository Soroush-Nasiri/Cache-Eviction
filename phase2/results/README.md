# Training data and feature studies

[All validation results](../evaluation/results/) · [Experiment runner](../run_all.py) · [Data pipeline](../src/build_dataset.py)

The training studies below use only the first 600,000 requests. The two learned policies use the same five raw predictors. Each model fits its own preprocessing.

| Study | Question | Outputs |
| --- | --- | --- |
| [Pilot](pilot/) | How many candidates have an observable gap in 10,000 requests? | [Training profile](pilot/profile_w10000_h1000.json) |
| [Window sweep](window_sweep/) | How does history coverage change from W = 5,000 to 100,000? | [Measurements](window_sweep/window_sweep_h1000.csv) · [Plot](window_sweep/window_sweep_h1000.png) |
| [Eight features](eight_features/) | Which signals overlap or depend on frequency? | [Correlations](eight_features/correlations.png) · [Mutual information](eight_features/mutual_information.png) |
| [Five features](five_features/) | What information remains in the selected inputs? | [Distributions](five_features/descriptive.csv) · [Return rates](five_features/return_rates.png) · [Within-decision comparisons](five_features/within_decision.png) |

## Training profiles for W = 50,000

| Horizon | Selected predictors | Original predictors |
| ---: | --- | --- |
| 100 | [Five](five_features_w50000_h100/profile.json) | [Eight](eight_features_w50000_h100/profile_ml_w50000_h100.json) |
| 1,000 | [Five](five_features/profile.json) | [Eight](eight_features/profile_ml_w50000_h1000.json) |
| 10,000 | [Five](five_features_w50000_h10000/profile.json) | [Eight](eight_features_w50000_h10000/profile_ml_w50000_h10000.json) |

The two non-default horizons have training profiles and model experiments. The detailed feature study uses H = 1,000. Row-level candidate tables go to the local `phase2/data/` directory.
