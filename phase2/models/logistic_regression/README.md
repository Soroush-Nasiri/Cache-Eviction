# Logistic regression and cache eviction

Proposal sections 3 and 5 · Phase 2 sections 4 and 5

The fitted model ranks the 16 least recently used residents on a full-cache miss. The [online policy](policy.py) evicts the resident with the lowest log-odds of returning. The sigmoid preserves this order. A tie evicts the least recently used candidate. The policy records the incoming request after the decision.

## Preprocessing

After [building the five-feature table](../../README.md), run this optional command from `phase2/` to export transformed inputs.

```sh
python3 -m models.logistic_regression.preprocessing
```

| Predictor | Operation on available training values |
| --- | --- |
| `frequency` | log(1 + x), then standardize |
| `last_gap`, `mean_gap` | log(1 + x), then standardize |
| `std_gap` | Square root, then standardize |
| `seen_before_window` | Keep 0 or 1 |

Fit each center and population SD on observed training values. Use frequency to identify unavailable gaps before transforming. Replace missing values with zero after standardization so they have zero contribution to the linear score. The five-column representation has no explicit indicator for a missing gap. No candidates are dropped.

The square root reduces gap SD skewness from 1.29 to 0.08. Logarithms reduce the influence of the long frequency tail. These choices leave the middle peak in the mean-gap return rate as a limitation of a linear score.

![Training skewness before and after the chosen transformations](results/preprocessing.png)

[Training moments and diagnostics](results/preprocessing.csv) · [Transformer](preprocessing.py) · [Feature analysis](../../results/five_features/)

## Using the transformer directly

```python
from models.logistic_regression.preprocessing import LogisticPreprocessor

prep = LogisticPreprocessor()
X_train = prep.fit_transform(raw_train)
X_next = prep.transform(raw_candidates)
```

The transformer selects the five predictors by name. Fit it inside each training split and reuse the fitted transformation at replay time. Keep `raw_train["label"]` separate. The CLI writes `models/logistic_regression/data/train.csv` locally with identifiers, the five transformed columns and the label. When using that full-training export, select the five predictor columns directly and skip further preprocessing. No classifier is fitted by this command.

## Classifier diagnostics and policy validation

Both commands fit a fresh pipeline on raw columns from `SELECTED_FEATURES`. The transformed export above is optional. Passing it through the pipeline a second time would distort the inputs.

| Command | Fit data | Evaluation data | Output |
| --- | --- | --- | --- |
| [`train`](train.py) | First 80% of sampled training decisions, with boundary exclusions | Last 20% of decisions within the training prefix | `metrics.csv`, local `classifier_pipeline.joblib` and local `validation_predictions.csv` |
| [`tune`](tune.py) | All eligible candidates from requests 1–600,000 | Requests 600,001–800,000, after warming each policy on requests 1–600,000 | `tuning.csv`, `tail_size.csv`, `replay_results.json` and local `logistic_regression_pipeline.joblib` |

**Internal holdout.** Keep all 16 candidates of a decision together. Exclude training decisions whose label reaches or crosses the first holdout request. At H = 1,000 this leaves 49,872 fitting rows and 12,512 holdout rows, with 112 rows excluded. Feature selection previously used the full training prefix, so these scores serve as diagnostics. The classifier uses L2 regularization, `C=1`, no class weights and a probability threshold of 0.5. The `pr_auc` column records scikit-learn's average precision. The cache uses ranks and never applies that threshold.

**Validation replay.** For each H, `grid` evaluates four values of C with and without balanced class weights at 1,024 slots. The smallest miss rate wins, with ties resolved by grid order. The `tail` stage varies the number of candidates. The `final` stage measures the selected model with the shared 16-candidate rule, using three capacities, ten blocks, five timing runs and a separate memory pass. All stages stop before request 800,001.

## Reproduce the saved experiments

Run from `phase2/` using the [project setup](../../README.md). Place the trace at `../phase1/twitter_cluster52.csv`. The explicit window matters because the dataset builder also supports the earlier 10,000-request pilot.

```sh
for h in 100 1000 10000; do
    python3 -m src.build_dataset --ml -W 50000 -H "$h"
    python3 -m models.logistic_regression.train -H "$h"
    python3 -m models.logistic_regression.tune grid -H "$h"
    python3 -m models.logistic_regression.tune tail -H "$h"
done
python3 -m models.logistic_regression.tune final -H 1000
python3 -m models.logistic_regression.plot_results
```

| H | Classifier diagnostics | Tuning at 1,024 slots | Best validation miss rate |
| ---: | --- | --- | ---: |
| 100 | [Metrics](results/h100/metrics.csv) | [Grid](results/h100/tuning.csv) | 35.2040% |
| 1,000 | [Metrics](results/h1000/metrics.csv) | [Grid](results/h1000/tuning.csv) | 35.2055% |
| 10,000 | [Metrics](results/h10000/metrics.csv) | [Grid](results/h10000/tuning.csv) | 35.2075% |

The [candidate-count sweeps](../../evaluation/results/tables/candidate_counts.csv) cover all three horizons for both learned policies. The logistic [three-capacity replay](results/h1000/replay_results.json) uses H = 1,000, the shared feature-study setting. Its best configuration (`C=1`, no class weights) incurred three more misses than the best H = 100 configuration over 200,000 requests. At H = 1,000 and 1,024 slots, logistic regression recorded 70,411 misses and LRU recorded 71,690.

![Miss rates by capacity, validation block and candidate count, with coefficients](results/validation.png)
![Validation grid for all three horizons](results/tuning.png)

To create a separate replay chart at another setting, run `grid`, `tail`, `final` and `plot_results` with matching `-W` and `-H` after building the matching table. Custom figures go in that setting's results folder. The default chart command reads all three saved grids. Individual predictions and fitted pipelines are ignored by Git.

Run `python3 -m unittest discover -s tests -p test_logistic_regression.py -v` to check the split, sliding history, score equivalence, eviction decisions and ties.
