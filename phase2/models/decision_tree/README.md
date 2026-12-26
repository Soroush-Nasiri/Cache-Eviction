# Decision tree baseline

[Validation results](results/summary/final_report.md) · [Miss rates, timing and memory](results/summary/replay_comparison.csv) · [Split checks](results/summary/leakage_checks.csv)

At W = 50,000, H = 1,000 and 1,024 slots, the equal-weight tree missed 70,282 of 200,000 validation requests (35.1410%). LRU missed 71,690 (35.8450%). The same stream was used to choose the tree parameters, so this is a validation comparison.

## Preprocessing

Proposal section 3 and Phase 2 sections 4 and 5. Run from `phase2/` after [building the five-feature table](../../README.md).

```sh
python3 -m models.decision_tree.preprocessing
```

Preserve the original scale of every observed predictor. A threshold split can separate the missing marker −1 from all valid values, which are nonnegative.

| Predictor | Rule | Rows marked −1 |
| --- | --- | ---: |
| `frequency` | Keep counts | 0 |
| `last_gap` | Mark if frequency < 2 | 24,408 |
| `mean_gap` | Mark if frequency < 2 | 24,408 |
| `std_gap` | Mark if frequency < 3 | 37,318 |
| `seen_before_window` | Keep 0 or 1 | 0 |

All 14 observed zero dispersions stay zero. A missing marker gives the tree an option to split on availability. A shallow tree may spend a level doing so.

![Observed and unavailable values for the five tree predictors](results/preprocessing.png)

[Coverage, ranges and genuine zeros](results/preprocessing.csv) · [Transformer](preprocessing.py) · [Feature analysis](../../results/five_features/)

## Using raw inputs

```python
from models.decision_tree.preprocessing import TreePreprocessor

prep = TreePreprocessor()
X_train = prep.fit_transform(raw_train)
X_next = prep.transform(raw_candidates)
```

The transformer fixes the five-column order and has no distribution parameters to estimate. Keep `raw_train["label"]` separate. The CLI writes `models/decision_tree/data/train.csv` locally with identifiers, the five transformed columns and the label. Select only the five predictor columns from that export and skip further preprocessing. This step leaves the tree untrained.

## Classifier and cache policy

- `train` evaluates a fixed Gini tree (depth limit 8, minimum leaf size 64) on the last 20% of training decisions. [The shared split](../validation.py) keeps each decision together and excludes training rows whose label window reaches the holdout. Binary metrics use a threshold of 0.5. The `pr_auc` column stores average precision.
- `tune grid` fits the full training table for each configuration. At 1,024 slots and 16 candidates it selects the lowest validation miss rate among equal-weight trees (`class_weight=None`). Balanced-class rows are separate diagnostics. For H = 100 the best balanced rate is 35.2065%, while the equal-weight baseline is 35.3555%. Keep the latter for comparison with the proposed Phase 3 weighting scheme.
- [The policy](policy.py) evicts the least likely to return among the oldest 16 residents. Ties evict the oldest. It casts inputs to float32 before comparing with the fitted thresholds, matching scikit-learn. A saved score expires when the object is requested again or one of its requests leaves the window.
- `tune tail` varies the candidate count. `tune final` fixes it at 16, warms each cache on the first 600,000 requests and measures requests 600,001–800,000 at 512, 1,024 and 2,048 slots. Timing is the median of five replays. Peak memory is measured separately. The test suffix remains reserved.

## Reproduce the saved experiments

From `phase2/`, install [the dependencies](../../requirements-analysis.txt), place the trace at `../phase1/twitter_cluster52.csv` and keep the [LRU validation results](../lru_lfu/results.json) available. Build all horizons before generating the summary.

```sh
for h in 100 1000 10000; do
    python3 -m src.build_dataset --ml -W 50000 -H "$h"
    python3 -m models.decision_tree.train -H "$h"
    python3 -m models.decision_tree.tune grid -H "$h"
    python3 -m models.decision_tree.tune tail -H "$h"
    python3 -m models.decision_tree.tune final -H "$h"
    python3 -m models.decision_tree.inspect_tree -H "$h"
done
python3 -m models.decision_tree.make_report
```

Under `results/h<H>/`, `classifier_pipeline.joblib` is the internal diagnostic model and `decision_tree_pipeline.joblib` is the fitted cache policy model. Both models and per-row `validation_predictions.csv` files stay local. The summary checks the selected parameters and primary miss rates against the grid and candidate sweep before generating the CSV tables, PNG figures, Markdown and Word files. Use `--skip-docx` to omit Word generation.
