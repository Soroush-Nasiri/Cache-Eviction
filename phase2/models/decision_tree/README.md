# Decision tree · Preprocessing

Proposal section 3 and Phase 2 section 4. Run from `phase2/` after [building the five-feature table](../../README.md).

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

## Using raw inputs later

```python
from models.decision_tree.preprocessing import TreePreprocessor

prep = TreePreprocessor()
X_train = prep.fit_transform(raw_train)
X_next = prep.transform(raw_candidates)
```

The transformer fixes the five-column order and has no distribution parameters to estimate. Keep `raw_train["label"]` separate. The CLI writes `models/decision_tree/data/train.csv` locally with identifiers, the five transformed columns and the label. Select only the five predictor columns from that export and skip further preprocessing. This step leaves the tree untrained.

## Replay, tuning and horizons

`policy.py` plugs the fitted model into the cache. Run from `phase2/`, with the trace at `../phase1/twitter_cluster52.csv`. Repeat for H = 100, 1000 and 10000:

```sh
python3 -m src.build_dataset --ml -W 50000 -H 1000     # training table
python3 -m models.decision_tree.train -H 1000          # classifier metrics
python3 -m models.decision_tree.tune grid -H 1000      # miss rate grid (tree params)
python3 -m models.decision_tree.tune tail -H 1000      # miss rate by candidate count
python3 -m models.decision_tree.tune final -H 1000     # 3 capacities, time, memory
python3 -m models.decision_tree.inspect_tree -H 1000   # feature usage order in the fitted tree
python3 -m models.decision_tree.make_report             # plots + leakage table + markdown/docx report
```

Outputs go to `results/h<H>/`. `classifier_pipeline.joblib` comes from the internal 80/20 split of the training part; `decision_tree_pipeline.joblib` is trained on all training candidates and used for replay. Pass `-W 50000` to `build_dataset`, whose own default is 10000.
