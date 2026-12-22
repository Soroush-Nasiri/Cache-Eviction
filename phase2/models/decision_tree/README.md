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
