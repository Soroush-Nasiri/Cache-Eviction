# Logistic regression · Preprocessing

Proposal section 3 and Phase 2 section 4. Run from `phase2/` after [building the five-feature table](../../README.md).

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

## Using raw inputs later

```python
from models.logistic_regression.preprocessing import LogisticPreprocessor

prep = LogisticPreprocessor()
X_train = prep.fit_transform(raw_train)
X_next = prep.transform(raw_candidates)
```

The transformer selects the five predictors by name. Fit it inside each training split and reuse the fitted transformation at replay time. Keep `raw_train["label"]` separate. The CLI writes `models/logistic_regression/data/train.csv` locally with identifiers, the five transformed columns and the label. When using that full-training export, select the five predictor columns directly and skip further preprocessing. No classifier is fitted by this command.
