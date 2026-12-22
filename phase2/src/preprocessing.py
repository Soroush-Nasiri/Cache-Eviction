"""Reproduce the original eight-feature comparison using the two model packages."""

import numpy as np
import pandas as pd

from models.common import FLAGS, observations
from models.decision_tree.preprocessing import TreePreprocessor
from models.logistic_regression.preprocessing import LogisticPreprocessor, LOG, shape_values
from .analyze_features import load_training_table
from .build_dataset import ML_FEATURES


NUMERIC = [name for name in ML_FEATURES if name not in FLAGS]


def CachePreprocessor(model, features=ML_FEATURES):
    """Compatibility entry point for the original eight-feature pilot."""
    if model == "logistic":
        return LogisticPreprocessor(features)
    if model == "tree":
        return TreePreprocessor(features)
    raise ValueError("Expected 'logistic' or 'tree'")


def main():
    from .plot_features import plot_preprocessing

    frame, folder = load_training_table(full=True)
    X = frame[list(ML_FEATURES)]
    raw = observations(X, ML_FEATURES)
    shaped = shape_values(raw)
    prep = CachePreprocessor("logistic")
    lr = prep.fit_transform(X)
    tree = CachePreprocessor("tree").fit_transform(X)
    stats = pd.DataFrame(index=pd.Index(ML_FEATURES, name="feature"))
    stats["available"] = raw.count()
    stats["unavailable"] = raw.isna().sum()
    stats["before_scaling"] = "unchanged"
    stats.loc[list(LOG), "before_scaling"] = "log1p"
    stats.loc["std_gap", "before_scaling"] = "sqrt"
    stats["skew_raw"] = raw.skew()
    stats["skew_log1p"] = np.log1p(raw).skew()
    stats["skew_sqrt"] = np.sqrt(raw).skew()
    stats["skew_chosen"] = shaped.skew()
    stats.loc[NUMERIC, "lr_center"] = prep.scaler_.mean_
    stats.loc[NUMERIC, "lr_scale"] = prep.scaler_.scale_
    stats["lr_max_abs"] = lr.abs().max()
    stats["tree_min"] = tree.min()
    stats["tree_max"] = tree.max()
    stats.to_csv(folder / "preprocessing.csv", float_format="%.12g")
    plot_preprocessing(stats.loc[NUMERIC], folder)

    # Show each missing-history case and a genuine zero SD for comparison.
    cases = {"one access": raw.frequency == 1, "two accesses": raw.frequency == 2,
             "regular gaps": raw.std_gap == 0, "unequal gaps": raw.std_gap > 0}
    previews = []
    for case, mask in cases.items():
        if mask.any():
            idx = mask.idxmax()
            for name, values in [("raw", X), ("logistic", lr), ("tree", tree)]:
                previews.append({"case": case, "source_row_zero_based": idx,
                                 "representation": name, **values.loc[idx]})
    pd.DataFrame(previews).to_csv(folder / "preprocessing_examples.csv",
                                 index=False, float_format="%.10g")
    print(stats.round(4).to_string())


if __name__ == "__main__":
    main()
