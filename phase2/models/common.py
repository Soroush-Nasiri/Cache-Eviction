"""Model-independent rules for raw candidate rows and local training exports."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

from src.analyze_features import observed_values
from src.build_dataset import ML_FEATURES, SELECTED_FEATURES

FLAGS = ("is_singleton", "seen_before_window")


def observations(frame, features):
    """Recover missing gaps before selecting or transforming columns."""
    columns = list(dict.fromkeys(["frequency", *features]))
    x = frame.loc[:, columns].astype(float)
    if not np.isfinite(x.to_numpy()).all() or (x < 0).any().any():
        raise ValueError("Expected finite, nonnegative raw features")
    flags = x.columns.intersection(FLAGS)
    if not x[flags].isin([0, 1]).all().all():
        raise ValueError("Binary predictors must be 0 or 1")
    return observed_values(x)[list(features)]


class CandidatePreprocessor(TransformerMixin, BaseEstimator):
    """Accept candidate DataFrames and keep a fixed feature order at replay time."""

    def __init__(self, features=SELECTED_FEATURES):
        self.features = features

    def fit(self, X, y=None):
        if (not self.features or len(set(self.features)) != len(self.features)
                or not set(self.features).issubset(ML_FEATURES)):
            raise ValueError("Select distinct predictors from ML_FEATURES")
        self.fit_observed(observations(X, self.features))
        self.columns_ = list(self.features)
        return self

    def fit_observed(self, observed):
        """By default no parameters need to be learned."""

    def transform(self, X):
        check_is_fitted(self, "columns_")
        return self.transform_observed(observations(X, self.columns_))

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "columns_")
        return np.asarray(self.columns_, dtype=object)


def write_outputs(module_file, frame, transformed, stats):
    """Keep row-level data local. Publish aggregate parameters and counts."""
    folder = Path(module_file).resolve().parent
    root = folder.parents[1]
    out = folder / "results"
    out.mkdir(exist_ok=True)
    stats.index.name = "feature"
    stats.to_csv(out / "preprocessing.csv", float_format="%.15g")
    if not transformed.index.equals(frame.index) or not np.isfinite(transformed).all().all():
        raise ValueError("Preprocessing changed row alignment or left invalid values")
    table = pd.concat([frame[["request_index", "object_id"]], transformed, frame["label"]], axis=1)
    local = folder / "data"
    local.mkdir(exist_ok=True)
    table.to_csv(local / "train.csv", index=False)

    def _short(path):
        try:
            return path.relative_to(root)
        except ValueError:
            return path

    print(f"{len(table):,} rows saved to {_short(local / 'train.csv')}")
    return out
