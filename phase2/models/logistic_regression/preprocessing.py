"""Train-only transformations for the five-predictor logistic regression baseline."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from models.common import CandidatePreprocessor, FLAGS, observations, write_outputs
from src.analyze_features import load_training_table
from src.build_dataset import SELECTED_FEATURES

LOG = ("frequency", "last_gap", "mean_gap", "normalized_recency")


def shape_values(raw):
    result = raw.copy()
    logged = result.columns.intersection(LOG)
    result[logged] = np.log1p(raw[logged])
    if "std_gap" in result:
        result["std_gap"] = np.sqrt(raw["std_gap"])
    return result


class LogisticPreprocessor(CandidatePreprocessor):
    def fit_observed(self, observed):
        self.numeric_ = [c for c in observed if c not in FLAGS]
        self.scaler_ = None
        if self.numeric_:
            if observed[self.numeric_].isna().all().any():
                raise ValueError("Each numeric predictor needs an observed training value")
            # StandardScaler ignores missing values when estimating training moments.
            self.scaler_ = StandardScaler().fit(shape_values(observed)[self.numeric_])

    def transform_observed(self, observed):
        if self.scaler_ is not None:
            observed[self.numeric_] = self.scaler_.transform(shape_values(observed)[self.numeric_])
        return observed.fillna(0.0)


def main():
    from src.plot_features import plot_preprocessing

    frame, _ = load_training_table()
    prep = LogisticPreprocessor()
    train = prep.fit_transform(frame)
    raw = observations(frame, SELECTED_FEATURES)
    stats = pd.DataFrame(index=raw.columns)
    stats["available"] = raw.count()
    stats["unavailable"] = raw.isna().sum()
    stats["before_scaling"] = ["log1p" if k in LOG else "sqrt" if k == "std_gap"
                               else "unchanged" for k in raw]
    stats["skew_raw"] = raw.skew()
    stats["skew_log1p"] = np.log1p(raw).skew()
    stats["skew_sqrt"] = np.sqrt(raw).skew()
    stats["skew_chosen"] = shape_values(raw).skew()
    stats.loc[prep.numeric_, "lr_center"] = prep.scaler_.mean_
    stats.loc[prep.numeric_, "lr_scale"] = prep.scaler_.scale_
    stats["lr_max_abs"] = train.abs().max()
    folder = write_outputs(__file__, frame, train, stats)
    plot_preprocessing(stats.loc[prep.numeric_], folder)


if __name__ == "__main__":
    main()
