"""Unweighted tree inputs. Preserve valid values, including zero gap dispersion."""

import pandas as pd

from models.common import CandidatePreprocessor, observations, write_outputs
from src.analyze_features import load_training_table
from src.build_dataset import SELECTED_FEATURES


class TreePreprocessor(CandidatePreprocessor):
    def transform_observed(self, observed):
        # A negative value can be separated from all valid inputs by a split.
        return observed.fillna(-1.0)


def main():
    from src.plot_features import plot_tree_coverage

    frame, _ = load_training_table()
    train = TreePreprocessor().fit_transform(frame)
    raw = observations(frame, SELECTED_FEATURES)
    stats = pd.DataFrame({
        "available": raw.count(), "sentinel_count": train.eq(-1).sum(),
        "valid_zeros": train.eq(0).sum(), "minimum_observed": raw.min(),
        "maximum_observed": raw.max(), "observed_pct": 100 * raw.notna().mean(),
    })
    folder = write_outputs(__file__, frame, train, stats)
    plot_tree_coverage(stats, folder)


if __name__ == "__main__":
    main()
