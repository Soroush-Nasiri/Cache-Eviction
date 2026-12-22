"""Rebuild the training analyses, model inputs and existing validation figure."""

from models.decision_tree import preprocessing as tree
from models.logistic_regression import preprocessing as logistic
from models.lru_lfu import plot_results
from . import analyze_features, mutual_information, plot_window_sweep, preprocessing, window_sweep
from .build_dataset import HORIZON, TRACE, WINDOW, build


def main():
    build(TRACE, 10_000, HORIZON)
    window_sweep.main()
    plot_window_sweep.main()
    build(TRACE, WINDOW, HORIZON, ml=True)
    for full in (True, False):
        analyze_features.analyze(full=full)
        mutual_information.main(full=full)
    preprocessing.main()  # Original eight-feature comparison
    logistic.main()
    tree.main()
    plot_results.main()  # Read the team's saved validation JSON


if __name__ == "__main__":
    main()
