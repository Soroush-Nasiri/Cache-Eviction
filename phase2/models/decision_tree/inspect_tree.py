"""Summarize which features the fitted decision tree uses and where."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from models.decision_tree.train import FEATURES, results_dir
from models.validation import parse_settings


ROOT = Path(__file__).resolve().parents[2]


def main():
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    out = results_dir(args.window, args.horizon)
    model = joblib.load(out / "decision_tree_pipeline.joblib")
    clf = model.named_steps["classifier"]
    tree = clf.tree_

    split_counts = {name: 0 for name in FEATURES}
    for idx in tree.feature:
        if idx >= 0:
            split_counts[FEATURES[idx]] += 1

    importance = dict(zip(FEATURES, clf.feature_importances_))
    table = pd.DataFrame([
        {
            "feature": name,
            "importance": importance[name],
            "split_count": split_counts[name],
            "importance_rank": 1 + sorted(importance.values(), reverse=True).index(importance[name]),
            "split_rank": 1 + sorted(split_counts.values(), reverse=True).index(split_counts[name]),
        }
        for name in FEATURES
    ]).sort_values(["importance", "split_count"], ascending=False)

    top = {
        "root_feature": FEATURES[tree.feature[0]],
        "root_threshold": float(tree.threshold[0]),
        "depth": int(clf.get_depth()),
        "leaves": int(clf.get_n_leaves()),
    }

    table.to_csv(out / "feature_usage.csv", index=False, float_format="%.12g")
    (out / "feature_usage.json").write_text(
        json.dumps({
            **top,
            "importance_order": table.feature.tolist(),
            "split_order": table.sort_values("split_count", ascending=False).feature.tolist(),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    def short(path):
        try:
            return path.relative_to(ROOT)
        except ValueError:
            return path

    print(short(out / "feature_usage.csv"))
    print(short(out / "feature_usage.json"))


if __name__ == "__main__":
    main()
