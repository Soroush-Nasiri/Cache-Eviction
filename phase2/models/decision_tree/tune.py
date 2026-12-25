"""Tune decision tree by validation miss rate, then measure the chosen model."""

import argparse
import json
import platform
import statistics
import sys
from functools import partial
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from models.decision_tree.policy import DecisionTreePolicy
from models.decision_tree.preprocessing import TreePreprocessor
from models.decision_tree.train import FEATURES, parse_settings, results_dir
from src.analyze_features import load_training_table
from src.build_dataset import TRACE, TRAIN_SIZE


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "lru_lfu"))
from simulate import load_trace, peak_memory, replay  # noqa: E402


VAL_END = 800_000
MAX_DEPTH_VALUES = [6, 8, 12]
MIN_LEAF_VALUES = [16, 64]
CLASS_WEIGHTS = [None, "balanced"]
CRITERIA = ["gini", "entropy"]


def fit(frame, *, max_depth, min_samples_leaf, class_weight, criterion):
    pipeline = Pipeline([
        ("preprocessor", TreePreprocessor(features=FEATURES)),
        ("classifier", DecisionTreeClassifier(max_depth=max_depth,
                                               min_samples_leaf=min_samples_leaf,
                                               class_weight=class_weight,
                                               criterion=criterion,
                                               random_state=0)),
    ])
    return pipeline.fit(frame[FEATURES], frame["label"])


def main():
    parser = argparse.ArgumentParser(description="Decision-tree cache-policy evaluation")
    parser.add_argument("stage", choices=["grid", "tail", "final"])
    args = parse_settings(parser)
    stage, window = args.stage, args.window
    out = results_dir(window, args.horizon)
    out.mkdir(parents=True, exist_ok=True)
    frame, _ = load_training_table(window, args.horizon)
    ids = load_trace(TRACE, limit=VAL_END)
    warmup, measured = ids[:TRAIN_SIZE], ids[TRAIN_SIZE:]

    def miss_rate(pipeline, capacity=1024, tail_size=16):
        policy = DecisionTreePolicy(capacity, pipeline, tail_size, window)
        misses, _, _ = replay(policy, warmup, measured)
        return sum(misses) / len(measured)

    if stage == "grid":
        rows = []
        for criterion in CRITERIA:
            for class_weight in CLASS_WEIGHTS:
                for max_depth in MAX_DEPTH_VALUES:
                    for min_samples_leaf in MIN_LEAF_VALUES:
                        pipeline = fit(frame, max_depth=max_depth,
                                       min_samples_leaf=min_samples_leaf,
                                       class_weight=class_weight,
                                       criterion=criterion)
                        rate = miss_rate(pipeline)
                        rows.append({"criterion": criterion,
                                     "class_weight": str(class_weight),
                                     "max_depth": str(max_depth),
                                     "min_samples_leaf": min_samples_leaf,
                                     "miss_rate": rate})
                        print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / "tuning.csv", index=False)
        return

    table = pd.read_csv(out / "tuning.csv", keep_default_na=False)
    best = table.loc[table.miss_rate.idxmin()]
    params = {
        "criterion": best.criterion,
        "class_weight": None if best.class_weight == "None" else best.class_weight,
        "max_depth": None if best.max_depth == "None" else int(best.max_depth),
        "min_samples_leaf": int(best.min_samples_leaf),
    }
    model = fit(frame, **params)
    joblib.dump(model, out / "decision_tree_pipeline.joblib")

    if stage == "tail":
        tails = [{"tail_size": k, "miss_rate": miss_rate(model, tail_size=k)}
                 for k in (1, 4, 8, 16, 32, 64)]
        pd.DataFrame(tails).to_csv(out / "tail_size.csv", index=False)
        print(tails)
        return

    results = []
    for capacity in (512, 1024, 2048):
        make = partial(DecisionTreePolicy, pipeline=model, window=window)
        runs = [replay(make(capacity), warmup, measured) for _ in range(5)]
        misses, sizes, _ = runs[0]
        results.append({
            "policy": "Tree", "capacity": capacity,
            "miss_rate": sum(misses) / len(measured),
            "block_miss_rates": [m / s for m, s in zip(misses, sizes)],
            "us_per_request": statistics.median(r[2] for r in runs) / len(measured) * 1e6,
            "peak_bytes": peak_memory(make, capacity, ids),
        })
        print({k: v for k, v in results[-1].items() if k != "block_miss_rates"}, flush=True)

    (out / "replay_results.json").write_text(json.dumps({
        "split": "validation", "window": window, "horizon": args.horizon,
        **params, "machine": platform.platform(), "results": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
