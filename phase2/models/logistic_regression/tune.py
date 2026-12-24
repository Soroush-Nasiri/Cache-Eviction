"""Tune logistic regression by validation miss rate, then measure the best model.

Run from phase2/:  python3 -m models.logistic_regression.tune grid
then the same command with "tail" and then "final". Add -H 100 or -H 10000
for another horizon (build its table first).
Train: requests 1-600,000. Validation: 600,001-800,000. The test part is not read.
"""

import argparse
import json
import platform
import statistics
import sys
from functools import partial
from pathlib import Path

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from models.logistic_regression.policy import LogisticPolicy
from models.logistic_regression.preprocessing import LogisticPreprocessor
from models.logistic_regression.train import FEATURES, parse_settings, results_dir
from src.analyze_features import load_training_table
from src.build_dataset import TRACE, TRAIN_SIZE

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "lru_lfu"))
from simulate import load_trace, peak_memory, replay  # noqa: E402

VAL_END = 800_000
C_VALUES = [0.01, 0.1, 1, 10]
CLASS_WEIGHTS = [None, "balanced"]


def fit(frame, C, class_weight):
    pipeline = Pipeline([
        ("preprocessor", LogisticPreprocessor(features=FEATURES)),
        ("classifier", LogisticRegression(C=C, class_weight=class_weight, max_iter=2000)),
    ])
    return pipeline.fit(frame[FEATURES], frame["label"])


def main():
    parser = argparse.ArgumentParser(description="Cache-policy evaluation")
    parser.add_argument("stage", choices=["grid", "tail", "final"])
    args = parse_settings(parser)
    stage, window = args.stage, args.window
    out = results_dir(window, args.horizon)
    out.mkdir(parents=True, exist_ok=True)
    frame, _ = load_training_table(window, args.horizon)
    ids = load_trace(TRACE, limit=VAL_END)
    warmup, measured = ids[:TRAIN_SIZE], ids[TRAIN_SIZE:]

    def miss_rate(pipeline, capacity=1024, tail_size=16):
        policy = LogisticPolicy(capacity, pipeline, tail_size, window)
        misses, _, _ = replay(policy, warmup, measured)
        return sum(misses) / len(measured)

    # 1. Model hyperparameters
    if stage == "grid":
        rows = []
        for class_weight in CLASS_WEIGHTS:
            for C in C_VALUES:
                pipeline = fit(frame, C, class_weight)
                rate = miss_rate(pipeline)
                rows.append({"C": C, "class_weight": str(class_weight), "miss_rate": rate})
                print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(out / "tuning.csv", index=False)
        return
    table = pd.read_csv(out / "tuning.csv", keep_default_na=False)
    best = table.loc[table.miss_rate.idxmin()]
    C = float(best.C)
    class_weight = None if best.class_weight == "None" else best.class_weight
    model = fit(frame, C, class_weight)
    joblib.dump(model, out / "logistic_regression_pipeline.joblib")

    # 2. Number of candidates (extra check, the team setting stays 16)
    if stage == "tail":
        tails = [{"tail_size": k, "miss_rate": miss_rate(model, tail_size=k)}
                 for k in (1, 4, 8, 16, 32, 64)]
        pd.DataFrame(tails).to_csv(out / "tail_size.csv", index=False)
        print(tails)
        return

    # 3. Final measurements of the chosen model
    results = []
    for capacity in (512, 1024, 2048):
        make = partial(LogisticPolicy, pipeline=model, window=window)
        runs = [replay(make(capacity), warmup, measured) for _ in range(5)]
        misses, sizes, _ = runs[0]
        results.append({
            "policy": "LogReg", "capacity": capacity,
            "miss_rate": sum(misses) / len(measured),
            "block_miss_rates": [m / s for m, s in zip(misses, sizes)],
            "us_per_request": statistics.median(r[2] for r in runs) / len(measured) * 1e6,
            "peak_bytes": peak_memory(make, capacity, ids),
        })
        print({k: v for k, v in results[-1].items() if k != "block_miss_rates"}, flush=True)
    coefficients = dict(zip(FEATURES, model.named_steps["classifier"].coef_[0].tolist()))
    (out / "replay_results.json").write_text(json.dumps({
        "split": "validation", "window": window, "horizon": args.horizon, "C": C, "class_weight": class_weight,
        "coefficients": coefficients, "machine": platform.platform(),
        "results": results}, indent=2) + "\n")
    print(coefficients)


if __name__ == "__main__":
    main()
