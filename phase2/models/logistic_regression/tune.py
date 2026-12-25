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
from functools import partial

import joblib
import pandas as pd

from models.logistic_regression.policy import LogisticPolicy
from models.logistic_regression.train import FEATURES, fit, parse_settings, results_dir
from models.lru_lfu.simulate import (
    CAPACITIES, REPEATS, TOTAL_REQUESTS, load_trace, peak_memory, replay, split_bounds,
)
from src.analyze_features import load_training_table
from src.build_dataset import CAPACITY, TAIL_SIZE, TRACE, TRAIN_SIZE

C_VALUES = [0.01, 0.1, 1, 10]
CLASS_WEIGHTS = [None, "balanced"]


def validation_stream(trace):
    """Use the classical simulator's split and stop before the test suffix."""
    start, end = split_bounds(TOTAL_REQUESTS, "validation")
    if start != TRAIN_SIZE:
        raise ValueError("Training table and replay disagree on the split boundary")
    ids = load_trace(trace, limit=end)
    return ids[:start], ids[start:]


def main():
    parser = argparse.ArgumentParser(description="Cache-policy evaluation")
    parser.add_argument("stage", choices=["grid", "tail", "final"])
    args = parse_settings(parser)
    stage, window = args.stage, args.window
    out = results_dir(window, args.horizon)
    out.mkdir(parents=True, exist_ok=True)
    frame, _ = load_training_table(window, args.horizon)
    warmup, measured = validation_stream(TRACE)

    def miss_rate(pipeline, tail_size=TAIL_SIZE):
        policy = LogisticPolicy(CAPACITY, pipeline, tail_size, window)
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

    # 2. Candidate count sensitivity. Keep the shared setting for final replay.
    if stage == "tail":
        tails = [{"tail_size": k, "miss_rate": miss_rate(model, tail_size=k)}
                 for k in sorted({1, 4, 8, TAIL_SIZE, 32, 64})]
        pd.DataFrame(tails).to_csv(out / "tail_size.csv", index=False)
        print(tails)
        return

    # 3. Final measurements of the chosen model
    results = []
    ids = warmup + measured
    for capacity in CAPACITIES:
        make = partial(LogisticPolicy, pipeline=model, window=window)
        runs = [replay(make(capacity), warmup, measured) for _ in range(REPEATS)]
        misses, sizes, _ = runs[0]
        results.append({
            "policy": "LogReg", "capacity": capacity,
            "misses": sum(misses), "requests": len(measured),
            "miss_rate": sum(misses) / len(measured),
            "block_miss_rates": [m / s for m, s in zip(misses, sizes)],
            "us_per_request": statistics.median(r[2] for r in runs) / len(measured) * 1e6,
            "peak_bytes": peak_memory(make, capacity, ids),
        })
        print({k: v for k, v in results[-1].items() if k != "block_miss_rates"}, flush=True)
    coefficients = dict(zip(FEATURES, model.named_steps["classifier"].coef_[0].tolist()))
    (out / "replay_results.json").write_text(json.dumps({
        "split": "validation", "window": window, "horizon": args.horizon,
        "warmup": len(warmup), "tail_size": TAIL_SIZE, "repeats": REPEATS,
        "C": C, "class_weight": class_weight, "python": platform.python_version(),
        "coefficients": coefficients, "machine": platform.platform(),
        "results": results}, indent=2) + "\n")
    print(coefficients)


if __name__ == "__main__":
    main()
