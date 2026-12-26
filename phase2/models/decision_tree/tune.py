"""Tune decision tree by validation miss rate, then measure the chosen model."""

import argparse
import json
import platform
import statistics
from functools import partial

import joblib
import pandas as pd

from models.decision_tree.policy import DecisionTreePolicy
from models.decision_tree.train import SEED, fit, results_dir
from models.lru_lfu.simulate import CAPACITIES, REPEATS, peak_memory, replay
from models.validation import TAIL_SIZES, parse_settings, validation_stream
from src.analyze_features import load_training_table
from src.build_dataset import CAPACITY, TAIL_SIZE, TRACE


MAX_DEPTH_VALUES = [6, 8, 12]
MIN_LEAF_VALUES = [16, 64]
CLASS_WEIGHTS = [None, "balanced"]
CRITERIA = ["gini", "entropy"]


def select_baseline(table):
    """Only equal-weight runs qualify. Balanced rows are diagnostic controls."""
    eligible = table.loc[table.class_weight == "None"]
    if eligible.empty:
        raise ValueError("No equal-weight configurations in the tuning grid")
    best = eligible.loc[eligible.miss_rate.idxmin()]
    return {
        "criterion": best.criterion,
        "class_weight": None,
        "max_depth": int(best.max_depth),
        "min_samples_leaf": int(best.min_samples_leaf),
    }


def main():
    parser = argparse.ArgumentParser(description="Decision-tree cache-policy evaluation")
    parser.add_argument("stage", choices=["grid", "tail", "final"])
    args = parse_settings(parser)
    stage, window = args.stage, args.window
    out = results_dir(window, args.horizon)
    out.mkdir(parents=True, exist_ok=True)
    frame, _ = load_training_table(window, args.horizon)
    warmup, measured = validation_stream(TRACE)

    def miss_rate(pipeline, capacity=CAPACITY, tail_size=TAIL_SIZE):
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
    params = select_baseline(table)
    model = fit(frame, **params)
    joblib.dump(model, out / "decision_tree_pipeline.joblib")

    if stage == "tail":
        tails = [{"tail_size": k, "miss_rate": miss_rate(model, tail_size=k)}
                 for k in TAIL_SIZES]
        pd.DataFrame(tails).to_csv(out / "tail_size.csv", index=False)
        print(tails)
        return

    results = []
    ids = warmup + measured
    for capacity in CAPACITIES:
        make = partial(DecisionTreePolicy, pipeline=model, window=window)
        runs = [replay(make(capacity), warmup, measured) for _ in range(REPEATS)]
        misses, sizes, _ = runs[0]
        results.append({
            "policy": "Tree", "capacity": capacity,
            "misses": sum(misses), "requests": len(measured),
            "miss_rate": sum(misses) / len(measured),
            "block_miss_rates": [m / s for m, s in zip(misses, sizes)],
            "us_per_request": statistics.median(r[2] for r in runs) / len(measured) * 1e6,
            "peak_bytes": peak_memory(make, capacity, ids),
        })
        print({k: v for k, v in results[-1].items() if k != "block_miss_rates"}, flush=True)

    (out / "replay_results.json").write_text(json.dumps({
        "split": "validation", "window": window, "horizon": args.horizon,
        "warmup": len(warmup), "tail_size": TAIL_SIZE, "repeats": REPEATS,
        "random_state": SEED, "python": platform.python_version(),
        **params, "machine": platform.platform(), "results": results,
    }, indent=2) + "\n")


if __name__ == "__main__":
    main()
