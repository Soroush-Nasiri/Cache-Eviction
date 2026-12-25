"""Draw logistic regression figures from saved results. No training or replay.

Run from phase2/ with optional -W and -H after generating the replay and tail files.
"""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from models.logistic_regression.train import RESULTS_DIR, ROOT, parse_settings, results_dir
from src.build_dataset import CAPACITY, HORIZON, HORIZONS, WINDOW


def plot_validation(window, horizon, out):
    source = results_dir(window, horizon)
    model = json.loads((source / "replay_results.json").read_text())
    baseline = json.loads((ROOT.parent / "lru_lfu" / "results.json").read_text())
    if model["split"] != "validation" or baseline["split"] != "validation":
        raise ValueError("Both inputs must contain validation results")
    if (model["window"], model["horizon"]) != (window, horizon):
        raise ValueError("Replay settings do not match the requested window and horizon")
    rows = baseline["results"] + model["results"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    fig.suptitle(f"Validation replay   /   W = {window:,}   /   H = {horizon:,}")
    (capacity, blocks), (tail, coef) = axes

    for name in ("LRU", "LFU", "LogReg"):
        own = [r for r in rows if r["policy"] == name]
        capacity.plot([r["capacity"] for r in own], [100 * r["miss_rate"] for r in own],
                      marker="o", label=name)
        if name != "LFU":  # LFU is far higher and would hide the difference
            rates = next(r["block_miss_rates"] for r in own if r["capacity"] == CAPACITY)
            blocks.plot(range(1, len(rates) + 1), [100 * v for v in rates], marker="o", label=name)
    capacity.set(title="Miss rate by cache size", xlabel="Slots", ylabel="Miss rate (%)",
                 xticks=sorted({r["capacity"] for r in rows}))
    blocks.set(title=f"Validation blocks, {CAPACITY:,} slots", xlabel="Block",
               ylabel="Miss rate (%)")
    capacity.legend()
    blocks.legend()

    sizes = pd.read_csv(source / "tail_size.csv")
    tail.plot(sizes.tail_size, 100 * sizes.miss_rate, marker="o")
    tail.set_xscale("log", base=2)
    tail.set_xticks(sizes.tail_size, sizes.tail_size)
    tail.set(title=f"Number of candidates, {CAPACITY:,} slots (1 = LRU)", xlabel="Candidates",
             ylabel="Miss rate (%)")

    names, values = zip(*model["coefficients"].items())
    coef.barh(names, values)
    coef.axvline(0, color="black", linewidth=0.8)
    coef.invert_yaxis()
    coef.set(title="Coefficients (higher score = keep)", xlabel="Weight")
    fig.savefig(out / "validation.png", dpi=150)
    plt.close(fig)


def plot_tuning(window, horizons, out):
    fig, axes = plt.subplots(1, len(horizons), figsize=(4.5 * len(horizons), 3.8),
                             layout="constrained", sharey=True, squeeze=False)
    fig.suptitle(f"Logistic regression tuning   /   W = {window:,}   /   {CAPACITY:,} slots")
    for ax, horizon in zip(axes[0], horizons):
        table = pd.read_csv(results_dir(window, horizon) / "tuning.csv", keep_default_na=False)
        for weight, group in table.groupby("class_weight"):
            ax.plot(group.C, 100 * group.miss_rate, marker="o", label=weight)
        ax.set_xscale("log")
        ax.margins(y=0.15)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set(title=f"H = {horizon:,}", xlabel="C")
    axes[0, 0].set_ylabel("Validation miss rate (%)")
    axes[0, 0].legend(title="class_weight")
    fig.savefig(out / "tuning.png", dpi=150)
    plt.close(fig)


def main():
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    default = (args.window, args.horizon) == (WINDOW, HORIZON)
    out = RESULTS_DIR if default else results_dir(args.window, args.horizon)
    plot_validation(args.window, args.horizon, out)
    plot_tuning(args.window, HORIZONS if default else (args.horizon,), out)


if __name__ == "__main__":
    main()
