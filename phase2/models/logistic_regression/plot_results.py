"""Draw logistic regression figures from saved results. No training or replay.

Run from phase2/:  python3 -m models.logistic_regression.plot_results
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"


def main():
    model = json.loads((RESULTS / "h1000" / "replay_results.json").read_text())
    baseline = json.loads((ROOT.parent / "lru_lfu" / "results.json").read_text())
    rows = baseline["results"] + model["results"]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    (capacity, blocks), (tail, coef) = axes

    for name in ("LRU", "LFU", "LogReg"):
        own = [r for r in rows if r["policy"] == name]
        capacity.plot([r["capacity"] for r in own], [100 * r["miss_rate"] for r in own],
                      marker="o", label=name)
        at_1024 = next(r for r in own if r["capacity"] == 1024)
        if name != "LFU":  # LFU is far higher and would hide the difference
            blocks.plot(range(1, 11), [100 * v for v in at_1024["block_miss_rates"]],
                        marker="o", label=name)
    capacity.set(title="Miss rate by cache size", xlabel="Slots", ylabel="Miss rate (%)",
                 xticks=[512, 1024, 2048])
    blocks.set(title="Ten validation blocks, 1,024 slots", xlabel="Block",
               ylabel="Miss rate (%)")
    capacity.legend()
    blocks.legend()

    sizes = pd.read_csv(RESULTS / "h1000" / "tail_size.csv")
    tail.plot(sizes.tail_size, 100 * sizes.miss_rate, marker="o")
    tail.set_xscale("log", base=2)
    tail.set_xticks(sizes.tail_size, sizes.tail_size)
    tail.set(title="Number of candidates, 1,024 slots (1 = LRU)", xlabel="Candidates",
             ylabel="Miss rate (%)")

    names, values = zip(*model["coefficients"].items())
    coef.barh(names, values)
    coef.axvline(0, color="black", linewidth=0.8)
    coef.invert_yaxis()
    coef.set(title="Coefficients (higher score = keep)", xlabel="Weight")
    fig.savefig(RESULTS / "validation.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, horizon in zip(axes, (100, 1000, 10000)):
        table = pd.read_csv(RESULTS / f"h{horizon}" / "tuning.csv", keep_default_na=False)
        for weight, group in table.groupby("class_weight"):
            ax.plot(group.C, 100 * group.miss_rate, marker="o", label=weight)
        ax.set_xscale("log")
        ax.set_ylim(35.15, 35.30)  # same narrow scale, so panels compare fairly
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set(title=f"H = {horizon:,}", xlabel="C")
    axes[0].set_ylabel("Miss rate (%), 1,024 slots")
    axes[0].legend(title="class_weight")
    fig.savefig(RESULTS / "tuning.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
