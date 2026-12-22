"""Plot the existing validation measurements without accessing the trace."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from src.plot_features import INK, MUTED, TEAL, RUST


def main():
    folder = Path(__file__).parent
    report = json.loads((folder / "results.json").read_text())
    if report["split"] != "validation":
        raise ValueError("Expected the team's validation results")
    results = report["results"]
    capacities = sorted({row["capacity"] for row in results})
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.2))
    fig.subplots_adjust(left=.07, right=.97, top=.71, bottom=.2, wspace=.23)
    fig.text(.028, .918, "LRU and LFU on the validation stream", fontsize=17,
             color=INK, weight="bold")
    fig.text(.029, .845, f'{report["warmup"]:,} requests for warm-up   /   '
             f'{results[0]["requests"]:,} requests measured   /   Lower miss rates are better',
             color=MUTED, fontsize=11)
    left.set_title("Miss rate by cache capacity", color=INK, loc="left", weight="bold", pad=12)
    right.set_title("Consecutive blocks at 1,024 slots", color=INK, loc="left", weight="bold", pad=12)
    for i, (policy, color) in enumerate([("LRU", TEAL), ("LFU", RUST)]):
        rows = {r["capacity"]: r for r in results if r["policy"] == policy}
        bars = left.bar([x + (i - .5) * .38 for x in range(len(capacities))],
                        [rows[c]["miss_rate"] for c in capacities], width=.36, color=color)
        left.bar_label(bars, labels=[f'{rows[c]["miss_rate"]:.2%}' for c in capacities],
                       color=INK, padding=4, fontsize=10)
        rates = rows[1024]["block_miss_rates"]
        blocks = range(1, len(rates) + 1)
        right.plot(blocks, rates, "o-", color=color, label=policy, lw=2, markersize=5)
    right.set_xticks(blocks)
    left.set_xticks(range(len(capacities)), [f"{c:,}" for c in capacities])
    left.set_ylim(0, .61)
    right.set_ylim(.3, .56)
    for ax in [left, right]:
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#DCE3EA")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=MUTED)
    fig.legend(frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(.5, .015))
    fig.savefig(folder / "validation.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
