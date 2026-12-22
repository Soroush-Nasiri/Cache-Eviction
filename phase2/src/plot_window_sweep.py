"""Make the report figure from the two aggregate CSVs."""

import csv

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from .build_dataset import ROOT
from .window_sweep import BASE, HORIZON


RESULTS = ROOT / "results" / "window_sweep"


def load(name):
    with (RESULTS / f"{name}_h{HORIZON}.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def series(ax, rows, key, label, color, marker, offset):
    x = [int(row["window"]) / 1000 for row in rows]
    y = [float(row[key]) for row in rows]
    ax.plot(x, y, marker=marker, markersize=4, color=color, linewidth=2)
    ax.annotate(f"{label}  {y[-1]:.1f}%", (x[-1], y[-1]), xytext=(0, offset),
                textcoords="offset points", ha="right", va="center",
                color=color, weight="bold", fontsize=9.5)


def main():
    rows = load("window_sweep")
    group = load(f"singletons_w{BASE}")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.65))
    fig.subplots_adjust(left=.06, right=.97, top=.74, bottom=.16, wspace=.21)
    fig.text(.017, .925, "How much reuse history does a longer window reveal?",
             fontsize=16, weight="bold")
    fig.text(.018, .865, f"Cluster 52 training data   /   {int(rows[0]['decisions']):,} "
             f"matched LRU decisions   /   H = {HORIZON:,} requests", color="#435268")
    axes[0].set_title(f"All {int(rows[0]['rows']):,} candidate rows", loc="left", pad=12)
    axes[1].set_title(f"First gap found for singletons at W = {BASE:,}", loc="left", pad=12)
    for ax in axes:
        ax.set_xticks([5, 10, 25, 50, 75, 100] if ax is axes[0] else [10, 25, 50, 75, 100])
        ax.set_xlim(4, 101)
        ax.set_ylim(0, 100)
        ax.yaxis.set_major_formatter(PercentFormatter(100))
        ax.set_xlabel("Past requests, W (thousands)", labelpad=9)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#DFE4EC")
        ax.tick_params(length=0, pad=5, colors="#435268")
    series(axes[0], rows, "singleton_pct", "Single observation", "#A74418", "o", -14)
    series(axes[0], rows, "two_plus_gaps_pct", "At least two gaps", "#13695C", "s", 14)
    series(axes[1], group, "gained_gap_pct",
           f"All {int(group[0]['base_singletons']):,} singletons", "#254F99", "o", -30)
    series(axes[1], group, "gap_coverage_of_positives_pct",
           f"The {int(group[0]['positives']):,} that returned within H", "#67439A", "s", 14)
    fig.savefig(RESULTS / f"window_sweep_h{HORIZON}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
