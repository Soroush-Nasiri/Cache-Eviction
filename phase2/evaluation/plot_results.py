"""Redraw the four validation figures from the aggregate CSV files."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

from .replay import DT, FIGURES, LR, TABLES

INK, MUTED, GRID = "#152e47", "#526980", "#dce6ee"
COLORS = {LR: "#2666aa", DT: "#c94d22"}


def read(name):
    return pd.read_csv(TABLES / f"{name}.csv")


def canvas(number, title, subtitle, height=6):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    top = 1 - 0.39 / height
    fig.text(.055, top, f"CLUSTER 52     /     VALIDATION     /     {number:02d}", color="#167367",
             weight="bold", fontsize=10)
    fig.text(.054, top - .47 / height, title, fontsize=21, weight="bold", color=INK)
    fig.text(.055, top - .83 / height, subtitle, color=MUTED, fontsize=11)
    fig.legend(handles=[Patch(color=c, label=m) for m, c in COLORS.items()],
               loc="upper right", bbox_to_anchor=(.96, top + .32 / height),
               ncol=2, frameon=False, handlelength=1, labelcolor=INK, fontsize=10)
    return fig


def style(ax, axis="y"):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis=axis, color=GRID, linewidth=.8)


def finish(fig, filename, note):
    fig.text(.055, .28 / fig.get_figheight(), note, size=10, color=MUTED)
    fig.savefig(FIGURES / f"{filename}.png", dpi=180)
    plt.close(fig)


def returns():
    df = read("return_distance")
    summary = read("summary").set_index("model")
    fig = canvas(1, "How soon did evicted objects return?",
                 "Cumulative share of evictions followed by another request for the same object.  "
                 "Cache size = 1,024.")
    ax = fig.add_axes([.09, .22, .50, .48])
    style(ax)
    for name, color in COLORS.items():
        d = df[df.model == name]
        ax.plot(d["last"], 100 * d.cumulative_rate, color=color, linewidth=2.3,
                marker="o" if name == LR else "s", markersize=4, linestyle="-" if name == LR else "--")
    ax.set_xlim(-10, 1020)
    ax.set_xticks([0, 100, 250, 500, 750, 1000])
    ax.set_ylim(0, 4.2)
    ax.set_yticks(range(5))
    ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
    ax.set_xlabel("Requests since eviction", color=INK, labelpad=9)
    ax = fig.add_axes([.64, .19, .32, .55])
    ax.axis("off")
    for x, label, c in [(.02, "Within", MUTED), (.61, "Logistic", COLORS[LR]), (.98, "Tree", COLORS[DT])]:
        ax.text(x, .92, label, ha="left" if x < .1 else "right", color=c, weight="bold")
    for i, h in enumerate([10, 50, 100, 250, 500, 1000]):
        y = .78 - i * .14
        ax.axhline(y + .085, color=GRID, linewidth=.8)
        ax.text(.02, y, f"{h:,}", color=INK)
        for x, name in zip([.61, .98], COLORS):
            row = df[(df.model == name) & (df["last"] == h)].iloc[0]
            ax.text(x, y, f"{row.cumulative_rate:.3%}", color=COLORS[name], ha="right")
    finish(fig, "return_distance",
           f"Full 1,000-request follow-up available for {summary.loc[LR, 'evictions']:,} logistic and "
           f"{summary.loc[DT, 'evictions']:,} tree evictions. Each model runs its own cache.")


def features():
    df = read("feature_errors")
    fig = canvas(2, "Return risk by evicted object history",
                 "Share returning within 1,000 requests in each group. All panels use the same scale.  "
                 "Cache size = 1,024.", height=9)
    panels = [("frequency", "Requests in the window"), ("seen_before_window", "Seen before the window"),
              ("last_gap", "Last gap"), ("mean_gap", "Mean gap"), ("std_gap", "Gap standard deviation"),
              ("frequency_x_variability", "Frequency and gap variability")]
    axes = fig.subplots(3, 2)
    fig.subplots_adjust(left=.16, right=.97, top=.79, bottom=.105, hspace=.66, wspace=.66)
    for ax, (feature, label) in zip(axes.flat, panels):
        tab = df[df.feature == feature].pivot_table(index="group", columns="model",
                                                    values="return_rate", sort=False)
        if feature == "frequency_x_variability":
            tab = tab.reindex(["Below 10", "10+ and CV < 1", "10+ and CV >= 1"])
        style(ax, "x")
        ax.set_title(label, fontsize=12, color=INK, loc="left", weight="bold", pad=10)
        y = np.arange(len(tab))
        for shift, (name, c) in zip([-.18, .18], COLORS.items()):
            val = tab[name] * 100
            ax.barh(y + shift, val, .29, color=c)
            for pos, v in enumerate(val):
                ax.text(v + .32, pos + shift, f"{v:.1f}", va="center", color=c, size=8.5)
        ax.set_yticks(y, [s.replace(">=", "≥") for s in tab.index])
        ax.invert_yaxis()
        ax.set_xlim(0, 25.5)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
    finish(fig, "feature_errors",
           "Gaps are in requests. Missing gaps are distinct from zero. CV = gap standard deviation / mean gap.")


def stability():
    blocks, summary = read("stability_blocks"), read("stability_summary")
    fig = canvas(3, "Which policy missed less over time?",
                 "Each block contains 20,000 consecutive requests. Bar height shows the difference in misses.",
                 height=7.6)
    axes = fig.subplots(len(summary), 1, sharex=True)
    fig.subplots_adjust(left=.19, right=.95, top=.78, bottom=.14, hspace=.28)
    for ax, s in zip(axes, summary.itertuples()):
        d = blocks[blocks.capacity == s.capacity]
        style(ax)
        y = d.tree_misses_saved
        colors = [COLORS[DT] if v > 0 else COLORS[LR] for v in y]
        ax.bar(d.block, y, width=.66, color=colors)
        ax.axhline(0, color=INK, linewidth=.8)
        for x, v, c in zip(d.block, y, colors):
            ax.text(x, v + (2 if v >= 0 else -2), f"{v:+d}", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=9, color=c)
        ax.set_ylim(-50, 50)
        ax.set_yticks([-30, 0, 30])
        ax.set_xticks(d.block)
        ax.text(-.17, .60, f"{s.capacity:,} slots", transform=ax.transAxes,
                color=INK, weight="bold", fontsize=12)
        ax.text(-.17, .34, f"Net {s.tree_misses_saved:+d}", transform=ax.transAxes, color=MUTED)
    axes[-1].set_xlabel("Validation block", color=INK, labelpad=8)
    finish(fig, "stability", "Positive = fewer misses for the tree. Negative = fewer misses for logistic regression. "
           "Net is the sum over all ten blocks.")


def ranking():
    df = read("ranking")
    paired = read("ranking_paired").set_index("within").loc[1000]
    fig = canvas(4, "Ranking quality depends on the candidate pool",
                 "Error = selecting an object that returns within 1,000 requests when a non-returning choice exists.",
                 height=6.1)
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=.08, right=.965, top=.66, bottom=.27, wspace=.14)
    for ax, pool, label in zip(axes, ["own", "shared_lru"], ["Own cache", "Identical LRU candidates"]):
        style(ax)
        ax.set_title(label, weight="bold", color=INK, fontsize=13, pad=12)
        rows = df[df.pool == pool].set_index("model")
        for x, (name, color) in enumerate(COLORS.items()):
            row = rows.loc[name]
            value = 100 * (1 - row.mixed_success)
            ax.bar(x, value, .58, color=color)
            ax.text(x, value + .12, f"{value:.3f}%", color=color, ha="center", weight="bold", size=12)
            ax.text(x, -.65, f"{int(row.mixed_errors):,} / {int(row.mixed):,}", color=MUTED, ha="center")
        ax.set_ylim(0, 5)
        ax.set_xlim(-.65, 1.65)
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.set_xticks([])
    fig.text(.055, .10, f"On shared groups only logistic made an error {paired.only_lr_returns:,} times, "
             f"only the tree {paired.only_tree_returns:,} times and both {paired.both_return:,} times.", color=INK)
    finish(fig, "ranking", "Only decisions with both outcomes among the 16 candidates are counted. "
           "The shared comparison leaves LRU in control of the cache.")


def plot_all():
    FIGURES.mkdir(parents=True, exist_ok=True)
    for draw in (returns, features, stability, ranking):
        draw()


if __name__ == "__main__":
    plot_all()
