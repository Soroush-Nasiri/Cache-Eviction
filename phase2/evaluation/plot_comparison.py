"""Common scales and paired measurements for the Phase 2 comparison."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np

from models.lru_lfu.simulate import CAPACITIES
from src.build_dataset import CAPACITY, HORIZON, TAIL_SIZE
from .plot_results import COLORS, INK, MUTED, finish, style
from .replay import BLOCKS, DT, LR

PALETTE = {"LRU": "#19786f", "LFU": "#746598", **COLORS}


def chart(title, subtitle, height=5.8):
    fig = plt.figure(figsize=(12, height), facecolor="white")
    fig.text(.045, 1 - .38 / height, "CLUSTER 52     /     PHASE 2     /     VALIDATION",
             color="#167367", weight="bold", fontsize=10)
    fig.text(.044, 1 - .84 / height, title, fontsize=21, weight="bold", color=INK)
    fig.text(.045, 1 - 1.18 / height, subtitle, color=MUTED, fontsize=11)
    return fig


def bars(frame, metric, title, subtitle, fmt, note):
    fig = chart(title, subtitle, 5.2)
    axes = fig.subplots(1, len(CAPACITIES), sharex=True, sharey=True)
    fig.subplots_adjust(left=.197, right=.97, top=.62, bottom=.19, wspace=.15)
    values = frame.pivot(index="policy", columns="capacity", values=metric).loc[list(PALETTE)]
    for ax, capacity in zip(axes, CAPACITIES):
        style(ax, "x")
        col = values[capacity]
        bars = ax.barh(range(len(col)), col, height=.54, color=list(PALETTE.values()))
        ax.bar_label(bars, labels=[format(v, fmt) for v in col], padding=4, color=INK, fontsize=10)
        ax.set_title(f"{capacity:,} slots", loc="left", fontsize=12, color=INK, weight="bold", pad=10)
        ax.set_yticks(range(len(col)), col.index)
        ax.set_xlim(0, values.max().max() * 1.46)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4, prune="upper"))
        if metric == "miss_rate":
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    axes[0].invert_yaxis()
    finish(fig, metric, note)


def gains(frame):
    fig = chart("Misses saved relative to LRU",
                "Positive values mean fewer misses. Each comparison uses the same cache capacity.")
    axes = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=.09, right=.95, top=.66, bottom=.2, wspace=.32)
    xs = np.arange(len(CAPACITIES))
    for ax, names, title in zip(axes, [[LR, DT], ["LFU"]], ["Learned policies", "LFU"]):
        style(ax)
        ax.set_title(title, fontsize=12, weight="bold", color=INK, loc="left", pad=12)
        for i, name in enumerate(names):
            vals = frame[frame.policy == name].set_index("capacity").loc[list(CAPACITIES)]
            bars = ax.bar(xs + (i - (len(names) - 1) / 2) * .38, vals.gain_vs_lru_pp,
                          width=.35, label=name, color=PALETTE[name])
            ax.bar_label(bars, fmt="%+.4f", padding=4, fontsize=9, color=INK)
        ax.set_xticks(xs, [f"{c:,}" for c in CAPACITIES])
        ax.set_ylabel("Percentage points", color=MUTED)
        ax.axhline(0, color=INK, lw=.9)
        ax.margins(y=.26)
    axes[0].legend(frameon=False, loc="upper right", fontsize=9)
    finish(fig, "gain_vs_lru", "Vertical scales differ between panels. Cache capacity is measured in object slots.")


def blocks(frame):
    fig = chart(f"Miss rates across time at {CAPACITY:,} slots",
                "Cells show the miss percentage in consecutive validation blocks. Each row follows one policy.")
    ax = fig.add_axes([.20, .29, .75, .40])
    matrix = frame[frame.capacity == CAPACITY].pivot(index="policy", columns="block",
                                                    values="miss_rate").loc[list(PALETTE)]
    deviations = 100 * matrix.sub(matrix.mean(axis=1), axis=0)
    limit = np.abs(deviations.values).max() or 1
    im = ax.imshow(deviations, cmap="BrBG_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(BLOCKS), matrix.columns)
    ax.set_yticks(range(len(matrix)), matrix.index)
    ax.set_xlabel("Validation block", color=INK, labelpad=5)
    ax.tick_params(length=0, pad=8, colors=INK)
    ax.spines[:].set_visible(False)
    for (i, j), val in np.ndenumerate(matrix.to_numpy()):
        ax.text(j, i, f"{100 * val:.2f}", ha="center", va="center", fontsize=10,
                color="white" if abs(deviations.iat[i, j]) > .57 * limit else INK)
    cb = fig.colorbar(im, cax=fig.add_axes([.32, .123, .45, .023]), orientation="horizontal")
    cb.ax.tick_params(length=0, labelsize=9, colors=MUTED)
    cb.outline.set_visible(False)
    finish(fig, "validation_blocks", "Colour measures deviation from each policy's own mean in percentage points.")


def sensitivity(horizons, tails):
    fig = chart("Horizon and candidate count",
                f"Both models use {CAPACITY:,} slots. Each horizon uses its selected configuration.", 6.2)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.085, right=.96, top=.67, bottom=.22, wspace=.23)
    for ax, frame, key, label in [
        (axes[0], horizons, "horizon", f"Prediction horizon, {TAIL_SIZE} candidates"),
        (axes[1], tails[tails.horizon == HORIZON], "tail_size", f"Candidates per eviction, H = {HORIZON:,}"),
    ]:
        style(ax)
        for name, marker in zip([LR, DT], ["o", "s"]):
            d = frame[frame.policy == name].sort_values(key)
            ax.plot(d[key], d.miss_rate, label=name, lw=2, marker=marker, markersize=6,
                    color=COLORS[name], markerfacecolor="white" if name == LR else COLORS[name])
        ticks = sorted(frame[key].unique())
        ax.set_xscale("log")
        ax.set_xticks(ticks, [f"{v:,}" for v in ticks])
        ax.minorticks_off()
        ax.yaxis.set_major_formatter(PercentFormatter(1, 2))
        ax.set_title(label, fontsize=12, color=INK, loc="left", weight="bold", pad=12)
        ax.margins(x=.08, y=.16)
    axes[0].set_ylabel("Validation miss rate", color=MUTED)
    axes[0].legend(loc="upper right", frameon=False, fontsize=10)
    finish(fig, "sensitivity", "A single candidate reproduces LRU. The candidate sweep keeps the fitted model fixed.")


def draw(data):
    main = data["baselines"]
    bars(main, "miss_rate", "Miss rate by cache capacity",
         f"Lower is better. Learned policies use H = {HORIZON:,} and the {TAIL_SIZE} oldest candidates.",
         ".4%", "Each model processes the same requests in order with an independent cache.")
    gains(main)
    bars(main, "us_per_request", "Replay time per request",
         "Microseconds per measured request, excluding cache warm-up and training.",
         ".3f", f"Median of {main.repeats.iloc[0]} runs. Timing depends on the machine and current load.")
    bars(main, "peak_mib", "Peak allocation during replay",
         "Peak Python allocations in MiB, measured separately from timing.",
         ".2f", "The trace and previously fitted pipelines are outside the measured allocation window.")
    blocks(data["validation_blocks"])
    sensitivity(data["horizons"], data["candidate_counts"])
