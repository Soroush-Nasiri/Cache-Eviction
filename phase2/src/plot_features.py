"""Training-only figures for association and non-monotone return patterns."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter


NAMES = {
    "recency": "Recency",
    "frequency": "Frequency",
    "is_singleton": "Singleton",
    "seen_before_window": "Seen earlier",
    "last_gap": "Last gap",
    "mean_gap": "Mean gap",
    "std_gap": "Gap SD",
    "normalized_recency": "Recency / mean",
}
INK, MUTED, TEAL, RUST = "#172F44", "#43566B", "#006B63", "#A9421F"


def plot_preprocessing(stats, out):
    """Compare the shape of the observed predictors before and after the LR transforms."""
    fig, ax = plt.subplots(figsize=(11, 5.4))
    fig.subplots_adjust(left=.19, right=.78, bottom=.19, top=.78)
    fig.text(.028, .925, "Skewness of numeric cache features", fontsize=17, weight="bold", color=INK)
    fig.text(.029, .858, "Observed training values only   /   W = 50,000   /   H = 1,000",
             fontsize=10, color=MUTED)
    ax.axvline(0, color="#93A5B6", linewidth=1)
    for i, (name, row) in enumerate(stats.iterrows()):
        raw, chosen = row.skew_raw, row.skew_chosen
        ax.plot([raw, chosen], [i, i], color="#B5C6D0", linewidth=2)
        ax.plot(raw, i, "o", markersize=9, color=RUST, label="Raw" if i == 0 else None)
        ax.plot(chosen, i, "s", markersize=6, color=TEAL, label="Transformed" if i == 0 else None)
        ax.text(raw + .21, i, f"{raw:.2f}", va="center", color=RUST, fontsize=10)
        if raw != chosen:
            ax.text(chosen - .21, i, f"{chosen:.2f}", va="center", ha="right", color=TEAL)
        ax.text(1.04, i, row.before_scaling, va="center", transform=ax.get_yaxis_transform(),
                color=INK)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.08), ncol=2, frameon=False)
    ax.text(1.04, 1.05, "Before scaling", transform=ax.transAxes, color=INK, weight="bold")
    ax.set_yticks(range(len(stats)), [NAMES[k] for k in stats.index])
    ax.set_xlim(-2, 9.5)
    ax.set_ylim(len(stats) - .5, -.5)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors=INK)
    fig.text(.029, .04, "Centering and scaling preserve skewness. A more symmetric distribution "
             "does not guarantee fewer cache misses.", color=MUTED)
    fig.savefig(out / "preprocessing.png", dpi=160)
    plt.close(fig)


def plot_information(summary, out, rows, window, horizon):
    """Split information per candidate into availability and observed-value terms."""
    fig = plt.figure(figsize=(13, 6.7))
    fig.text(.028, .925, f"Information about reuse within {horizon:,} requests",
             fontsize=18, weight="bold", color=INK)
    fig.text(.029, .867, f"Training data   /   W = {window:,}   /   {rows:,} candidate rows"
             f"   /   Label entropy = {summary.label_entropy_bits.iloc[0]:.4f} bits",
             fontsize=11, color=MUTED)
    bars = fig.add_axes([.165, .20, .505, .55])
    ticks = np.arange(len(summary))
    bars.barh(ticks, summary.availability_bits, height=.54, color="#DEAA54",
              label="History availability")
    bars.barh(ticks, summary.weighted_value_bits, left=summary.availability_bits,
              height=.54, color=TEAL, label="Observed value × coverage")
    bars.set_yticks(ticks, [NAMES[name] for name in summary.feature])
    bars.set_xlim(0, .076)
    bars.set_ylim(len(summary) - .5, -.5)
    bars.set_xticks(np.arange(0, .071, .01))
    bars.grid(axis="x", color="#E1E9EB")
    bars.set_axisbelow(True)
    bars.spines[:].set_visible(False)
    bars.tick_params(length=0, pad=9, colors=INK)
    bars.legend(loc="lower left", bbox_to_anchor=(0, 1.015), ncol=2,
                frameon=False, labelcolor=INK, borderaxespad=0)
    bars.set_xlabel("Total mutual information per candidate (bits)", color=MUTED, labelpad=9)
    for i, val in enumerate(summary.total_bits):
        bars.text(val + .001, i, f"{val:.4f}", va="center", color=INK, weight="bold")

    table = fig.add_axes([.69, .20, .29, .55], xlim=(0, 3), ylim=bars.get_ylim())
    table.axis("off")
    table.text(1.5, -.5 - .102 * len(summary), "On observed rows only", ha="center", color=INK, weight="bold")
    for j, title in enumerate(("MI (bits)", "Pearson r", "Spearman ρ")):
        table.text(j + .5, -.5 - .032 * len(summary), title, ha="center", color=MUTED)
    for i, row in enumerate(summary.itertuples()):
        if i % 2 == 0:
            table.axhspan(i - .5, i + .5, color="#F1F5F7")
        for j, value in enumerate((row.observed_mi_bits, row.pearson, row.spearman)):
            table.text(j + .5, i, f"{value:.4f}" if j == 0 else f"{value:+.3f}",
                       ha="center", va="center", color=TEAL if j == 0 else INK)
    fig.text(.029, .043, "Gap SD requires two gaps. Other gap features require one. "
             "The bars include missing history as a separate category.", color=MUTED)
    fig.savefig(out / "mutual_information.png", dpi=170)
    plt.close(fig)


def plot_correlations(pearson, spearman, label, out, window, horizon):
    features = [name for name in NAMES if name in label.index]
    names = [NAMES[name] for name in features]
    n = len(features)
    upper = pearson.loc[features, features].to_numpy()
    lower = spearman.loc[features, features].to_numpy()
    values = np.where(np.tri(n, dtype=bool), lower, upper)
    np.fill_diagonal(values, np.nan)
    cmap = LinearSegmentedColormap.from_list("association", [RUST, "#F6F7F9", TEAL])
    cmap.set_bad("#E8EDF2")

    fig = plt.figure(figsize=(13, 7.3))
    fig.text(.025, .936, f"Cache reuse within the next {horizon:,} requests",
             fontsize=18, weight="bold", color=INK)
    fig.text(.026, .881, f"Feature pairs   /   W = {window:,}", weight="bold", fontsize=12, color=INK)
    fig.text(.026, .844, "Above diagonal   Pearson r      /      Below diagonal   Spearman ρ",
             fontsize=10.5, color=MUTED)
    fig.text(.718, .881, "Association with the label", weight="bold", fontsize=12, color=INK)
    fig.text(.718, .844, "Only rows with an observed value", fontsize=10.5, color=MUTED)
    ax = fig.add_axes([.138, .196, .54, .58])
    image = ax.imshow(values, vmin=-1, vmax=1, cmap=cmap, aspect="auto")
    ax.set_xticks(range(n), names, rotation=25, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(n), names)
    ax.tick_params(length=0, pad=9, colors=INK)
    ax.spines[:].set_visible(False)
    for (i, j), val in np.ndenumerate(values):
        if i == j:
            continue
        text = "—" if np.isnan(val) else f"{val:+.4f}" if abs(val) > .995 else f"{val:+.3f}"
        ax.text(j, i, text, ha="center", va="center", fontsize=10,
                color="white" if abs(val) > .66 else INK)
    bar = fig.colorbar(image, cax=fig.add_axes([.465, .879, .207, .015]),
                       orientation="horizontal", ticks=[-1, -.5, 0, .5, 1])
    bar.ax.tick_params(length=0, labelsize=9, colors=MUTED)
    bar.outline.set_visible(False)

    info = fig.add_axes([.71, .196, .27, .58], ylim=(n - .5, -.5), xlim=(0, 3))
    info.axis("off")
    for j, title in enumerate(("Rows", "Pearson r", "Spearman ρ")):
        info.text(j + .5, -.72, title, fontsize=10, ha="center", color=MUTED)
    for i, feature in enumerate(features):
        row = label.loc[feature]
        if i % 2 == 0:
            info.axhspan(i - .5, i + .5, color="#F1F5F7")
        info.text(.5, i, f"{int(row.available):,}", color=INK, ha="center", va="center")
        for j, val in enumerate((row.pearson, row.spearman)):
            info.text(j + 1.5, i, f"{val:+.3f}", va="center", ha="center",
                      color=TEAL if val > 0 else RUST, weight="bold" if abs(val) > .1 else 400)
    note = "Each pair uses its shared observations. Gap SD requires at least two gaps."
    if "is_singleton" in features:
        note += " A dash indicates a constant feature."
    fig.text(.025, .039, note, color=MUTED)
    fig.savefig(out / "correlations.png", dpi=180)
    plt.close(fig)


def plot_rates(rates, out, window, horizon):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    fig.subplots_adjust(left=.063, right=.985, bottom=.139, top=.80, wspace=.23, hspace=.51)
    fig.text(.024, .928, f"How often did candidates return within {horizon:,} requests?",
             color=INK, fontsize=18, weight="bold")
    fig.text(.025, .867, f"W = {window:,} requests. Frequency uses counts. Quintiles run "
             "from lowest (Q1) to highest (Q5) observed values.", color=MUTED, fontsize=11)
    keys = ("frequency", "recency", "last_gap", "mean_gap", "std_gap", "normalized_recency")
    if "recency" not in set(rates.feature):
        keys = ("frequency", "seen_before_window", "last_gap", "mean_gap", "std_gap")
        ax = axes.flat[-1]
        ax.axis("off")
        ax.text(.03, .86, "Reading the panels", weight="bold", color=INK, fontsize=12)
        ax.text(.03, .68, "Seen earlier = 1 if the object was\nrequested before the window.\n\n"
                "Each gap panel uses only rows\nwith sufficient history. Gap SD\nrequires two complete gaps.",
                va="top", fontsize=10.5, linespacing=1.5, color=MUTED)
    for ax, key in zip(axes.flat, keys):
        group = rates[rates.feature == key]
        heights = group.return_pct
        ax.set_title(NAMES[key], loc="left", color=INK, weight="bold", fontsize=12, pad=9)
        ax.set_title(f"n = {group.rows.sum():,}", loc="right", color=MUTED, fontsize=10, pad=9)
        bars = ax.bar(group.group, heights, width=.68, color=TEAL)
        ax.bar_label(bars, fmt="%.1f", padding=3, color=INK, fontsize=9)
        top = max(60 if key == "frequency" else 30, 15 * np.ceil((heights.max() + 4) / 15))
        ax.set_yticks(np.linspace(0, top, 4))
        ax.set_ylim(0, top)
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE3EA")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=9, colors=MUTED)
    fig.text(.025, .044, "Bars show the percentage of positive training rows in each group. "
             "The frequency panel has a wider vertical scale.", color=MUTED)
    fig.savefig(out / "return_rates.png", dpi=180)
    plt.close(fig)


def plot_pairs(pairs, out, horizon):
    fig, ax = plt.subplots(figsize=(11, 5.3))
    fig.subplots_adjust(left=.18, right=.78, top=.73, bottom=.16)
    first = pairs.iloc[0]
    fig.text(.028, .92, "Which candidate had the higher value?", color=INK, fontsize=17, weight="bold")
    fig.text(.029, .85, f"{first.mixed_decisions:,} decisions with both outcomes   /   "
             f"{first.total_pairs:,} candidate pairs   /   H = {horizon:,}", color=MUTED)
    left = np.zeros(len(pairs))
    for field, name, color in [("higher_pct", "Returned within H", TEAL),
                               ("equal_pct", "Equal values", "#DDE5EB"),
                               ("lower_pct", "Did not return within H", RUST)]:
        width = pairs[field].to_numpy()
        ax.barh(pairs.index, width, left=left, height=.63, color=color, label=name)
        for i, size in enumerate(width):
            if size > 7:
                ax.text(left[i] + size / 2, i, f"{size:.1f}%", ha="center", va="center",
                        color=INK if field == "equal_pct" else "white", weight="bold")
        left += width
    for i, n in enumerate(pairs.observed_pairs):
        ax.text(103, i, f"{n:,} pairs", va="center", color=MUTED)
    ax.set_yticks(pairs.index, [NAMES[k] for k in pairs.feature])
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.tick_params(length=0, pad=10, colors=INK)
    ax.spines[:].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, .99), ncol=3, frameon=False)
    fig.text(.028, .052, "Pairs come from the same LRU miss. Both candidates must have the feature. "
             "Small ties are included in the CSV.", color=MUTED)
    fig.savefig(out / "within_decision.png", dpi=170)
    plt.close(fig)


def plot_tree_coverage(stats, out):
    """Show the fraction of raw values the tree can use in each column."""
    fig, ax = plt.subplots(figsize=(10.5, 5))
    fig.subplots_adjust(left=.18, right=.78, bottom=.15, top=.73)
    fig.text(.028, .92, "Which inputs need a missing-value split?", fontsize=17, weight="bold", color=INK)
    fig.text(.029, .85, "Decision tree   /   Training candidates   /   W = 50,000   /   H = 1,000",
             fontsize=10, color=MUTED)
    for i, (name, row) in enumerate(stats.iterrows()):
        value = row.observed_pct
        ax.barh(i, value, height=.6, color=TEAL, label="Observed" if i == 0 else None)
        ax.barh(i, 100 - value, left=value, height=.6, color="#E5AD55",
                label="Missing (−1)" if i == 0 else None)
        ax.text(value / 2, i, f"{value:.1f}%", ha="center", va="center", color="white", weight="bold")
        if value < 100:
            ax.text((100 + value) / 2, i, f"{100-value:.1f}%", ha="center", va="center", color=INK)
        ax.text(103, i, f"{int(row.sentinel_count):,} missing", va="center", color=MUTED)
    ax.legend(loc="lower center", bbox_to_anchor=(.5, .99), ncol=2, frameon=False)
    ax.set_yticks(range(len(stats)), [NAMES[k] for k in stats.index])
    ax.set_xlim(0, 100)
    ax.set_xticks([])
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=9, colors=INK)
    valid = int(stats.loc["std_gap", "valid_zeros"])
    fig.text(.028, .048, f"Gap SD requires three observations. The {valid} rows with equal gaps "
             "retain a valid standard deviation of zero.", color=MUTED)
    fig.savefig(out / "preprocessing.png", dpi=170)
    plt.close(fig)


def plot_history(history, blocks, out):
    """Compare older history at matched frequencies and stability over time."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.6))
    fig.subplots_adjust(left=.07, right=.97, top=.7, bottom=.22, wspace=.23)
    fig.text(.028, .925, "Earlier history and reuse within frequency groups",
             color=INK, fontsize=17, weight="bold")
    fig.text(.029, .856, "Training candidates   /   Frequency groups on the left   /   "
             "Five consecutive blocks of requests on the right", color=MUTED, fontsize=11)
    left.set_title("Return rate by frequency group", loc="left", color=INK, weight="bold", pad=12)
    table = history.pivot(index="frequency", columns="seen_before_window", values="return_pct")
    x = np.arange(len(table))
    for flag, color, name in [(0, "#8CA5B6", "No earlier record"), (1, TEAL, "Seen before window")]:
        left.bar(x + (flag - .5) * .39, table[flag], width=.37, color=color, label=name)
    left.set_xticks(x, table.index.astype(str))
    left.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    left.legend(frameon=False, loc="upper left")
    right.set_title("Rank correlation with return label", loc="left", color=INK, weight="bold", pad=12)
    time = np.arange(1, len(blocks) + 1)
    right.axhline(0, color="#93A5B6", lw=1.1)
    for k, color in zip(("frequency", "seen_before_window", "last_gap", "mean_gap", "std_gap"),
                        (TEAL, "#4964A4", RUST, "#996594", "#966200")):
        right.plot(time, blocks[k], "o-", lw=2, color=color, markersize=5)
        right.text(time[-1] + .17, blocks[k].iloc[-1], NAMES[k], va="center", color=color, fontsize=10)
    right.set(xticks=time, xlim=(.8, 6.7), ylim=(-.08, .31))
    for ax in [left, right]:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE3EA")
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
        ax.spines[:].set_visible(False)
    fig.text(.029, .064, "Each block keeps all candidates of a decision together. "
             "Gap correlations use rows with enough history. Sample sizes vary by group.",
             fontsize=10, color=MUTED)
    fig.savefig(out / "history_and_time.png", dpi=180)
    plt.close(fig)
