"""Build the GitHub results page from the same measurements as the figures."""

from models.lru_lfu.simulate import CAPACITIES
from src.build_dataset import CAPACITY, HORIZON, TAIL_SIZE, WINDOW
from .replay import TABLES


def write_index(data):
    main = data["baselines"]
    current = main.loc[main.capacity == CAPACITY].sort_values("misses")
    info = current.iloc[0]
    lines = [
        "# Phase 2 validation results",
        "",
        f"**{info.policy}** recorded the fewest misses at {CAPACITY:,} slots "
        f"({info.misses:,} of {info.requests:,}). Each policy warms up on {info.warmup:,} requests. "
        f"The learned policies use W = {WINDOW:,}, H = {HORIZON:,} and the {TAIL_SIZE} oldest residents. "
        "These results use the validation stream that also served for tuning.",
        "",
        "[Reproduce the experiments](../../README.md#run-from-this-directory) · "
        "[All CSV tables](tables/) · [All PNG figures](figures/) · [Error analysis](../README.md)",
        "",
        f"## Primary comparison at {CAPACITY:,} slots",
        "",
        "| Policy | Misses | Miss rate | Saved vs LRU | Gain (pp) | µs/request | Peak MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in current.itertuples():
        lines.append(f"| {row.policy} | {row.misses:,} | {row.miss_rate:.4%} | "
                     f"{row.misses_saved_vs_lru:,} | {row.gain_vs_lru_pp:.4f} | "
                     f"{row.us_per_request:.3f} | {row.peak_mib:.2f} |")
    lines += [
        "",
        "Positive gain means fewer misses than LRU at the same capacity. "
        f"Time is the median of {info.repeats} runs after warm-up. "
        "Peak memory measures Python allocations during a separate replay, excluding the input trace "
        "and any pre-fitted pipeline. Time and memory depend on the machine.",
        "",
        f"Measurements used Python {info.python} on `{info.machine}`.",
        "",
        "## Miss rates by capacity",
        "",
        "| Policy | " + " | ".join(f"{c:,} slots" for c in CAPACITIES) + " |",
        "| --- |" + " ---: |" * len(CAPACITIES),
    ]
    for policy, part in main.groupby("policy", sort=False):
        rates = part.set_index("capacity").loc[list(CAPACITIES), "miss_rate"]
        cells = [f"**{r:.4%}**" if r == main.loc[main.capacity == c, "miss_rate"].min()
                 else f"{r:.4%}" for c, r in rates.items()]
        lines.append(f"| {policy} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "![Validation miss rate by policy and capacity](figures/miss_rate.png)",
        "",
        "## Results by experiment",
        "",
        "| Experiment | Data | Figures |",
        "| --- | --- | --- |",
        "| Four policies at three capacities | [Misses, gain and cost](tables/baselines.csv) | "
        "[Gain vs LRU](figures/gain_vs_lru.png) · [Time](figures/us_per_request.png) · "
        "[Memory](figures/peak_mib.png) |",
        "| Ten consecutive blocks | [All policies and capacities](tables/validation_blocks.csv) | "
        "[Miss rates over time](figures/validation_blocks.png) |",
        "| Model selection | [Full grid](tables/tuning.csv) · [Selected runs](tables/horizons.csv) · "
        "[Candidate sweeps](tables/candidate_counts.csv) | [Sensitivity](figures/sensitivity.png) |",
        "| Classifiers on the internal training holdout | [Metrics](tables/classifiers.csv) · "
        "[Split checks](../../models/decision_tree/results/summary/leakage_checks.csv) | "
        "[Tree diagnostics](../../models/decision_tree/results/summary/classifier_metrics.png) |",
        "| Returns after eviction | [Counts](tables/summary.csv) · [Distance bins](tables/return_distance.csv) | "
        "[Return curves](figures/return_distance.png) |",
        "| Errors by object history | [Feature groups](tables/feature_errors.csv) | "
        "[Conditional rates](figures/feature_errors.png) |",
        "| Stability of the learned policies | [Per block](tables/stability_blocks.csv) · "
        "[Capacity totals](tables/stability_summary.csv) | [Differences](figures/stability.png) |",
        "| Ranking | [Candidate groups](tables/ranking.csv) · [Paired choices](tables/ranking_paired.csv) | "
        "[Own and shared candidates](figures/ranking.png) |",
        "",
        "CSV rates are fractions. Columns ending in `_pp` use percentage points. "
        "In the tuning table, `eligible` marks rows allowed to win. Balanced tree rows are controls. "
        "The first eligible minimum wins ties. The three horizons use separately fitted models. "
        "The candidate sweeps keep those models fixed.",
        "",
        "## Data and model details",
        "",
        "[Pilot](../../results/pilot/) · [Window sweep](../../results/window_sweep/) · "
        "[Eight predictors](../../results/eight_features/) · [Five predictors](../../results/five_features/)",
        "",
        "[LRU and LFU](../../models/lru_lfu/) · [Logistic regression](../../models/logistic_regression/) · "
        "[Decision tree](../../models/decision_tree/) · [Tree feature usage](../../models/decision_tree/results/summary/feature_usage_all_horizons.csv)",
        "",
    ]
    (TABLES.parent / "README.md").write_text("\n".join(lines), encoding="utf-8")
