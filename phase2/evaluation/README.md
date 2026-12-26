# Phase 2 evaluation

**[All four baselines and error analysis](results/)** · [Main comparison](results/tables/baselines.csv) · [Reproduction guide](../README.md#run-from-this-directory)

Use `python3 run_all.py --summary-only` from `phase2/` to rebuild the shared comparison from saved measurements. The [comparison script](compare_baselines.py) checks run settings, capacities, tuning grids, candidate sweeps and block totals. [Plotting code](plot_comparison.py) and the [results index](results_index.py) use those same tables.

## Eviction error analysis

Phase 2, section 5 · [Validation overview](results/tables/summary.csv) · [Figures](results/figures/) · [All tables](results/tables/)

At 1,024 slots the decision tree saved 129 misses over logistic regression on 200,000 validation requests. Logistic regression made 75 fewer ranking errors when both models chose from identical LRU groups with mixed outcomes. Each deployed decision changes which objects can be considered later. A single ranking comparison therefore cannot predict the full replay result.

## Reproduce

From `phase2/`, follow the [setup instructions](../README.md) and keep the saved H = 1,000 replay JSON files for both policies. Run the dataset command if the five-feature training table is missing.

```sh
python3 -m src.build_dataset --ml -W 50000 -H 1000
python3 -m evaluation.error_analysis
```

Run `python3 -m evaluation.plot_results` to redraw the PNGs from the CSVs. The full command refits both models from their saved settings, verifies all 60 model/capacity/block miss rates, and writes aggregate results. No fitted model or per-object export is required.

- Fit on the training prefix and warm each cache on requests 1–600,000. Measure 600,001–800,000 in file order. The validation stream also served for tuning. The test suffix is excluded.
- W = 50,000, H = 1,000, 16 oldest candidates. The primary cache has 1,024 slots. Stability includes 512 and 2,048 slots. Logistic regression uses C = 1. The equal-weight Gini tree uses depth limit 6, minimum leaf size 64 and seed 0.
- Capture the choice and raw history before inserting the new request. Require the recorded victim to match the actual eviction. Compute return distances in a separate backward pass after replay.
- A return within H is a diagnostic of a potentially costly eviction. A different choice also changes future cache contents. These counts cannot be interpreted as guaranteed preventable misses.
- CSV rates and shares are fractions. The `tree_gain_pp` column is in percentage points. All group counts refer to decisions, so an object can contribute more than once.

## 1. Return distance

[Distance bins and cumulative rates](results/tables/return_distance.csv) · [Summary and exclusions](results/tables/summary.csv)

Count the first return in requests t + 1 through t + 1,000. Both the 100-request and 1,000-request rates use the same complete windows. The final 1,000 positions lack full follow-up. Their 342 logistic and 341 tree evictions still count for miss rates and stability. The tree recorded 319 early returns versus 331 for logistic regression. By 1,000 requests the counts reached 2,740 and 2,798.

![Return distance](results/figures/return_distance.png)

## 2. Errors by pre-eviction features

[Counts, rates and shares](results/tables/feature_errors.csv)

Within each group, divide returning victims by all eligible evictions of that group. The share of returns instead divides by all returning victims for that policy. Each feature partitions the same evictions. Avoid summing across features.

Objects requested at least ten times in the window accounted for about 11% of evictions and 54–55% of returns. Both models recorded exactly 221 returns among 27,529 singleton evictions. For high-frequency objects, the group with CV below one had a higher conditional return rate than the group with CV at least one. CV is gap SD divided by mean gap. The cutoffs are descriptive and were never used to fit a model.

Last and mean gaps are missing below two occurrences. Gap SD is missing below three. An observed zero stays in the first numeric bin. Interval labels exclude the left endpoint and include the right endpoint where marked with an opening parenthesis and closing bracket. History before the window is a separate binary flag.

![Conditional return rates](results/figures/feature_errors.png)

## 3. Stability by time and capacity

[Ten consecutive blocks per capacity](results/tables/stability_blocks.csv) · [Capacity totals](results/tables/stability_summary.csv)

Positive gain means fewer misses for the tree. At 1,024 slots, 366 requests missed only in the logistic cache and 237 only in the tree cache. The tree won nine blocks. At 512 and 2,048 slots logistic regression saved 57 and 53 misses overall. These blocks share cache history and describe variation within one trace. They are dependent observations.

![Block differences](results/figures/stability.png)

## 4. Ranking the eviction candidates

[Ranking metrics](results/tables/ranking.csv) · [Paired outcomes](results/tables/ranking_paired.csv)

A safe choice has no return within H. `success_if_possible` includes every decision with at least one safe candidate. `mixed_success` restricts this to groups containing both a returning and a safe candidate. The figure plots one minus this second rate. The oldest and uniform references evaluate the first candidate and the expected success of choosing a candidate uniformly from that exact group.

- **Own cache.** Each policy acts on its actual residents. Logistic regression made 2,798 errors in 69,915 mixed groups. The tree made 2,740 in 69,941. The pools differ.
- **Shared LRU cache.** At each eligible LRU eviction, both models independently rank the same 16 objects using pre-request history. LRU alone updates the reference cache. Of 71,338 groups, 32,407 had no returning candidate. Among the remaining 38,931 mixed groups, logistic regression made 343 errors and the tree made 418. Only logistic regression erred in 129 groups, only the tree in 204, and both in 214. The 100-request row uses these same groups defined at H = 1,000.

![Ranking errors on mixed decisions](results/figures/ranking.png)

For the proposed weighting experiment, track early returns alongside full replay misses, especially among frequent objects. The current validation results motivate that experiment but cannot establish a benefit from weighting.
