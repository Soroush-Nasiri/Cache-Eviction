"""Generate aggregate eviction diagnostics for the two H=1,000 cache policies."""

import numpy as np
import pandas as pd

from src.build_dataset import CAPACITY, HORIZON, TAIL_SIZE, WINDOW
from .replay import DT, LR, TABLES, replay

EARLY = 100
DISTANCES = (1, 10, 25, 50, EARLY, 250, 500, 750, HORIZON)


def outcomes(distance):
    returned = distance <= HORIZON
    early = distance <= EARLY
    return dict(evictions=len(distance), early_returns=early.sum(), returns=returned.sum(),
                early_rate=early.mean(), return_rate=returned.mean())


def distance_rows(own):
    for model, frame in own.items():
        d = frame[model]
        prev = 0
        for limit in DISTANCES:
            count = d.between(prev + 1, limit).sum()
            yield dict(model=model, first=prev + 1, last=limit, evictions=len(d),
                       returns=count, rate=count / len(d), cumulative_returns=(d <= limit).sum(),
                       cumulative_rate=(d <= limit).mean())
            prev = limit


def segments(df):
    """Fixed descriptive bins. Frequency, not a stored zero, marks undefined gaps."""
    n = df.frequency
    yield "frequency", pd.cut(n, [-1, 0, 1, 2, 4, 9, np.inf],
                              labels=["0", "1", "2", "3-4", "5-9", "10+"])
    yield "seen_before_window", df.seen_before_window.map({0: "No", 1: "Yes"})
    for feature in ["last_gap", "mean_gap", "std_gap"]:
        observed = df[feature].where(n >= (3 if feature == "std_gap" else 2))
        cuts = pd.cut(observed, [-1, EARLY, HORIZON, 5 * HORIZON, np.inf],
                      labels=["0 to 100", "(100, 1000]", "(1000, 5000]", ">5000"])
        yield feature, cuts.cat.add_categories("Missing").fillna("Missing")
    # CV is defined for n >= 3. Restrict this diagnostic to frequent objects.
    frequent = n >= 10
    irregular = df.std_gap >= df.mean_gap
    yield "frequency_x_variability", pd.Series(
        np.select([~frequent, irregular], ["Below 10", "10+ and CV >= 1"], default="10+ and CV < 1"),
        index=df.index)


def feature_rows(own):
    for model, frame in own.items():
        total = (frame[model] <= HORIZON).sum()
        for feature, bins in segments(frame):
            for group, d in frame[model].groupby(bins, observed=True, sort=True):
                values = outcomes(d)
                yield dict(model=model, feature=feature, group=group, **values,
                           share_of_evictions=len(d) / len(frame),
                           share_of_returns=values["returns"] / total if total else np.nan)


def rank_metrics(frame, model, pool):
    """Count safe top choices and isolate decisions where both labels exist."""
    returns = frame.returning
    mixed = returns.between(1, TAIL_SIZE - 1)
    possible = returns < TAIL_SIZE
    safe = frame[model] > HORIZON
    return dict(pool=pool, model=model, decisions=len(frame), all_safe=(returns == 0).sum(),
                none_safe=(~possible).sum(), with_safe_option=possible.sum(),
                safe_choices=safe.sum(), success_if_possible=safe[possible].mean(),
                mixed=mixed.sum(), mixed_errors=(mixed & ~safe).sum(),
                mixed_success=safe[mixed].mean(),
                oldest_mixed_success=(frame.loc[mixed, "oldest_distance"] > HORIZON).mean(),
                uniform_mixed_success=1 - returns[mixed].mean() / TAIL_SIZE)


def paired_rows(paired):
    mixed = paired[paired.returning.between(1, TAIL_SIZE - 1)]
    for h in (EARLY, HORIZON):
        a, b = mixed[LR] <= h, mixed[DT] <= h
        yield dict(within=h, mixed=len(mixed), neither_returns=(~a & ~b).sum(),
                   only_lr_returns=(a & ~b).sum(), only_tree_returns=(~a & b).sum(),
                   both_return=(a & b).sum())


def stability(blocks):
    for capacity, rows in blocks.groupby("capacity"):
        gain = rows.tree_misses_saved
        yield dict(capacity=capacity, blocks=len(rows), requests=rows.requests.sum(),
                   lr_misses=rows.lr_misses.sum(), tree_misses=rows.tree_misses.sum(),
                   lr_miss_rate=rows.lr_misses.sum() / rows.requests.sum(),
                   tree_miss_rate=rows.tree_misses.sum() / rows.requests.sum(),
                   tree_gain_pp=100 * gain.sum() / rows.requests.sum(),
                   tree_misses_saved=gain.sum(), tree_wins=(gain > 0).sum(),
                   ties=(gain == 0).sum(), lr_wins=(gain < 0).sum(),
                   lr_only_misses=rows.lr_only_misses.sum(), tree_only_misses=rows.tree_only_misses.sum())


def summarize(own, paired, blocks):
    main = blocks[blocks.capacity == CAPACITY]
    summaries, ranks = [], []
    for model, frame in own.items():
        misses = main["lr_misses" if model == LR else "tree_misses"].sum()
        summaries.append(dict(model=model, window=WINDOW, horizon=HORIZON, capacity=CAPACITY,
                              candidates=TAIL_SIZE, validation_requests=main.requests.sum(),
                              misses=misses, incomplete=misses - len(frame), **outcomes(frame[model])))
        ranks.extend([rank_metrics(frame, model, "own"), rank_metrics(paired, model, "shared_lru")])
    return {"summary": pd.DataFrame(summaries), "return_distance": pd.DataFrame(distance_rows(own)),
            "feature_errors": pd.DataFrame(feature_rows(own)), "stability_blocks": blocks,
            "stability_summary": pd.DataFrame(stability(blocks)), "ranking": pd.DataFrame(ranks),
            "ranking_paired": pd.DataFrame(paired_rows(paired))}


def main():
    from .plot_results import plot_all

    tables = summarize(*replay())
    TABLES.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.12g")
    plot_all()
    print(tables["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
