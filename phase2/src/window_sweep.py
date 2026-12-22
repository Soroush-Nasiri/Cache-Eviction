"""Compare past-window lengths on the same LRU decisions in training."""

import csv
from bisect import bisect_left
from collections import Counter, defaultdict

from .build_dataset import ROOT, TAIL_SIZE, TRACE, examples, read_train


WINDOWS = range(5_000, 100_001, 5_000)
BASE = 10_000
HORIZON = 1_000


def histories(keys, windows, horizon, **sampling):
    """Count prior occurrences for each W, using a single shared LRU replay."""
    past = defaultdict(list)
    cursor = 0
    for row, _ in examples(keys, max(windows), horizon, **sampling):
        t = row["request_index"] - 1
        # Stop just before this request. All candidates share the same history.
        while cursor < t:
            past[keys[cursor]].append(cursor)
            cursor += 1
        positions = past[row["object_id"]]
        counts = {w: len(positions) - bisect_left(positions, t - w) for w in windows}
        yield counts, len(positions), row["label"]


def pct(n, total):
    return round(100 * n / total, 4) if total else None


def summarize(samples, windows, base, tail_size=TAIL_SIZE):
    """Compare every candidate and, separately, just the singletons at base."""
    all_rows = {w: Counter() for w in windows}
    baseline = {w: Counter() for w in windows if w >= base}
    rows = positives = first_ever = 0
    for counts, total_seen, label in samples:
        rows += 1
        positives += label
        first_ever += total_seen == 1
        for w, n in counts.items():
            c = all_rows[w]
            c["zero"] += n == 0
            c["single"] += n == 1
            c["gaps"] += max(0, n - 1)
            c["two"] += n >= 3
            c["four"] += n >= 5
            c["positive_gap"] += label and n >= 2
            if w >= base and counts[base] == 1:
                cohort = baseline[w]
                cohort["has_gap"] += n >= 2
                cohort["two"] += n >= 3
                cohort["positive"] += label
                cohort["positive_gap"] += label and n >= 2

    if not rows or rows % tail_size:
        raise ValueError("Expected complete, nonempty candidate groups")
    overview = []
    for w, c in all_rows.items():
        one = rows - c["zero"] - c["single"]
        overview.append({
            "window": w, "decisions": rows // tail_size, "rows": rows,
            "no_history": c["zero"], "singletons": c["single"],
            "singleton_pct": pct(c["single"], rows),
            "at_least_one_gap": one, "one_plus_gap_pct": pct(one, rows),
            "at_least_two_gaps": c["two"], "two_plus_gaps_pct": pct(c["two"], rows),
            "four_plus_gaps_pct": pct(c["four"], rows),
            "mean_gaps_per_row": round(c["gaps"] / rows, 4),
            "positives": positives, "positives_with_gap": c["positive_gap"],
            "gap_coverage_of_positives_pct": pct(c["positive_gap"], positives),
            "singleton_in_all_observed_past_pct": pct(first_ever, rows),
        })

    transitions = []
    size = all_rows[base]["single"]
    for w, c in baseline.items():
        gained, returning = c["has_gap"], c["positive_gap"]
        transitions.append({
            "window": w, "base_singletons": size,
            "still_singleton": size - gained,
            "gained_gap": gained, "gained_gap_pct": pct(gained, size),
            "gained_two_or_more": c["two"], "gained_two_or_more_pct": pct(c["two"], size),
            "positives": c["positive"], "positives_gaining_gap": returning,
            "gap_coverage_of_positives_pct": pct(returning, c["positive"]),
            "return_pct_if_gained": pct(returning, gained),
            "return_pct_if_still_singleton": pct(c["positive"] - returning, size - gained),
        })
    return overview, transitions


def main():
    keys = read_train(TRACE)
    samples = histories(keys, WINDOWS, HORIZON)
    overview, transitions = summarize(samples, WINDOWS, BASE)
    folder = ROOT / "results" / "window_sweep"
    folder.mkdir(exist_ok=True, parents=True)
    for name, records in [("window_sweep", overview), (f"singletons_w{BASE}", transitions)]:
        path = folder / f"{name}_h{HORIZON}.csv"
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
        print(path)


if __name__ == "__main__":
    main()
