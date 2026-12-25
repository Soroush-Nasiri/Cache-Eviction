"""Build LRU candidate examples from the training prefix of Twitter Cluster 52."""

import argparse
import csv
import json
from collections import OrderedDict, defaultdict, deque
from contextlib import ExitStack
from itertools import islice, pairwise
from pathlib import Path
from statistics import pstdev


ROOT = Path(__file__).resolve().parents[1]
TRACE = ROOT.parent / "phase1" / "twitter_cluster52.csv"
TRAIN_SIZE = 600_000
CAPACITY = 1024
TAIL_SIZE = 16
SAMPLE_EVERY = 50
FEATURES = ("recency_w", "frequency_w", "last_gap_w", "is_singleton_w")
COLUMNS = ("request_index", "object_id", *FEATURES, "label")
ML_FEATURES = ("recency", "frequency", "last_gap", "is_singleton", "mean_gap",
               "std_gap", "seen_before_window", "normalized_recency")
ML_COLUMNS = ("request_index", "object_id", *ML_FEATURES, "label")
SELECTED_FEATURES = ("frequency", "last_gap", "mean_gap", "std_gap", "seen_before_window")
SELECTED_COLUMNS = ("request_index", "object_id", *SELECTED_FEATURES, "label")
WINDOW, HORIZON = 50_000, 1_000
HORIZONS = (100, HORIZON, 10_000)


def analysis_folder(window, horizon, *, full=False):
    name = "eight_features" if full else "five_features"
    if (window, horizon) != (WINDOW, HORIZON):
        name += f"_w{window}_h{horizon}"
    return ROOT / "results" / name


def read_train(path):
    with path.open("rb") as stream:
        reader = csv.reader((line.decode("utf-8") for line in stream), skipinitialspace=True)
        if next(reader, None) != ["# time", "object", "size", "next_access_vtime"]:
            raise ValueError("Unexpected trace header")
        keys = [int(row[1]) for row in islice(reader, TRAIN_SIZE)]
    if len(keys) != TRAIN_SIZE:
        raise ValueError("Incomplete training prefix")
    return keys


def features(positions, t, window):
    """Positions are prior requests for one object in [t - window, t)."""
    return {
        "recency_w": t - positions[-1] if positions else window + 1,
        "frequency_w": len(positions),
        "last_gap_w": positions[-1] - positions[-2] if len(positions) >= 2 else None,
        "is_singleton_w": int(len(positions) == 1),
    }


def ml_features(positions, t, window, seen_before_window):
    """Eight online predictors. Frequency distinguishes undefined gaps from real zeros."""
    basic = features(positions, t, window)
    n = len(positions)
    mean = (positions[-1] - positions[0]) / (n - 1) if n >= 2 else 0.0
    std = pstdev(b - a for a, b in pairwise(positions)) if n >= 3 else 0.0
    return {
        "recency": basic["recency_w"],
        "frequency": n,
        "last_gap": basic["last_gap_w"] or 0,
        "is_singleton": basic["is_singleton_w"],
        "mean_gap": mean,
        "std_gap": std,
        "seen_before_window": int(seen_before_window),
        "normalized_recency": basic["recency_w"] / mean if mean else 0.0,
    }


def examples(keys, window, horizon, *, capacity=CAPACITY, tail_size=TAIL_SIZE,
             sample_every=SAMPLE_EVERY, ml=False):
    """Yield (training row, older-history flag). Only the ML schema includes the flag."""
    if min(window, horizon, tail_size, sample_every) < 1 or tail_size > capacity:
        raise ValueError("Use positive settings and tail_size <= capacity")
    cache = OrderedDict()
    history = defaultdict(deque)
    older = set()  # Objects seen strictly before the current window.
    evictions = 0
    for t, key in enumerate(keys):
        if t + horizon >= len(keys):
            break  # No complete label window remains inside training.
        if key in cache:
            cache.move_to_end(key)
        elif len(cache) == capacity:
            evictions += 1
            if t >= window and evictions % sample_every == 0:
                # The future is used only for the label, once per sampled decision.
                future = set(keys[t + 1:t + horizon + 1])
                for obj in islice(cache, tail_size):
                    positions = history.get(obj, ())
                    seen = obj in older
                    values = (ml_features(positions, t, window, seen) if ml
                              else features(positions, t, window))
                    yield {"request_index": t + 1, "object_id": obj,
                           **values, "label": int(obj in future)}, seen
            cache.popitem(last=False)
        cache[key] = None

        # Advance history only after the eviction decision. Evicting a cache
        # resident does not erase the object's earlier requests from the trace.
        if t >= window:
            expired = keys[t - window]
            older.add(expired)
            history[expired].popleft()
            if not history[expired]:
                del history[expired]
        history[key].append(t)


def build(trace, window, horizon, *, ml=False):
    keys = read_train(trace)
    stem = ("ml_" if ml else "") + f"w{window}_h{horizon}"
    table = ROOT / "data" / f"train_{stem}.csv"
    folder = analysis_folder(window, horizon, full=True) if ml else ROOT / "results" / "pilot"
    profile = folder / f"profile_{stem}.json"
    table.parent.mkdir(exist_ok=True)
    profile.parent.mkdir(exist_ok=True, parents=True)
    groups = defaultdict(lambda: {"rows": 0, "positives": 0})
    decisions = 0
    previous = None
    with ExitStack() as stack:
        stream = stack.enter_context(table.open("w", newline=""))
        writer = csv.DictWriter(stream, fieldnames=ML_COLUMNS if ml else COLUMNS,
                                lineterminator="\n")
        writer.writeheader()
        if ml:
            selected = ROOT / "data" / f"train_five_w{window}_h{horizon}.csv"
            subset = csv.DictWriter(stack.enter_context(selected.open("w", newline="")),
                                    fieldnames=SELECTED_COLUMNS, lineterminator="\n")
            subset.writeheader()
        for row, seen_before_window in examples(keys, window, horizon, ml=ml):
            if row["request_index"] != previous:
                decisions += 1
                previous = row["request_index"]
            writer.writerow(row)
            if ml:
                subset.writerow({col: row[col] for col in SELECTED_COLUMNS})
            n = row["frequency" if ml else "frequency_w"]
            tags = ["all", f"frequency_{n}" if n < 5 else "frequency_5_plus"]
            if n >= 3:
                tags.append("at_least_two_gaps")
            if n == 1:
                tags.append("one_in_window_seen_earlier" if seen_before_window
                            else "one_in_window_first_ever")
            for tag in tags:
                groups[tag]["rows"] += 1
                groups[tag]["positives"] += row["label"]
    for group in groups.values():
        group["return_percent"] = round(100 * group["positives"] / group["rows"], 4)
    summary = {
        "trace": trace.name, "training_requests": len(keys),
        "window": window, "horizon": horizon, "capacity": CAPACITY,
        "tail_size": TAIL_SIZE, "sample_every_nth_eviction": SAMPLE_EVERY,
        "sampled_decisions": decisions, "groups": dict(sorted(groups.items())),
    }
    if ml:
        summary["features"] = ML_FEATURES
    profile.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    def _short(path):
        try:
            return path.relative_to(ROOT)
        except ValueError:
            return path

    if ml:
        out = analysis_folder(window, horizon)
        out.mkdir(exist_ok=True, parents=True)
        (out / "profile.json").write_text(
            json.dumps({**summary, "features": SELECTED_FEATURES}, indent=2) + "\n", encoding="utf-8")
        print(_short(selected))
    print(f"{decisions} decisions, {decisions * TAIL_SIZE} rows\n{_short(table)}\n{_short(profile)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=TRACE)
    parser.add_argument("--ml", action="store_true", help="Export matched five- and eight-feature tables")
    parser.add_argument("--window", "-W", type=int, default=10_000)
    parser.add_argument("--horizon", "-H", type=int, default=1_000)
    args = parser.parse_args()
    if min(args.window, args.horizon) < 1 or args.window + args.horizon >= TRAIN_SIZE:
        parser.error("W and H must be positive and leave room for a decision in training")
    build(args.trace, args.window, args.horizon, ml=args.ml)
