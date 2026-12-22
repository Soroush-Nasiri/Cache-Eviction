import argparse
import csv
import hashlib
import json
from array import array
from bisect import bisect_right
from collections import Counter, OrderedDict
from itertools import islice
from math import ceil, log10
from pathlib import Path
from statistics import median


HERE = Path(__file__).resolve().parent
CAPACITY = 1024
TAIL_SIZE = 16
SAMPLE_EVERY = 50
HORIZONS = (100, 1000, 10000)


def read_trace(path):
    keys = array("Q")
    sizes = array("Q")
    # Index by the CSV's one-based request number. Zero means no observed return.
    next_request = array("Q", [0])
    last_seen = {}
    traffic = Counter()
    gaps = []
    previous_time = -1
    with path.open(newline="") as stream:
        rows = csv.reader(stream, skipinitialspace=True)
        if next(rows, None) != ["# time", "object", "size", "next_access_vtime"]:
            raise ValueError("Unexpected CSV header")
        for index, row in enumerate(rows, start=1):
            if len(row) != 4 or any(not field.strip() for field in row):
                raise ValueError(f"Missing or extra fields at request {index}")
            second, key, size, pointer = map(int, row)
            if second < 0 or second < previous_time or size <= 0:
                raise ValueError(f"Invalid time, order or size at request {index}")
            if pointer != -1 and pointer <= index:
                raise ValueError(f"Non-future next-access position at request {index}")
            previous = last_seen.get(key)
            if previous is not None:
                previous_index, previous_pointer = previous
                if previous_pointer != index:
                    raise ValueError(f"Next-access pointer mismatch at request {index}")
                next_request[previous_index] = index
                gaps.append(index - previous_index)
            last_seen[key] = (index, pointer)
            next_request.append(0)
            traffic[second] += 1
            keys.append(key)
            sizes.append(size)
            previous_time = second

    if not gaps:
        raise ValueError("This analysis needs at least one observed repeat")
    n = len(keys)
    final_pointers = [pointer for _, pointer in last_seen.values()]
    if any(0 < pointer <= n for pointer in final_pointers):
        raise ValueError("A last occurrence points to the wrong object inside the sample")
    gaps.sort()
    singletons = sum(count == 1 for count in Counter(keys).values())
    objects = len(last_seen)
    profile = {
        "requests": n, "unique_objects": objects, "singleton_objects": singletons,
        "singleton_percent_of_objects": 100 * singletons / objects,
        "first_second": min(traffic), "last_second": max(traffic),
        "represented_seconds": len(traffic),
        "median_requests_per_recorded_second": median(traffic.values()),
        "min_size_bytes": min(sizes), "median_size_bytes_per_request": median(sizes),
        "max_size_bytes": max(sizes), "observed_reuse_gaps": len(gaps),
        "median_gap_in_request_positions": median(gaps),
        "next_pointers_beyond_sample": sum(pointer > n for pointer in final_pointers),
        "next_pointers_equal_minus_one": final_pointers.count(-1),
        "missing_fields": 0, "invalid_rows": 0, "timestamp_decreases": 0,
    }
    return keys, next_request, traffic, gaps, profile


def replay(keys, next_request):
    # Keep the last request number for each resident, ordered oldest first.
    cache = OrderedDict()
    evictions = sampled = 0
    positive_candidates = Counter()
    positive_decisions = Counter()
    last_sample = len(keys) - max(HORIZONS)
    for index, key in enumerate(keys, start=1):
        if key in cache:
            cache.move_to_end(key)
        elif len(cache) == CAPACITY:
            evictions += 1
            if evictions % SAMPLE_EVERY == 0 and index <= last_sample:
                sampled += 1
                # Lookahead labels the current candidates. The eviction still follows LRU.
                returns = [next_request[last] for last in islice(cache.values(), TAIL_SIZE)]
                for horizon in HORIZONS:
                    count = sum(index < following <= index + horizon for following in returns)
                    positive_candidates[horizon] += count
                    positive_decisions[horizon] += count > 0
            cache.popitem(last=False)
        cache[key] = index
    if sampled == 0:
        raise ValueError("No sampled decisions have a full lookahead window")
    # A miss inserts an object that either remains in the cache or is later evicted.
    misses = len(cache) + evictions
    candidates = sampled * TAIL_SIZE
    balance = []
    for h in HORIZONS:
        positive = positive_candidates[h]
        decisions = positive_decisions[h]
        balance.append((h, candidates, positive, candidates - positive,
                        100 * positive / candidates, sampled, decisions,
                        100 * decisions / sampled))
    stats = {
        "capacity_objects": CAPACITY, "tail_size": TAIL_SIZE,
        "sample_every_nth_eviction": SAMPLE_EVERY, "hits": len(keys) - misses,
        "misses": misses, "miss_rate_percent": 100 * misses / len(keys),
        "evictions": evictions, "sampled_decisions": sampled,
        "candidate_examples": candidates,
    }
    return stats, balance


def write_table(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, default=HERE.parent / "twitter_cluster52.csv")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    keys, next_request, traffic, gaps, profile = read_trace(args.trace)
    stats, balance = replay(keys, next_request)
    with args.trace.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    summary = {"input_file": args.trace.name, "bytes": args.trace.stat().st_size,
               "sha256": digest, "profile": profile, "lru": stats}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    write_table(args.out / "label_balance.tsv",
                "horizon candidates positive negative positive_percent decisions "
                "decisions_with_positive decisions_with_positive_percent", balance)
    write_table(args.out / "requests_per_second.tsv", "second requests",
                ((t, traffic[t]) for t in range(min(traffic), max(traffic) + 1)))
    # Evaluate the empirical CDF on a small log grid so the plot stays lightweight.
    thresholds = {round(10 ** (i / 30)) for i in range(ceil(30 * log10(gaps[-1])) + 1)}
    thresholds = sorted({v for v in thresholds if v <= gaps[-1]} | {gaps[-1]})
    write_table(args.out / "reuse_gaps.tsv", "gap cumulative_percent",
                ((g, 100 * bisect_right(gaps, g) / len(gaps)) for g in thresholds))


if __name__ == "__main__":
    main()
