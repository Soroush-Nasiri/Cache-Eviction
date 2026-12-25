#!/usr/bin/env python3
"""Replay a cache trace and report miss rate, time and memory.

CSV columns: time, object ID, size, next_access_vtime.

Split (by file order): first 60% train, next 20% validation, last 20% test.
By default the policies are warmed up on the training part and measured on
validation. The test part is only read when you pass --split test.
For other trace lengths, specify the full request count with --total-requests.
"""
import argparse
import csv
import gzip
import json
import platform
import statistics
import time
import tracemalloc

if __package__:
    from .policies import POLICIES
else:  # Preserve the standalone simulator CLI and its standard-library tests.
    from policies import POLICIES


TOTAL_REQUESTS = 1_000_000
CAPACITIES = (512, 1024, 2048)
REPEATS = 5
HEADERS = {
    ("time", "object", "size", "next_access_vtime"),
    ("time", "object", "size", "next"),
}


def load_trace(path, limit=None):
    """Load at most limit requests, excluding comments and one known header."""
    opener = gzip.open if str(path).endswith(".gz") else open
    ids, header_seen = [], False
    with opener(path, "rb") as f:
        # Decode one line at a time so even invalid text in the held-out
        # suffix cannot affect validation via the text reader's read-ahead.
        rows = csv.reader(line.decode("utf-8") for line in f)
        for row in rows:
            line_no = rows.line_num
            if not row or row[0].lstrip().startswith("#"):
                continue
            if not ids and not header_seen and tuple(x.strip().lower() for x in row) in HEADERS:
                header_seen = True
                continue
            try:
                _, obj, size, _ = (int(x) for x in row)
            except ValueError:
                raise SystemExit(f"{path}: bad row at line {line_no}: {row}")
            if size <= 0:
                raise SystemExit(f"{path}: non-positive size at line {line_no}")
            ids.append(obj)
            if len(ids) == limit:
                break
    if not ids:
        raise SystemExit(f"{path}: no requests found")
    if limit is not None and len(ids) < limit:
        raise SystemExit(f"{path}: expected {limit} requests, found {len(ids)}. "
                         "Check --total-requests.")
    return ids


def split_bounds(n, split):
    train_end, val_end = n * 6 // 10, n * 8 // 10
    return (train_end, val_end) if split == "validation" else (val_end, n)


def replay(policy, warmup, measured, blocks=10):
    """Return (misses per block, block sizes, seconds) for the measured part."""
    access = policy.access
    for obj in warmup:
        access(obj)
    n = len(measured)
    edges = [n * i // blocks for i in range(blocks + 1)]
    parts = [measured[a:b] for a, b in zip(edges, edges[1:]) if b > a]
    misses = []
    start = time.perf_counter()
    for part in parts:
        m = 0
        for obj in part:
            if not access(obj):
                m += 1
        misses.append(m)
    seconds = time.perf_counter() - start
    return misses, [len(p) for p in parts], seconds


def peak_memory(cls, capacity, requests):
    """Peak Python memory allocated by the policy (the trace is not counted)."""
    tracemalloc.start()
    policy = cls(capacity)
    for obj in requests:
        policy.access(obj)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("trace", help="CSV or CSV.gz trace")
    ap.add_argument("--total-requests", type=int, default=TOTAL_REQUESTS,
                    help="full trace length (default: 1000000 for Cluster 52)")
    ap.add_argument("--capacities", type=int, nargs="+", default=CAPACITIES)
    ap.add_argument("--policies", nargs="+", choices=POLICIES, default=list(POLICIES))
    ap.add_argument("--split", choices=["validation", "test"], default="validation")
    ap.add_argument("--repeats", type=int, default=REPEATS, help="timing runs (median)")
    ap.add_argument("--out", default="results.json")
    args = ap.parse_args()
    if args.repeats < 1 or min(args.capacities) < 1:
        ap.error("capacities and repeats must be at least 1")

    lo, hi = split_bounds(args.total_requests, args.split)
    if args.total_requests < 1 or hi <= lo:
        ap.error("trace is too short for this split")
    ids = load_trace(args.trace, limit=hi)
    warmup, measured = ids[:lo], ids[lo:]
    print(f"loaded={len(ids):,}  distinct={len(set(ids)):,}")
    print(f"warm-up={len(warmup):,}  measured ({args.split})={len(measured):,}\n")
    print(f"{'policy':<7}{'slots':>7}{'miss rate':>11}{'us/request':>12}{'peak MiB':>10}")

    results = []
    for cap in args.capacities:
        for key in args.policies:
            cls = POLICIES[key]
            runs = [replay(cls(cap), warmup, measured) for _ in range(args.repeats)]
            misses, sizes, _ = runs[0]
            us = statistics.median(r[2] for r in runs) / len(measured) * 1e6
            mem = peak_memory(cls, cap, ids)
            rate = sum(misses) / len(measured)
            print(f"{cls.name:<7}{cap:>7}{rate:>10.2%}{us:>12.3f}{mem / 2**20:>10.2f}")
            results.append({
                "policy": cls.name, "capacity": cap, "miss_rate": rate,
                "misses": sum(misses), "requests": len(measured),
                "block_miss_rates": [m / s for m, s in zip(misses, sizes)],
                "us_per_request": us, "peak_bytes": mem,
            })

    with open(args.out, "w") as f:
        json.dump({"trace": str(args.trace), "split": args.split,
                   "total_requests": args.total_requests, "warmup": len(warmup),
                   "repeats": args.repeats, "python": platform.python_version(),
                   "machine": platform.platform(), "results": results}, f, indent=2)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
