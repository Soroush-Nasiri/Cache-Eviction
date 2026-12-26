"""Check the saved Phase 2 measurements and combine the four validation policies."""

import json
from itertools import product
from math import isclose, isfinite

import pandas as pd

from models.decision_tree import tune as tree
from models.logistic_regression import tune as logistic
from models.lru_lfu.simulate import CAPACITIES, REPEATS, TOTAL_REQUESTS, split_bounds
from models.validation import TAIL_SIZES
from src.build_dataset import CAPACITY, HORIZON, HORIZONS, TAIL_SIZE, TRAIN_SIZE, WINDOW
from .replay import BLOCKS, DT, FIGURES, LR, ROOT, TABLES

LEARNED = {LR: "logistic_regression", DT: "decision_tree"}
POLICIES = {"LRU": "LRU", "LFU": "LFU", "LogReg": LR, "Tree": DT}
START, END = split_bounds(TOTAL_REQUESTS, "validation")
N = END - START


def check_run(doc, policies, environment):
    """Reject missing groups, incompatible protocols and inconsistent block totals."""
    expected = dict(split="validation", warmup=TRAIN_SIZE, repeats=REPEATS, **environment)
    if "LRU" in policies:
        expected["total_requests"] = TOTAL_REQUESTS
    else:
        expected.update(window=WINDOW, horizon=HORIZON, tail_size=TAIL_SIZE)
    if "Tree" in policies:
        expected.update(random_state=tree.SEED, class_weight=None)
    if START != TRAIN_SIZE or any(k not in doc or doc[k] != v for k, v in expected.items()):
        raise ValueError(f"Incompatible validation settings for {policies}")
    required = {(p, c) for p in policies for c in CAPACITIES}
    actual = [(r["policy"], r["capacity"]) for r in doc["results"]]
    if set(actual) != required or len(actual) != len(required):
        raise ValueError(f"Missing, extra or duplicate measurements for {policies}")
    for r in doc["results"]:
        rates = r["block_miss_rates"]
        if (r["requests"] != N or len(rates) != BLOCKS or not all(0 <= v <= 1 for v in rates)
                or not isclose(sum(rates) / BLOCKS, r["miss_rate"])
                or not isclose(r["misses"] / N, r["miss_rate"])
                or not all(isfinite(r[k]) and r[k] > 0 for k in ("us_per_request", "peak_bytes"))):
            raise ValueError(f"Invalid measurements for {r['policy']} at {r['capacity']} slots")


def policy_tables(runs):
    environment = {k: runs["classical"][k] for k in ("python", "machine")}
    rows, blocks = [], []
    for key, policies in [("classical", ["LRU", "LFU"]), (LR, ["LogReg"]), (DT, ["Tree"])]:
        doc = runs[key]
        check_run(doc, policies, environment)
        for r in doc["results"]:
            slots = r["capacity"]
            name = POLICIES[r["policy"]]
            ref = next(x for x in runs["classical"]["results"]
                       if x["capacity"] == slots and x["policy"] == "LRU")
            saved = ref["misses"] - r["misses"]
            rows.append(dict(policy=name, capacity=slots, requests=N, misses=r["misses"],
                             miss_rate=r["miss_rate"], misses_saved_vs_lru=saved,
                             gain_vs_lru_pp=100 * saved / N, us_per_request=r["us_per_request"],
                             peak_bytes=r["peak_bytes"], peak_mib=r["peak_bytes"] / 2**20,
                             warmup=START, repeats=REPEATS, split=doc["split"],
                             window=doc.get("window"), horizon=doc.get("horizon"),
                             candidates=doc.get("tail_size"), **environment))
            for i, rate in enumerate(r["block_miss_rates"]):
                lo, hi = N * i // BLOCKS, N * (i + 1) // BLOCKS
                blocks.append(dict(policy=name, capacity=slots, block=i + 1,
                                   first_request=START + lo + 1, last_request=START + hi,
                                   requests=hi - lo, misses=round(rate * (hi - lo)), miss_rate=rate))
    return pd.DataFrame(rows), pd.DataFrame(blocks)


def selection(grid, name):
    """Match the grid produced by the model, including diagnostic controls."""
    if name == DT:
        columns = ["criterion", "class_weight", "max_depth", "min_samples_leaf"]
        expected = set(product(tree.CRITERIA, map(str, tree.CLASS_WEIGHTS),
                               tree.MAX_DEPTH_VALUES, tree.MIN_LEAF_VALUES))
        eligible = grid.class_weight.eq("None")
    else:
        columns = ["class_weight", "C"]
        expected = set(product(map(str, logistic.CLASS_WEIGHTS), logistic.C_VALUES))
        eligible = pd.Series(True, index=grid.index)
    actual = set(grid[columns].itertuples(index=False, name=None))
    if (len(grid) != len(expected) or actual != expected or not grid.miss_rate.between(0, 1).all()):
        raise ValueError(f"Incomplete, duplicate or invalid tuning grid for {name}")
    best = grid.loc[eligible, "miss_rate"].idxmin()
    return eligible, best, grid.loc[best, columns].to_dict()


def model_tables(models, runs, primary):
    grids, horizons, tails, diagnostics = [], [], [], []
    base = primary.loc[(primary.policy == "LRU") & (primary.capacity == CAPACITY), "miss_rate"].item()
    split = pd.read_csv(models / "decision_tree/results/summary/leakage_checks.csv").set_index("horizon")
    for name, folder in LEARNED.items():
        for h in HORIZONS:
            path = models / folder / "results" / f"h{h}"
            context = dict(policy=name, horizon=h, window=WINDOW)
            grid = pd.read_csv(path / "tuning.csv", keep_default_na=False)
            eligible, best, params = selection(grid, name)
            rate = grid.loc[best, "miss_rate"]
            setting = dict(**context, capacity=CAPACITY, tail_size=TAIL_SIZE)
            grids.append(grid.assign(**setting, eligible=eligible, selected=grid.index == best))
            horizons.append(dict(**setting, requests=N, misses=round(rate * N),
                                 miss_rate=rate, gain_vs_lru_pp=100 * (base - rate), **params))
            tail = pd.read_csv(path / "tail_size.csv").sort_values("tail_size")
            if (tail.tail_size.tolist() != TAIL_SIZES or not tail.miss_rate.between(0, 1).all()
                    or not isclose(tail.loc[tail.tail_size == 1, "miss_rate"].item(), base)
                    or not isclose(tail.loc[tail.tail_size == TAIL_SIZE, "miss_rate"].item(), rate)):
                raise ValueError(f"Candidate sweep disagrees with LRU or grid in {path}")
            tails.append(tail.assign(**context, capacity=CAPACITY, requests=N))
            if h == HORIZON:
                actual = primary.loc[(primary.policy == name) & (primary.capacity == CAPACITY)]
                if (not isclose(rate, actual.miss_rate.item())
                        or any(str(runs[name][k]) != str(v) for k, v in params.items())):
                    raise ValueError(f"Selected model and replay disagree for {name}")

            holdout = split.loc[h]
            if (not holdout.horizon_guard_ok or holdout.decision_overlap != 0
                    or holdout.train_last_request + h >= holdout.val_first_request):
                raise ValueError(f"Invalid internal holdout for H={h}")
            metrics = pd.read_csv(path / "metrics.csv").rename(columns={"pr_auc": "average_precision"})
            if len(metrics) != 1 or metrics.isna().any().any():
                raise ValueError(f"Invalid holdout metrics in {path}")
            diagnostics.append(metrics.assign(**context, fit_rows=holdout.train_rows,
                                              holdout_rows=holdout.val_rows))

    def combine(parts):
        data = pd.concat(parts, ignore_index=True)
        first = ["policy", "horizon", "window"]
        return data[first + [k for k in data if k not in first]]

    return dict(tuning=combine(grids), horizons=pd.DataFrame(horizons),
                candidate_counts=combine(tails), classifiers=combine(diagnostics))


def collect(models=ROOT / "models", tables=TABLES):
    def read(rel):
        return json.loads((models / rel).read_text(encoding="utf-8"))

    runs = {"classical": read("lru_lfu/results.json")}
    for name, folder in LEARNED.items():
        runs[name] = read(f"{folder}/results/h{HORIZON}/replay_results.json")
    primary, blocks = policy_tables(runs)
    # Error analysis independently replays the two learned policies.
    audit = pd.read_csv(tables / "stability_blocks.csv").set_index(["capacity", "block"]).sort_index()
    for name, column in [(LR, "lr_misses"), (DT, "tree_misses")]:
        measured = blocks[blocks.policy == name].set_index(["capacity", "block"]).sort_index()
        if not measured.misses.equals(audit[column]):
            raise ValueError(f"Stale error analysis for {name}. Run evaluation.error_analysis again.")
    return dict(baselines=primary, validation_blocks=blocks, **model_tables(models, runs, primary))


def main():
    from .plot_comparison import draw
    from .results_index import write_index

    data = collect()
    FIGURES.mkdir(parents=True, exist_ok=True)
    for name, frame in data.items():
        frame.to_csv(TABLES / f"{name}.csv", index=False, float_format="%.12g")
    draw(data)
    write_index(data)
    print(data["baselines"].iloc[:, :8].to_string(index=False))


if __name__ == "__main__":
    main()
