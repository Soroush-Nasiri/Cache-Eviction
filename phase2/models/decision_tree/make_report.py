"""Build summary plots/tables and export final markdown + Word report."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.analyze_features import load_training_table
from models.lru_lfu.simulate import CAPACITIES, TOTAL_REQUESTS, split_bounds
from models.validation import TAIL_SIZES
from src.build_dataset import CAPACITY, HORIZONS, TAIL_SIZE, WINDOW
from .train import chronological_split, results_dir
from .tune import select_baseline
from .build_complete_report import write_docx, write_markdown


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "summary"


def _load_replay(h):
    return json.loads((results_dir(WINDOW, h) / "replay_results.json").read_text(encoding="utf-8"))


def _load_lru():
    report = json.loads((ROOT.parent / "lru_lfu" / "results.json").read_text(encoding="utf-8"))
    start, end = split_bounds(TOTAL_REQUESTS, "validation")
    rows = report["results"]
    if (report["split"] != "validation" or report["warmup"] != start
            or any(r["requests"] != end - start for r in rows)):
        raise ValueError("LRU measurements must cover the shared validation stream")
    return {(r["capacity"], "LRU"): r for r in rows if r["policy"] == "LRU"}


def build_tables():
    OUT.mkdir(parents=True, exist_ok=True)
    lru = _load_lru()

    replay = []
    metrics = []
    leakage = []
    usage = []

    for h in HORIZONS:
        rep = _load_replay(h)
        grid = pd.read_csv(results_dir(WINDOW, h) / "tuning.csv", keep_default_na=False)
        params = select_baseline(grid)
        start, end = split_bounds(TOTAL_REQUESTS, "validation")
        expected = dict(params, horizon=h, window=WINDOW, split="validation",
                        warmup=start, tail_size=TAIL_SIZE)
        if any(rep[key] != value for key, value in expected.items()):
            raise ValueError(f"Stale or incompatible replay for H={h}. Re-run tail and final.")
        trows = {r["capacity"]: r for r in rep["results"]}
        if any(row["requests"] != end - start for row in trows.values()):
            raise ValueError("Unexpected validation length")
        main_rate = trows[CAPACITY]["miss_rate"]
        tail = pd.read_csv(results_dir(WINDOW, h) / "tail_size.csv").set_index("tail_size")
        selected = grid.loc[grid.class_weight == "None", "miss_rate"].min()
        if main_rate != selected or main_rate != tail.loc[TAIL_SIZE, "miss_rate"]:
            raise ValueError(f"Grid, tail and replay disagree for H={h}")
        for c in CAPACITIES:
            base = lru[(c, "LRU")]["miss_rate"]
            tree = trows[c]["miss_rate"]
            replay.append({
                "horizon": h,
                "capacity": c,
                "requests": trows[c]["requests"],
                "tree_misses": trows[c]["misses"],
                "tree_peak_bytes": trows[c]["peak_bytes"],
                **params,
                "class_weight": str(params["class_weight"]),
                "lru_miss_rate": base,
                "tree_miss_rate": tree,
                "abs_improvement": base - tree,
                "rel_improvement_pct": 100 * (base - tree) / base,
                "tree_us_per_request": trows[c]["us_per_request"],
            })

        m = pd.read_csv(results_dir(WINDOW, h) / "metrics.csv").iloc[0].to_dict()
        m["horizon"] = h
        metrics.append(m)

        u = pd.read_csv(results_dir(WINDOW, h) / "feature_usage.csv")
        u["horizon"] = h
        usage.append(u)

        frame, _ = load_training_table(horizon=h)
        train, val, train_decisions, val_decisions = chronological_split(frame, h)
        leakage.append({
            "horizon": h,
            "train_rows": len(train),
            "val_rows": len(val),
            "train_decisions": len(train_decisions),
            "val_decisions": len(val_decisions),
            "train_last_request": int(train.request_index.max()),
            "val_first_request": int(val.request_index.min()),
            "horizon_guard_ok": bool(train.request_index.max() + h < val.request_index.min()),
            "decision_overlap": int(len(set(train_decisions).intersection(set(val_decisions)))),
        })

    replay_df = pd.DataFrame(replay)
    metrics_df = pd.DataFrame(metrics).sort_values("horizon")
    leakage_df = pd.DataFrame(leakage).sort_values("horizon")
    usage_df = pd.concat(usage, ignore_index=True)

    replay_df.to_csv(OUT / "replay_comparison.csv", index=False, float_format="%.12g")
    metrics_df.to_csv(OUT / "classifier_metrics.csv", index=False, float_format="%.12g")
    leakage_df.to_csv(OUT / "leakage_checks.csv", index=False)
    usage_df.to_csv(OUT / "feature_usage_all_horizons.csv", index=False, float_format="%.12g")
    return replay_df, metrics_df, leakage_df, usage_df


def build_plots(replay_df, metrics_df, usage_df):
    # 1) miss-rate vs capacity
    fig, axes = plt.subplots(1, len(HORIZONS), figsize=(12, 3.8), layout="constrained")
    for ax, h in zip(axes, HORIZONS):
        part = replay_df[replay_df.horizon == h]
        ax.plot(part.capacity, 100 * part.lru_miss_rate, marker="o", label="LRU")
        ax.plot(part.capacity, 100 * part.tree_miss_rate, marker="o", label="Tree")
        ax.set_title(f"H={h}")
        ax.set_xlabel("Capacity")
        ax.set_ylabel("Miss rate (%)")
    axes[0].legend()
    fig.savefig(OUT / "miss_rate_vs_capacity.png", dpi=160)
    plt.close(fig)

    # 2) improvement bars
    fig, ax = plt.subplots(figsize=(8.5, 4), layout="constrained")
    width = 0.75 / len(HORIZONS)
    for i, h in enumerate(HORIZONS):
        part = replay_df[replay_df.horizon == h].sort_values("capacity")
        x = [j + (i - (len(HORIZONS) - 1) / 2) * width for j in range(len(CAPACITIES))]
        ax.bar(x, 100 * part.abs_improvement, width=width, label=f"H={h}")
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(range(len(CAPACITIES)), CAPACITIES)
    ax.set_xlabel("Capacity")
    ax.set_ylabel("LRU minus tree (percentage points)")
    ax.legend()
    fig.savefig(OUT / "improvement_over_lru.png", dpi=160)
    plt.close(fig)

    # 3) tail-size curves
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for h in HORIZONS:
        tail = pd.read_csv(results_dir(WINDOW, h) / "tail_size.csv")
        ax.plot(tail.tail_size, 100 * tail.miss_rate, marker="o", label=f"H={h}")
    ax.set_xscale("log", base=2)
    ax.set_xticks(TAIL_SIZES, TAIL_SIZES)
    ax.set_xlabel("Candidates per eviction")
    ax.set_ylabel("Miss rate (%)")
    ax.set_title("Effect of candidate count")
    ax.legend()
    fig.savefig(OUT / "tail_size_sweep.png", dpi=160)
    plt.close(fig)

    # 4) feature importances across horizons
    pivot = usage_df.pivot_table(index="feature", columns="horizon", values="importance")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    x = range(len(pivot.index))
    width = 0.75 / len(HORIZONS)
    for i, h in enumerate(HORIZONS):
        ax.bar([v + (i - (len(HORIZONS) - 1) / 2) * width for v in x], pivot[h], width=width, label=f"H={h}")
    ax.set_xticks(list(x), list(pivot.index), rotation=20)
    ax.set_ylabel("Feature importance")
    ax.set_title("Decision-tree feature importance")
    ax.legend()
    fig.savefig(OUT / "feature_importance.png", dpi=160)
    plt.close(fig)

    # 5) classifier summary
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].plot(metrics_df.horizon, metrics_df.roc_auc, marker="o", label="ROC-AUC")
    axes[0].plot(metrics_df.horizon, metrics_df.pr_auc, marker="o", label="Average precision")
    axes[0].set_xlabel("Horizon")
    axes[0].set_ylabel("Score")
    axes[0].legend()
    axes[0].set_title("Classifier quality")
    axes[1].plot(metrics_df.horizon, metrics_df.log_loss, marker="o", color="tab:red")
    axes[1].set_xlabel("Horizon")
    axes[1].set_ylabel("Log loss")
    axes[1].set_title("Classifier log-loss")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(HORIZONS, HORIZONS)
    fig.savefig(OUT / "classifier_metrics.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-docx", action="store_true", help="Only generate CSV, PNG and Markdown")
    args = parser.parse_args()
    replay, metrics, _, usage = build_tables()
    build_plots(replay, metrics, usage)
    write_markdown(OUT)
    if not args.skip_docx:
        write_docx(OUT)


if __name__ == "__main__":
    main()
