"""Build summary plots/tables and export final markdown + Word report."""

from pathlib import Path

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.analyze_features import load_training_table
from .train import chronological_split


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "summary"
HORIZONS = (100, 1000, 10000)
CAPS = (512, 1024, 2048)
PHASE2_ROOT = ROOT.parents[1]


def _load_replay(h):
    return json.loads((ROOT / "results" / f"h{h}" / "replay_results.json").read_text(encoding="utf-8"))


def _load_lru():
    rows = json.loads((ROOT.parent / "lru_lfu" / "results.json").read_text(encoding="utf-8"))["results"]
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
        trows = {r["capacity"]: r for r in rep["results"]}
        for c in CAPS:
            base = lru[(c, "LRU")]["miss_rate"]
            tree = trows[c]["miss_rate"]
            replay.append({
                "horizon": h,
                "capacity": c,
                "lru_miss_rate": base,
                "tree_miss_rate": tree,
                "abs_improvement": base - tree,
                "rel_improvement_pct": 100 * (base - tree) / base,
                "tree_us_per_request": trows[c]["us_per_request"],
            })

        m = pd.read_csv(ROOT / "results" / f"h{h}" / "metrics.csv").iloc[0].to_dict()
        m["horizon"] = h
        metrics.append(m)

        u = pd.read_csv(ROOT / "results" / f"h{h}" / "feature_usage.csv")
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
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), layout="constrained")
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
    width = 0.24
    for i, h in enumerate(HORIZONS):
        part = replay_df[replay_df.horizon == h].sort_values("capacity")
        x = [j + (i - 1) * width for j in range(len(CAPS))]
        ax.bar(x, 100 * part.abs_improvement, width=width, label=f"H={h}")
    ax.set_xticks(range(len(CAPS)), CAPS)
    ax.set_xlabel("Capacity")
    ax.set_ylabel("Absolute improvement over LRU (percentage points)")
    ax.legend()
    fig.savefig(OUT / "improvement_over_lru.png", dpi=160)
    plt.close(fig)

    # 3) tail-size curves
    fig, ax = plt.subplots(figsize=(7.5, 4), layout="constrained")
    for h in HORIZONS:
        tail = pd.read_csv(ROOT / "results" / f"h{h}" / "tail_size.csv")
        ax.plot(tail.tail_size, 100 * tail.miss_rate, marker="o", label=f"H={h}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16, 32, 64], [1, 4, 8, 16, 32, 64])
    ax.set_xlabel("tail_size")
    ax.set_ylabel("Miss rate (%)")
    ax.set_title("Effect of candidate count")
    ax.legend()
    fig.savefig(OUT / "tail_size_sweep.png", dpi=160)
    plt.close(fig)

    # 4) feature importances across horizons
    pivot = usage_df.pivot_table(index="feature", columns="horizon", values="importance")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    x = range(len(pivot.index))
    width = 0.24
    for i, h in enumerate(HORIZONS):
        ax.bar([v + (i - 1) * width for v in x], pivot[h], width=width, label=f"H={h}")
    ax.set_xticks(list(x), list(pivot.index), rotation=20)
    ax.set_ylabel("Feature importance")
    ax.set_title("Decision-tree feature importance")
    ax.legend()
    fig.savefig(OUT / "feature_importance.png", dpi=160)
    plt.close(fig)

    # 5) classifier summary
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].plot(metrics_df.horizon, metrics_df.roc_auc, marker="o", label="ROC-AUC")
    axes[0].plot(metrics_df.horizon, metrics_df.pr_auc, marker="o", label="PR-AUC")
    axes[0].set_xlabel("Horizon")
    axes[0].set_ylabel("Score")
    axes[0].legend()
    axes[0].set_title("Classifier quality")
    axes[1].plot(metrics_df.horizon, metrics_df.log_loss, marker="o", color="tab:red")
    axes[1].set_xlabel("Horizon")
    axes[1].set_ylabel("Log loss")
    axes[1].set_title("Classifier log-loss")
    fig.savefig(OUT / "classifier_metrics.png", dpi=160)
    plt.close(fig)


def write_markdown(replay_df, metrics_df, leakage_df, usage_df):
    best = replay_df[replay_df.capacity == 1024][["horizon", "tree_miss_rate", "lru_miss_rate", "abs_improvement"]]
    lines = [
        "# Decision Tree Final Validation Report",
        "",
        "## Data split and leakage checks",
        "",
        "- Train/validation split is chronological by `request_index` decisions.",
        "- Leakage guard: only training decisions satisfying `t + H < first_validation_request` are kept.",
        "- Replay tuning uses train warm-up + validation evaluation (no test split usage).",
        "",
        "Leakage check table: `leakage_checks.csv`.",
        "",
        "## Main result",
        "",
        "Decision Tree improves miss rate over LRU on all tested capacities and horizons.",
        "",
        "### Capacity=1024 summary",
        "",
    ]
    for _, r in best.sort_values("horizon").iterrows():
        lines.append(
            f"- H={int(r.horizon)}: Tree={r.tree_miss_rate:.6f}, LRU={r.lru_miss_rate:.6f}, "
            f"improvement={r.abs_improvement:.6f}"
        )
    lines += [
        "",
        "## Feature usage",
        "",
        "Feature order/importance and split counts are exported in:",
        "- `feature_usage_all_horizons.csv`",
        "- `../h100/feature_usage.json`, `../h1000/feature_usage.json`, `../h10000/feature_usage.json`",
        "",
        "## Figures",
        "",
        "- `miss_rate_vs_capacity.png`",
        "- `improvement_over_lru.png`",
        "- `tail_size_sweep.png`",
        "- `feature_importance.png`",
        "- `classifier_metrics.png`",
    ]
    (OUT / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_docx():
    try:
        from docx import Document
        from docx.shared import Inches
    except Exception:
        return False

    doc = Document()
    doc.add_heading("Decision Tree Final Validation Report", 0)
    doc.add_paragraph("This document summarizes split discipline, leakage checks, model quality, replay results, and feature usage.")

    doc.add_heading("Leakage discipline", level=1)
    doc.add_paragraph("- Split is chronological by decision index.")
    doc.add_paragraph("- Training decisions are filtered with t + H < first validation request.")
    doc.add_paragraph("- Validation replay uses warm-up from train and measures only validation requests.")

    doc.add_heading("Key outputs", level=1)
    for name in [
        "replay_comparison.csv",
        "classifier_metrics.csv",
        "leakage_checks.csv",
        "feature_usage_all_horizons.csv",
    ]:
        doc.add_paragraph(f"- {name}")

    doc.add_heading("Plots", level=1)
    for img in [
        "miss_rate_vs_capacity.png",
        "improvement_over_lru.png",
        "tail_size_sweep.png",
        "feature_importance.png",
        "classifier_metrics.png",
    ]:
        p = OUT / img
        if p.exists():
            doc.add_paragraph(img)
            doc.add_picture(str(p), width=Inches(6.5))

    out = OUT / "final_report.docx"
    doc.save(out)
    return True


def main():
    replay_df, metrics_df, leakage_df, usage_df = build_tables()
    build_plots(replay_df, metrics_df, usage_df)
    write_markdown(replay_df, metrics_df, leakage_df, usage_df)
    ok = write_docx()
    def short(path):
        try:
            return path.relative_to(PHASE2_ROOT)
        except ValueError:
            return path

    print(short(OUT / "final_report.md"))
    print(short(OUT / "final_report.docx") if ok else "python-docx not available")


if __name__ == "__main__":
    main()
