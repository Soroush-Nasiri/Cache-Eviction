"""Publish the same measured validation results in Markdown and Word."""

import csv
from pathlib import Path


SUMMARY = Path(__file__).resolve().parent / "results" / "summary"


def sections(folder):
    def read(name):
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    replay = read("replay_comparison.csv")
    checks = read("leakage_checks.csv")
    scores = read("classifier_metrics.csv")
    if not replay or not checks or not scores:
        raise ValueError("Missing validation results")
    changes = [float(r["abs_improvement"]) for r in replay]
    wins = sum(d > 0 for d in changes)
    ties = changes.count(0)
    yield (
        "Decision tree validation",
        f"Over {int(replay[0]['requests']):,} validation requests per run, the equal-weight tree "
        f"had fewer misses than LRU in {wins} of {len(replay)} comparisons, "
        f"tied in {ties} and had more misses in {len(replay) - wins - ties}. "
        "These measurements use the same stream as tuning.",
        [["Horizon", "Slots", "Misses", "Tree", "LRU", "Gain (pp)"]] + [
            [r["horizon"], r["capacity"], f"{int(r['tree_misses']):,}",
             f"{float(r['tree_miss_rate']):.4%}", f"{float(r['lru_miss_rate']):.4%}",
             f"{100 * d:+.4f}"] for r, d in zip(replay, changes)
        ],
        "Gain is the LRU miss rate minus the tree miss rate in percentage points.",
        [("Miss rate by capacity", "miss_rate_vs_capacity.png"),
         ("Change from LRU", "improvement_over_lru.png")],
    )

    failed = [r["horizon"] for r in checks
              if r["horizon_guard_ok"] != "True" or int(r["decision_overlap"]) != 0]
    status = ("Split checks failed for H = " + ", ".join(failed) + "." if failed else
              f"All {len(checks)} internal splits passed both checks.")
    yield (
        "Chronological holdout",
        status + " Each training label must end before the first holdout decision. "
        "No eviction decision may appear in both parts.",
        [["Horizon", "Train rows", "Held out", "Last train", "First held", "Guard", "Overlap"]] + [
            [r[k] for k in ("horizon", "train_rows", "val_rows", "train_last_request",
                            "val_first_request", "horizon_guard_ok", "decision_overlap")]
            for r in checks
        ],
        "The fixed classifier uses a chronological holdout within training. Last train and "
        "first held give request indices. Overlap counts shared decisions. AP is average precision.",
        [("Classifier metrics", "classifier_metrics.png")],
    )
    yield (
        "Classifier metrics",
        "The classifier uses a probability threshold of 0.5. The eviction policy uses the "
        "ranking of reuse probabilities, with the oldest candidate first on a tie.",
        [["Horizon", "ROC AUC", "AP", "Log loss", "Precision", "Recall", "F1"]] + [
            [r["horizon"]] + [f"{float(r[k]):.4f}" for k in
                              ("roc_auc", "pr_auc", "log_loss", "precision", "recall", "f1")]
            for r in scores
        ],
        "", [],
    )
    models = {r["horizon"]: r for r in replay}
    yield (
        "Cache policy selection",
        "For each horizon, the grid selects the equal-weight configuration with the lowest "
        "validation miss rate. Balanced runs remain separate. The policy fits all training "
        "candidates and reuses the selected configuration across capacities.",
        [["Horizon", "Criterion", "Depth limit", "Min. leaf"]] + [
            [h, r["criterion"], r["max_depth"], r["min_samples_leaf"]] for h, r in models.items()
        ],
        "The sweep varies the number of oldest residents scored on each eviction. "
        "Feature importance measures the share of impurity reduction in the fitted policy tree.",
        [("Candidate sweep", "tail_size_sweep.png"),
         ("Feature importance", "feature_importance.png")],
    )


def write_markdown(folder):
    lines = []
    for title, intro, rows, note, charts in sections(folder):
        lines.extend([("# " if not lines else "## ") + title, "", intro, ""])
        for i, row in enumerate(rows):
            lines.append("| " + " | ".join(row) + " |")
            if i == 0:
                lines.append("|" + " ---: |" * len(row))
        lines.append("")
        if note:
            lines.extend([note, ""])
        for label, name in charts:
            lines.extend([f"![{label}]({name})", ""])
    (folder / "final_report.md").write_text("\n".join(lines), encoding="utf-8")


def write_docx(folder=SUMMARY):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor

    doc = Document()
    page = doc.sections[0]
    page.top_margin = page.bottom_margin = Inches(0.65)
    page.left_margin = page.right_margin = Inches(0.85)
    doc.styles["Normal"].font.size = Pt(11)
    for i, (title, intro, rows, note, charts) in enumerate(sections(folder)):
        heading = doc.add_heading(title, level=2 if i == 2 else 1)
        heading.paragraph_format.page_break_before = i in (1, 3)
        heading.paragraph_format.space_before = Pt(6)
        heading.runs[0].font.color.rgb = RGBColor(0, 0, 0)
        doc.add_paragraph(intro)
        table = doc.add_table(rows=0, cols=len(rows[0]))
        table.style = "Light Shading Accent 1"
        for index, row in enumerate(rows):
            for value, cell in zip(row, table.add_row().cells):
                p = cell.paragraphs[0]
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.space_before = Pt(3)
                run = p.add_run(value)
                run.bold = index == 0
                run.font.size = Pt(10)
        if note:
            doc.add_paragraph(note).paragraph_format.space_before = Pt(8)
        for label, name in charts:
            shape = doc.add_picture(str(folder / name), width=Inches(5.65))
            shape._inline.docPr.set("descr", label)
            doc.paragraphs[-1].alignment = 1
    doc.save(folder / "final_report.docx")


if __name__ == "__main__":
    write_docx()
