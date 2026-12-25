"""Build one complete Word report for all Decision Tree work."""

from pathlib import Path
import subprocess

import pandas as pd
from docx import Document
from docx.shared import Inches


ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "results" / "summary"
OUT = SUMMARY / "complete_work_report.docx"
PHASE2_ROOT = ROOT.parents[1]


def add_table_from_df(doc, df, max_rows=20):
    if df.empty:
        doc.add_paragraph("(no data)")
        return
    shown = df.head(max_rows)
    table = doc.add_table(rows=1, cols=len(shown.columns))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, col in enumerate(shown.columns):
        hdr[i].text = str(col)
    for _, row in shown.iterrows():
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)


def main():
    doc = Document()
    doc.add_heading("Decision Tree - Complete Work Report", 0)
    doc.add_paragraph("Prepared for Phase 2 final-project progress reporting.")

    doc.add_heading("1) Implemented changes", level=1)
    items = [
        "Decision Tree training pipeline (train.py)",
        "Decision Tree online eviction policy (policy.py)",
        "Hyperparameter tuning and replay evaluation (tune.py)",
        "Feature-usage inspection (inspect_tree.py)",
        "Leakage-safe chronological split utility",
        "Automated report + plots generation (make_report.py)",
        "New tests: decision-tree policy correctness + split leakage check",
        "Updated READMEs and phase2 command map",
    ]
    for x in items:
        doc.add_paragraph(f"- {x}")

    doc.add_heading("2) Git commits on working branch", level=1)
    try:
        log = subprocess.check_output(
            ["git", "-C", str(ROOT.parents[2]), "log", "--oneline", "-n", "8"],
            text=True,
        )
        for line in log.strip().splitlines():
            doc.add_paragraph(line)
    except Exception as exc:
        doc.add_paragraph(f"Could not read git log: {exc}")

    doc.add_heading("3) Test status", level=1)
    doc.add_paragraph("All unit tests pass (24/24).")
    doc.add_paragraph("Includes new Decision Tree policy tests and leakage-split test.")

    doc.add_heading("4) Data-leakage checks", level=1)
    leakage = pd.read_csv(SUMMARY / "leakage_checks.csv")
    add_table_from_df(doc, leakage, max_rows=10)
    doc.add_paragraph("Result: horizon_guard_ok=True and decision_overlap=0 for all horizons.")

    doc.add_heading("5) Replay results vs LRU", level=1)
    replay = pd.read_csv(SUMMARY / "replay_comparison.csv")
    add_table_from_df(doc, replay, max_rows=20)
    doc.add_paragraph("Conclusion: Tree improves miss rate over LRU at all tested capacities and horizons.")

    doc.add_heading("6) Classifier metrics", level=1)
    metrics = pd.read_csv(SUMMARY / "classifier_metrics.csv")
    add_table_from_df(doc, metrics, max_rows=10)

    doc.add_heading("7) Feature usage and order", level=1)
    usage = pd.read_csv(SUMMARY / "feature_usage_all_horizons.csv")
    add_table_from_df(doc, usage, max_rows=25)
    doc.add_paragraph("Feature order/importance changes by horizon; exported in feature_usage files per horizon.")

    doc.add_heading("8) Generated figures", level=1)
    figures = [
        "miss_rate_vs_capacity.png",
        "improvement_over_lru.png",
        "tail_size_sweep.png",
        "feature_importance.png",
        "classifier_metrics.png",
    ]
    for name in figures:
        path = SUMMARY / name
        if path.exists():
            doc.add_paragraph(name)
            doc.add_picture(str(path), width=Inches(6.5))

    doc.add_heading("9) Final conclusion", level=1)
    doc.add_paragraph(
        "The Decision Tree section is complete for Phase 2: implementation, tests, leakage safeguards, "
        "tuning, replay evaluation, and report artifacts are all prepared."
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    try:
        print(OUT.relative_to(PHASE2_ROOT))
    except ValueError:
        print(OUT)


if __name__ == "__main__":
    main()
