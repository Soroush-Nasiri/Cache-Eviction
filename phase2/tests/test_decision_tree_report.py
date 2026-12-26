"""Regressions for reports that previously asserted success unconditionally."""

import csv
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from models.decision_tree.build_complete_report import SUMMARY, write_markdown


class ReportTests(unittest.TestCase):
    def test_losses_and_split_failures_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for name in ("replay_comparison.csv", "leakage_checks.csv", "classifier_metrics.csv"):
                with (SUMMARY / name).open() as source:
                    row = next(csv.DictReader(source))
                if name == "replay_comparison.csv":
                    row.update(tree_miss_rate="0.4", lru_miss_rate="0.3", abs_improvement="-0.1")
                if name == "leakage_checks.csv":
                    row.update(horizon_guard_ok="False", decision_overlap="1")
                with (out / name).open("w", newline="") as target:
                    writer = csv.DictWriter(target, fieldnames=row.keys())
                    writer.writeheader()
                    writer.writerow(row)
            write_markdown(out)
            report = (out / "final_report.md").read_text()
            self.assertIn("more misses in 1", report)
            self.assertIn("Split checks failed", report)
            self.assertNotIn("passed both checks", report)

    @unittest.skipUnless(all(find_spec(p) for p in ("matplotlib", "pandas", "sklearn")),
                         "Requires analysis packages")
    def test_incompatible_replay_is_rejected(self):
        from models.decision_tree import make_report
        from src.build_dataset import HORIZONS

        stale = make_report._load_replay(HORIZONS[0])
        stale["class_weight"] = "balanced"
        with tempfile.TemporaryDirectory() as tmp, patch.object(make_report, "OUT", Path(tmp)), \
                patch.object(make_report, "_load_replay", return_value=stale):
            with self.assertRaisesRegex(ValueError, "incompatible replay"):
                make_report.build_tables()
