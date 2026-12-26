"""Check the combined tables, stale inputs and the full-run command plan."""

import json
from importlib.util import find_spec
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_all
from src.build_dataset import HORIZON, HORIZONS

HAS_DEPS = all(find_spec(p) for p in ("pandas", "sklearn", "numpy"))
if HAS_DEPS:
    import pandas as pd
    from evaluation.compare_baselines import (BLOCKS, CAPACITIES, DT, LR, ROOT, TABLES,
                                              TAIL_SIZES, check_run, collect, selection)


class RunnerTests(unittest.TestCase):
    @patch("builtins.print")
    def test_summary_needs_no_trace(self, _print):
        with patch("sys.argv", ["run_all.py", "--summary-only"]), patch.object(run_all, "run") as run:
            run_all.main()
        run.assert_called_once_with("evaluation.compare_baselines")

    @patch("builtins.print")
    def test_clean_run_orders_dependencies_and_stays_on_validation(self, _print):
        with patch("sys.argv", ["run_all.py"]), patch.object(run_all, "run") as run, \
                patch.object(run_all, "TRACE", Path(__file__)):
            run_all.main()
        commands = [c.args for c in run.call_args_list]
        self.assertEqual(commands[0][0], "models.lru_lfu.simulate")
        self.assertIn("validation", commands[0])
        self.assertFalse(any("test" in c for c in commands))
        self.assertEqual(commands[1], ("src.reproduce",))
        self.assertEqual(commands[-2:], [("evaluation.error_analysis",),
                                         ("evaluation.compare_baselines",)])
        for name in ("logistic_regression", "decision_tree"):
            tuning = [cmd for cmd in commands if cmd[0] == f"models.{name}.tune"]
            for h in HORIZONS:
                stages = [cmd[1] for cmd in tuning if cmd[-1] == h]
                final = name == "decision_tree" or h == HORIZON
                self.assertEqual(stages, ["grid", "tail"] + (["final"] if final else []))

    def test_missing_trace_fails_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp, patch("sys.argv", ["run_all.py"]), \
                patch.object(run_all, "TRACE", Path(tmp) / "missing.csv"), \
                patch.object(run_all, "run") as run, patch("sys.stderr"):
            with self.assertRaises(SystemExit):
                run_all.main()
            run.assert_not_called()


@unittest.skipUnless(HAS_DEPS, "Install the analysis dependencies")
class ComparisonTests(unittest.TestCase):
    def test_saved_grid_and_replay_agree(self):
        data = collect()
        base = data["baselines"]
        self.assertEqual(len(base), 4 * len(CAPACITIES))
        self.assertEqual(len(data["validation_blocks"]), BLOCKS * len(base))
        self.assertEqual(len(data["candidate_counts"]), 2 * len(HORIZONS) * len(TAIL_SIZES))
        self.assertEqual(len(data["classifiers"]), 2 * len(HORIZONS))
        self.assertTrue(base.loc[base.policy == "LRU", "gain_vs_lru_pp"].eq(0).all())
        self.assertTrue(data["tuning"].groupby(["policy", "horizon"]).selected.sum().eq(1).all())
        for row in base.itertuples():
            part = base[(base.capacity == row.capacity) & (base.policy == "LRU")]
            self.assertEqual(part.misses.item() - row.misses, row.misses_saved_vs_lru)
            self.assertAlmostEqual(100 * (part.miss_rate.item() - row.miss_rate), row.gain_vs_lru_pp)

    def test_reject_stale_or_partial_benchmark(self):
        source = ROOT / "models/lru_lfu/results.json"
        doc = json.loads(source.read_text())
        env = {k: doc[k] for k in ("machine", "python")}
        for changes in (dict(split="test"), dict(machine="different"), dict(results=doc["results"][:-1]),
                        dict(results=doc["results"] + doc["results"][:1])):
            with self.assertRaises(ValueError):
                check_run({**doc, **changes}, ["LRU", "LFU"], env)
        doc["results"][0]["block_miss_rates"][0] += .01
        with self.assertRaisesRegex(ValueError, "measurements"):
            check_run(doc, ["LRU", "LFU"], env)

    def test_stale_error_replay_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit = pd.read_csv(TABLES / "stability_blocks.csv")
            audit.loc[0, "tree_misses"] += 1
            audit.to_csv(Path(tmp) / "stability_blocks.csv", index=False)
            with self.assertRaisesRegex(ValueError, "Stale error analysis"):
                collect(tables=Path(tmp))

    def test_balanced_control_and_incomplete_grid(self):
        source = ROOT / "models/decision_tree/results/h100/tuning.csv"
        grid = pd.read_csv(source, keep_default_na=False)
        grid.loc[grid.class_weight == "balanced", "miss_rate"] = 0
        eligible, best, params = selection(grid, DT)
        self.assertTrue(eligible[best])
        self.assertEqual(params["class_weight"], "None")
        with self.assertRaisesRegex(ValueError, "grid"):
            selection(grid.iloc[1:], DT)

    def test_grid_ties_use_first_configuration(self):
        source = ROOT / "models/logistic_regression/results/h1000/tuning.csv"
        grid = pd.read_csv(source, keep_default_na=False)
        grid.miss_rate = .3
        _, best, _ = selection(grid, LR)
        self.assertEqual(best, 0)
