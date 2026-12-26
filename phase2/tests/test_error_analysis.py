"""Check validation-only outcome windows, denominators and paired comparisons."""

import unittest
from importlib.util import find_spec

HAS_DEPS = all(find_spec(p) for p in ("pandas", "sklearn", "numpy"))
if HAS_DEPS:
    import numpy as np
    import pandas as pd
    from evaluation.error_analysis import feature_rows, paired_rows, rank_metrics, stability
    from evaluation.replay import Decision, DT, LR, block_rows, label_events
    from src.build_dataset import TAIL_SIZE


@unittest.skipUnless(HAS_DEPS, "Install the analysis dependencies")
class ErrorAnalysisTests(unittest.TestCase):
    def test_exact_horizon_and_first_return(self):
        log = [Decision(0, ("x", "y", "z"), {LR: 0, DT: 1})]
        frame = label_events(log, ["q", "x", "x", "y", "z"], 3, [LR, DT])
        self.assertEqual(frame.loc[0, LR], 1)
        self.assertEqual(frame.loc[0, DT], 3)
        self.assertEqual(frame.loc[0, "returning"], 2)

    def test_missing_followup_is_not_a_negative(self):
        log = [Decision(1, ("x", "y"), {LR: 0})]
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            label_events(log, ["q", "a", "y"], 2, [LR])
        row = label_events(log, ["q", "a", "y", "y", "x"], 2, [LR]).iloc[0]
        self.assertEqual(row[LR], 3)
        self.assertEqual(row.returning, 1)

    def test_mixed_and_possible_denominators(self):
        df = pd.DataFrame({"returning": [0, TAIL_SIZE, 1, 2],
                           "oldest_distance": [1001, 50, 1001, 1001],
                           LR: [1001, 50, 1, 1001], DT: [1001, 50, 1001, 1000]})
        row = rank_metrics(df, LR, "shared_lru")
        self.assertEqual(row["mixed"], 2)
        self.assertEqual(row["mixed_success"], .5)
        self.assertAlmostEqual(row["success_if_possible"], 2 / 3)
        self.assertEqual(row["uniform_mixed_success"], 1 - 1.5 / TAIL_SIZE)
        short, full = paired_rows(df)
        self.assertEqual(short["only_tree_returns"], 0)
        self.assertEqual(full["only_tree_returns"], 1)
        self.assertEqual(full["only_lr_returns"], 1)

    def test_missing_and_observed_zero_gaps_stay_separate(self):
        df = pd.DataFrame({"frequency": [1, 2, 3, 10], "last_gap": [0, 100, 1, 200],
                           "mean_gap": [0, 100, 1, 200], "std_gap": [0, 0, 0, 220],
                           "seen_before_window": [0, 0, 1, 1], LR: [50, 1001, 1001, 1000]})
        rows = pd.DataFrame(feature_rows({LR: df}))
        self.assertTrue(rows.groupby("feature").evictions.sum().eq(4).all())
        self.assertTrue(rows.groupby("feature").returns.sum().eq(2).all())
        std = rows[rows.feature == "std_gap"].set_index("group")
        self.assertEqual(std.loc["Missing", "evictions"], 2)
        self.assertEqual(std.loc["0 to 100", "evictions"], 1)

    def test_block_signs_and_replay_guard(self):
        masks = {LR: np.array([True, False] * 10), DT: np.array([False, False] * 10)}
        saved = {k: {1024: dict(requests=20, misses=m.sum(), block_miss_rates=[m.mean()] * 10)}
                 for k, m in masks.items()}
        blocks = pd.DataFrame(block_rows(masks, 1024, saved))
        result = next(stability(blocks))
        self.assertEqual(result["tree_wins"], 10)
        self.assertEqual(result["tree_gain_pp"], 50)
        self.assertEqual(result["lr_only_misses"], 10)
        saved[LR][1024]["misses"] += 1
        with self.assertRaisesRegex(ValueError, "Replay mismatch"):
            list(block_rows(masks, 1024, saved))
