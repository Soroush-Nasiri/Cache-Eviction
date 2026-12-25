"""Regression tests for the classifier split, online feature history and eviction."""

import random
import unittest
from importlib.util import find_spec
from unittest.mock import patch

from src.build_dataset import SELECTED_FEATURES, TAIL_SIZE, TRAIN_SIZE, ml_features


HAS_DEPS = all(find_spec(name) for name in ("numpy", "pandas", "sklearn", "joblib"))
if HAS_DEPS:
    import numpy as np
    import pandas as pd

    from models.logistic_regression import tune
    from models.logistic_regression.policy import LogisticPolicy
    from models.logistic_regression.train import fit, split_decisions
    from models.lru_lfu.policies import LRU
    from models.lru_lfu.simulate import TOTAL_REQUESTS, split_bounds


@unittest.skipUnless(HAS_DEPS, "Install requirements-analysis.txt to test logistic regression")
class LogisticRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        histories = [[], [3], [1, 4], [1, 3, 5], [2, 3, 6], [1, 2, 3, 5, 6]]
        raw = pd.DataFrame([ml_features(h, 7, 7, i % 2) for i, h in enumerate(histories)])
        raw["label"] = [0, 0, 1, 0, 1, 1]
        cls.model = fit(raw)

    def test_split_excludes_labels_touching_holdout_and_preserves_groups(self):
        # The last two training decisions would reach or cross request 50.
        frame = pd.DataFrame({"request_index": np.repeat([10, 39, 40, 41, 50], TAIL_SIZE)})
        train, holdout = split_decisions(frame, horizon=10)
        self.assertEqual(train.request_index.tolist(), [10] * TAIL_SIZE + [39] * TAIL_SIZE)
        self.assertEqual(holdout.request_index.tolist(), [50] * TAIL_SIZE)
        self.assertLess(train.request_index.max() + 10, holdout.request_index.min())
        with self.assertRaises(ValueError):
            split_decisions(frame, horizon=40)

    def test_validation_loader_stops_before_test(self):
        start, end = split_bounds(TOTAL_REQUESTS, "validation")
        with patch.object(tune, "load_trace", return_value=range(end)) as loader:
            warmup, measured = tune.validation_stream("trace.csv")
        loader.assert_called_once_with("trace.csv", limit=end)
        self.assertEqual((len(warmup), measured[0], measured[-1]), (TRAIN_SIZE, start, end - 1))

    def test_score_and_victim_match_pipeline_on_independent_history(self):
        rng = random.Random(30)
        seq = [rng.randrange(11) for _ in range(250)]
        raw, scores, decisions = [], [], []
        for window in (3, 25):
            policy = LogisticPolicy(6, self.model, tail_size=4, window=window)
            for t, obj in enumerate(seq):
                before = list(policy.cache)
                hit = obj in before
                full_miss = not hit and len(before) == policy.capacity
                if full_miss:
                    start = max(0, t - window)
                    offset = len(raw)
                    for candidate in before[:policy.tail_size]:
                        positions = [i for i in range(start, t) if seq[i] == candidate]
                        older = candidate in seq[:start]
                        raw.append(ml_features(positions, t, window, older))
                        scores.append(policy.score(candidate))
                self.assertEqual(policy.access(obj), hit)
                if full_miss:
                    evicted, = set(before).difference(policy.cache)
                    decisions.append((offset, len(raw), before.index(evicted)))

        frame = pd.DataFrame(raw)
        self.assertTrue({0, 1, 2, 3}.issubset(set(frame.frequency)))
        expected = self.model.decision_function(frame[list(SELECTED_FEATURES)])
        np.testing.assert_allclose(scores, expected, atol=1e-10, rtol=0)
        for start, end, victim_index in decisions:
            self.assertEqual(victim_index, np.argmin(expected[start:end]))

    def test_only_oldest_candidates_are_scored_and_lowest_is_removed(self):
        policy = LogisticPolicy(3, self.model, tail_size=2)
        for key in "ABC":
            policy.access(key)
        with patch.object(policy, "score", side_effect={"A": 1, "B": 0, "C": -1}.get) as score:
            self.assertFalse(policy.access("D"))
        self.assertEqual([call.args[0] for call in score.call_args_list], ["A", "B"])
        self.assertEqual(list(policy.cache), ["A", "C", "D"])

    def test_tied_scores_and_single_candidate_follow_lru(self):
        tied = LogisticPolicy(3, self.model, tail_size=3)
        tied.coef = [0.0] * len(SELECTED_FEATURES)
        single = LogisticPolicy(3, self.model, tail_size=1)
        ref = LRU(3)
        for key in "ABCADBBDABFFACB":
            hit = ref.access(key)
            for policy in (tied, single):
                self.assertEqual(policy.access(key), hit)
                self.assertEqual(list(policy.cache), list(ref.cache))

    def test_window_expiry_updates_gap_sum_even_after_eviction(self):
        policy = LogisticPolicy(1, self.model, tail_size=1, window=5)
        for key in "AABBA":
            policy.access(key)
        positions, squares = policy.history["A"]
        self.assertEqual((list(positions), squares), ([0, 1, 4], 10))
        self.assertNotIn("A", policy.older)
        policy.access("C")
        positions, squares = policy.history["A"]
        self.assertEqual((list(positions), squares), ([1, 4], 9))
        self.assertIn("A", policy.older)
        for key in "DEFG":
            policy.access(key)
        self.assertNotIn("A", policy.history)
        self.assertIn("A", policy.older)
