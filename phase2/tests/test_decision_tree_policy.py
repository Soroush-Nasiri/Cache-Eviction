import random
import unittest
from collections import deque
from importlib.util import find_spec


HAS_DEPS = all(find_spec(name) for name in ("numpy", "pandas", "sklearn"))
if HAS_DEPS:
    import numpy as np
    import pandas as pd
    from sklearn.pipeline import Pipeline
    from sklearn.tree import DecisionTreeClassifier

    from models.decision_tree.policy import DecisionTreePolicy
    from models.decision_tree.preprocessing import TreePreprocessor
    from models.decision_tree.train import FEATURES
    from models.decision_tree.tune import select_baseline
    from src.build_dataset import ml_features


@unittest.skipUnless(HAS_DEPS, "Install requirements-analysis.txt to run policy tests")
class DecisionTreePolicyTests(unittest.TestCase):
    def setUp(self):
        histories = [[2], [1, 4], [2, 4, 6], [1, 2, 6], [1, 3, 5, 6]]
        raw = pd.DataFrame([ml_features(h, 7, 7, i % 2) for i, h in enumerate(histories)])
        raw["label"] = [0, 0, 1, 0, 1]
        self.raw = raw[list(FEATURES) + ["label"]]
        self.pipeline = Pipeline([
            ("preprocessor", TreePreprocessor(features=FEATURES)),
            ("classifier", DecisionTreeClassifier(max_depth=3, random_state=0)),
        ]).fit(self.raw[FEATURES], self.raw.label)

    def test_internal_score_matches_sklearn_probability(self):
        policy = DecisionTreePolicy(capacity=8, pipeline=self.pipeline)
        transformed = self.pipeline.named_steps["preprocessor"].transform(self.raw[FEATURES])
        clf = self.pipeline.named_steps["classifier"]
        class1 = clf.classes_.tolist().index(1)
        for row in transformed.to_numpy(dtype=float):
            expected = clf.predict_proba(pd.DataFrame([row], columns=FEATURES))[0, class1]
            self.assertAlmostEqual(policy._score(row.tolist()), expected)

    def test_feature_encoding_uses_tree_sentinels(self):
        policy = DecisionTreePolicy(capacity=8, pipeline=self.pipeline)
        policy.history = {
            1: [deque([0]), 0],
            2: [deque([0, 3]), 9],
            3: [deque([0, 3, 7]), 25],
        }
        policy.older = {2}
        self.assertEqual(policy._features(1), [1.0, -1.0, -1.0, -1.0, 0.0])
        self.assertEqual(policy._features(2), [2.0, 3, 3.0, -1.0, 1.0])
        np.testing.assert_allclose(policy._features(3), [3.0, 4, 3.5, 0.5, 0.0])

    def test_equal_scores_keep_lru_tie_break(self):
        policy = DecisionTreePolicy(capacity=3, pipeline=self.pipeline, tail_size=3, window=5)
        policy._score = lambda _: 0.0
        for key in (1, 2, 3):
            self.assertFalse(policy.access(key))
        self.assertFalse(policy.access(4))
        self.assertEqual(list(policy.cache.keys()), [2, 3, 4])

    def test_float32_boundary_matches_sklearn(self):
        # The H=10,000 failure involved the midpoint between these float32 values.
        middle = np.float32(3400.2)
        lo = float(np.nextafter(middle, np.float32(0)))
        hi = float(np.nextafter(middle, np.float32(np.inf)))
        frame = pd.DataFrame([[6, 1, lo, 6798.4, 1], [6, 1, hi, 6798.4, 1]], columns=FEATURES)
        self.pipeline.fit(frame, [0, 1])
        policy = DecisionTreePolicy(2, self.pipeline)
        row = [6, 1, 3400.2, 6798.4, 1]
        self.assertGreater(row[2], policy.threshold[0])
        expected = self.pipeline.predict_proba(pd.DataFrame([row], columns=FEATURES))[0, 1]
        self.assertEqual(policy._score(row), expected)
        self.assertEqual(expected, 0.0)

    def test_sliding_history_and_victims_match_uncached_pipeline(self):
        rng = random.Random(42)
        stream = [rng.randrange(12) for _ in range(300)]
        raw, scores, decisions = [], [], []
        for window in (3, 25):
            policy = DecisionTreePolicy(7, self.pipeline, tail_size=4, window=window)
            for t, obj in enumerate(stream):
                before = list(policy.cache)
                hit = obj in before
                miss = not hit and len(before) == policy.capacity
                if miss:
                    start = max(0, t - window)
                    offset = len(raw)
                    for key in before[:policy.tail_size]:
                        positions = [i for i in range(start, t) if stream[i] == key]
                        raw.append(ml_features(positions, t, window, key in stream[:start]))
                        scores.append(policy._score(policy._features(key)))
                self.assertEqual(policy.access(obj), hit)
                if miss:
                    victim, = set(before).difference(policy.cache)
                    decisions.append((offset, len(raw), before.index(victim)))
        expected = self.pipeline.predict_proba(pd.DataFrame(raw)[FEATURES])[:, 1]
        np.testing.assert_allclose(scores, expected, rtol=0, atol=1e-12)
        for start, stop, actual in decisions:
            self.assertEqual(actual, np.argmin(expected[start:stop]))

    def test_balanced_control_cannot_win_baseline_selection(self):
        table = pd.DataFrame([
            ("gini", "balanced", 6, 64, 0.30),
            ("entropy", "None", 8, 16, 0.35),
            ("gini", "None", 6, 64, 0.34),
        ], columns=["criterion", "class_weight", "max_depth", "min_samples_leaf", "miss_rate"])
        self.assertEqual(select_baseline(table), dict(criterion="gini", class_weight=None,
                                                      max_depth=6, min_samples_leaf=64))
        with self.assertRaises(ValueError):
            select_baseline(table.iloc[:1])

    def test_invalid_cache_configuration(self):
        for cap, tail, window in [(0, 1, 10), (2, 0, 10), (2, 1, 0)]:
            with self.assertRaises(ValueError):
                DecisionTreePolicy(cap, self.pipeline, tail, window)


if __name__ == "__main__":
    unittest.main()
