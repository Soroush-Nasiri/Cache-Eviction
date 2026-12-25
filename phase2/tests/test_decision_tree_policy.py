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


if __name__ == "__main__":
    unittest.main()
