import unittest
from importlib.util import find_spec

from src.build_dataset import ML_FEATURES, ml_features


HAS_DEPS = all(find_spec(name) for name in ("numpy", "pandas", "sklearn"))
if HAS_DEPS:
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.tree import DecisionTreeClassifier

    from src.preprocessing import CachePreprocessor, NUMERIC


@unittest.skipUnless(HAS_DEPS, "Install requirements-analysis.txt to test preprocessing")
class PreprocessingTests(unittest.TestCase):
    def setUp(self):
        histories = [[2], [1, 5], [1, 4, 7], [2, 4, 8], [1, 2, 7, 9]]
        self.raw = pd.DataFrame([ml_features(h, 10, 10, i % 2 == 0)
                                 for i, h in enumerate(histories)])
        self.raw["label"] = [0, 0, 1, 0, 1]
        self.raw["request_index"] = 11
        self.raw["object_id"] = range(len(histories))

    def test_logistic_training_moments_and_missing_values(self):
        x = CachePreprocessor("logistic").fit_transform(self.raw)
        self.assertEqual(tuple(x.columns), ML_FEATURES)
        for col in NUMERIC:
            minimum = 3 if col == "std_gap" else 1 if col in ("recency", "frequency") else 2
            valid = self.raw.frequency >= minimum
            self.assertAlmostEqual(x.loc[valid, col].mean(), 0)
            self.assertAlmostEqual(x.loc[valid, col].std(ddof=0), 1)
            self.assertTrue(x.loc[~valid, col].eq(0).all())
        self.assertLess(x.loc[2, "std_gap"], 0)
        self.assertEqual(x.is_singleton.tolist(), self.raw.is_singleton.tolist())
        self.assertEqual(x.seen_before_window.tolist(), self.raw.seen_before_window.tolist())

    def test_tree_preserves_real_zero(self):
        x = CachePreprocessor("tree").fit_transform(self.raw)
        self.assertEqual(tuple(x.columns), ML_FEATURES)
        self.assertEqual(x.std_gap.tolist()[:3], [-1, -1, 0])
        self.assertEqual(x.last_gap.tolist()[:3], [-1, 4, 3])
        np.testing.assert_allclose(x.iloc[2:], self.raw.loc[2:, list(ML_FEATURES)])

    def test_one_candidate_uses_the_same_training_scale(self):
        train = self.raw.iloc[:4]
        held = self.raw.iloc[[4]]
        p = CachePreprocessor("logistic", features=("frequency", "std_gap")).fit(train)
        a = p.transform(held)
        b = p.transform(self.raw).iloc[[4]]
        pd.testing.assert_frame_equal(a, b)
        freq = np.log1p(train.frequency)
        sd = np.sqrt(train.loc[train.frequency >= 3, "std_gap"])
        self.assertAlmostEqual(a.frequency.item(), (np.log1p(4) - freq.mean()) / freq.std(ddof=0))
        self.assertAlmostEqual(a.std_gap.item(),
                               (np.sqrt(held.std_gap.item()) - sd.mean()) / sd.std(ddof=0))

    def test_synthetic_pipelines_ignore_metadata_and_label(self):
        for model, classifier in [("logistic", LogisticRegression()),
                                  ("tree", DecisionTreeClassifier(max_depth=2, random_state=0))]:
            p = make_pipeline(CachePreprocessor(model), classifier)
            p.fit(self.raw, self.raw.label)
            a = p.predict_proba(self.raw)
            b = p.predict_proba(self.raw[list(ML_FEATURES)])
            np.testing.assert_allclose(a, b)
            self.assertEqual(p[-1].n_features_in_, 8)
            with self.assertRaises(ValueError):
                CachePreprocessor(model, features=("label",)).fit(self.raw)
