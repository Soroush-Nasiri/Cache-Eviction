import unittest
from importlib.util import find_spec

from src.build_dataset import SELECTED_FEATURES, TAIL_SIZE, ml_features


HAS_DEPS = all(find_spec(name) for name in ("numpy", "pandas", "sklearn", "matplotlib"))
if HAS_DEPS:
    import numpy as np
    import pandas as pd

    from models.decision_tree.preprocessing import TreePreprocessor
    from models.logistic_regression.preprocessing import LogisticPreprocessor
    from src.analyze_features import within_decision
    from src.mutual_information import bits, extra_bits, group_codes


@unittest.skipUnless(HAS_DEPS, "Install requirements-analysis.txt to run these tests")
class SelectedFeaturesTests(unittest.TestCase):
    def setUp(self):
        histories = [[2], [1, 4], [2, 4, 6], [1, 2, 6], [1, 3, 5, 6]]
        self.raw = pd.DataFrame([ml_features(h, 7, 7, i % 2) for i, h in enumerate(histories)])
        self.raw["object_id"] = ["18446744073709551615", "2", "3", "4", "5"]
        self.raw["request_index"] = 8
        self.raw["label"] = [0, 0, 1, 0, 1]

    def test_exact_input_and_metadata_exclusion(self):
        self.assertEqual(SELECTED_FEATURES, ("frequency", "last_gap", "mean_gap",
                                             "std_gap", "seen_before_window"))
        for model in (LogisticPreprocessor(), TreePreprocessor()):
            out = model.fit_transform(self.raw)
            self.assertEqual(tuple(out.columns), SELECTED_FEATURES)
            self.assertEqual(tuple(model.get_feature_names_out()), SELECTED_FEATURES)
            self.assertTrue(np.isfinite(out).all().all())
            only = self.raw[list(reversed(SELECTED_FEATURES))]
            pd.testing.assert_frame_equal(out, model.transform(only))

    def test_valid_zero_and_missing_dispersion(self):
        tree = TreePreprocessor().fit_transform(self.raw)
        self.assertEqual(tree["std_gap"].iloc[:3].tolist(), [-1, -1, 0])
        self.assertEqual(tree["last_gap"].iloc[:2].tolist(), [-1, 3])
        self.assertEqual(tree["mean_gap"].iloc[:2].tolist(), [-1, 3])
        prep = LogisticPreprocessor()
        lr = prep.fit_transform(self.raw)
        self.assertEqual(lr["std_gap"].iloc[:2].tolist(), [0, 0])
        self.assertLess(lr["std_gap"].iloc[2], 0)
        self.assertAlmostEqual(prep.scaler_.mean_[3], np.sqrt(self.raw.std_gap.iloc[2:]).mean())

    def test_replay_does_not_change_fitted_parameters(self):
        prep = LogisticPreprocessor().fit(self.raw)
        before = prep.transform(self.raw)
        prep.transform(self.raw.assign(frequency=1000, last_gap=9999))
        pd.testing.assert_frame_equal(before, prep.transform(self.raw))

    def test_pair_counts_exclude_other_misses_and_missing_observations(self):
        # A returning item in the first decision has 15 peers. The second has no positives.
        rows = 2 * TAIL_SIZE
        frame = pd.DataFrame({"label": [1] + [0] * (rows - 1),
                              "frequency": [3, 3, 4] + [1] * (rows - 3),
                              "last_gap": [5, 3, 7] + [np.nan] * (rows - 3)})
        pairs = within_decision(frame).set_index("feature")
        self.assertEqual(pairs.loc["frequency", "total_pairs"], 15)
        self.assertEqual(pairs.loc["last_gap", "observed_pairs"], 2)
        self.assertEqual(pairs.loc["last_gap", "higher_pct"], 50)
        self.assertAlmostEqual(pairs.loc["frequency", "equal_pct"], 100 / 15)
        self.assertTrue(within_decision(frame.assign(label=0)).higher_pct.isna().all())

    def test_information_and_availability(self):
        y = np.array([0, 0, 1, 1])
        independent = np.array([0, 1, 0, 1])
        self.assertAlmostEqual(bits(y, y), 1)
        self.assertAlmostEqual(bits(independent, y), 0)
        self.assertAlmostEqual(extra_bits(y, y, y), 0)
        codes = group_codes(pd.Series([np.nan, np.nan, 0., 1.], name="std_gap"), 2)
        np.testing.assert_array_equal(codes != 0, y)
        self.assertAlmostEqual(bits(codes, y), 1)
