import unittest

from src.build_dataset import FEATURES, ML_COLUMNS, ML_FEATURES, examples, ml_features


def replay(keys, window=4, horizon=2, every=1):
    return list(examples(keys, window, horizon, capacity=3, tail_size=3,
                         sample_every=every))


class DatasetTests(unittest.TestCase):
    def test_ml_features_from_three_gaps(self):
        x = ml_features([10, 30, 70, 80], 100, 100, False)
        self.assertEqual(tuple(x), ML_FEATURES)
        self.assertEqual((x["recency"], x["frequency"], x["last_gap"]), (20, 4, 10))
        self.assertAlmostEqual(x["mean_gap"], 70 / 3)
        self.assertAlmostEqual(x["std_gap"], (1400 / 9) ** 0.5)
        self.assertAlmostEqual(x["normalized_recency"], 6 / 7)

    def test_ml_missing_gaps_and_regular_history(self):
        for positions in ([], [7]):
            x = ml_features(positions, 8, 8, True)
            self.assertEqual(x["is_singleton"], int(len(positions) == 1))
            for name in ("last_gap", "mean_gap", "std_gap", "normalized_recency"):
                self.assertEqual(x[name], 0)
        for positions in ([2, 4], [2, 4, 6]):
            x = ml_features(positions, 8, 8, False)
            self.assertEqual(x["mean_gap"], 2)
            self.assertEqual(x["std_gap"], 0)
            self.assertEqual(x["frequency"], len(positions))

    def test_ml_past_boundary_and_future_isolation(self):
        def candidate(future):
            replay = examples([1, 2, 1, 3, 4, *future], 3, 2, capacity=3,
                              tail_size=3, sample_every=1, ml=True)
            return {r["object_id"]: r for r, _ in replay}
        a = candidate([2, 1])
        b = candidate([2, 5])
        self.assertEqual(tuple(a[1]), ML_COLUMNS)
        self.assertEqual(a[1]["seen_before_window"], 1)
        self.assertEqual(a[2]["seen_before_window"], 0)
        self.assertEqual(a[1]["frequency"], 1)
        self.assertEqual(a[1]["last_gap"], 0)
        self.assertEqual(a[1]["label"], 1)
        self.assertEqual(b[1]["label"], 0)
        self.assertEqual({**a[1], "label": 0}, b[1])

    def test_boundaries_and_lru_order(self):
        # 4 causes the miss. The next two requests include 1 exactly at H.
        rows = replay([1, 2, 1, 3, 4, 2, 1])
        self.assertEqual([r["object_id"] for r, _ in rows], [2, 1, 3])
        self.assertEqual([r["label"] for r, _ in rows], [1, 1, 0])
        self.assertEqual([r["request_index"] for r, _ in rows], [5, 5, 5])
        self.assertEqual([r["recency_w"] for r, _ in rows], [3, 2, 1])
        self.assertEqual([r["frequency_w"] for r, _ in rows], [1, 2, 1])
        self.assertEqual([r["last_gap_w"] for r, _ in rows], [None, 2, None])

    def test_earlier_history_is_diagnostic_only(self):
        a = replay([1, 2, 1, 3, 4, 2, 1], window=3)
        b = replay([2, 2, 1, 3, 4, 2, 1], window=3)
        self.assertEqual([r for r, _ in a], [r for r, _ in b])
        self.assertTrue(a[1][1])
        self.assertFalse(b[1][1])
        self.assertEqual(a[1][0]["is_singleton_w"], 1)
        self.assertIsNone(a[1][0]["last_gap_w"])

    def test_future_changes_only_the_label(self):
        a = replay([1, 2, 1, 3, 4, 2, 1])
        b = replay([1, 2, 1, 3, 4, 2, 5, 1])
        for (left, _), (right, _) in zip(a, b[:3], strict=True):
            for key in ("object_id", "request_index", *FEATURES):
                self.assertEqual(left[key], right[key])
        self.assertEqual(a[1][0]["label"], 1)
        self.assertEqual(b[1][0]["label"], 0)

    def test_history_survives_eviction(self):
        rows = replay([1, 2, 3, 4, 1, 5, 6, 7], window=5)
        row = next(r for r, _ in rows if r["object_id"] == 1)
        self.assertEqual(row["last_gap_w"], 4)

    def test_no_recent_access_and_no_partial_windows(self):
        rows = replay([1, 2, 3, 3, 3, 4, 5, 6], window=2)
        self.assertEqual(len(rows), 3)
        first, older = rows[0]
        self.assertTrue(older)
        self.assertEqual(first["recency_w"], 3)
        self.assertEqual(first["frequency_w"], 0)
        self.assertEqual(first["is_singleton_w"], 0)
        self.assertIsNone(first["last_gap_w"])
        self.assertEqual(replay([1, 2, 3, 4, 5, 6]), [])

    def test_sampling_counts_evictions_including_warmup(self):
        rows = replay([1, 2, 3, 4, 4, 5, 6, 7], every=2)
        self.assertEqual([r["request_index"] for r, _ in rows], [6, 6, 6])


if __name__ == "__main__":
    unittest.main()
