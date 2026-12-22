import unittest

from src.build_dataset import examples
from src.window_sweep import histories, summarize


class WindowSweepTests(unittest.TestCase):
    def test_matched_histories_against_separate_replays(self):
        keys = [1, 2, 1, 3, 4, 2, 1, 3, 1, 4, 5, 6, 1, 6]
        settings = dict(capacity=3, tail_size=3, sample_every=1)
        windows = [2, 3, 4]
        samples = list(histories(keys, windows, 2, **settings))
        # At request 5, the second candidate is 1, last seen at requests 1 and 3.
        self.assertEqual(samples[1], ({2: 1, 3: 1, 4: 2}, 2, 1))
        for w in windows:
            replay = [(r["frequency_w"], r["label"])
                      for r, _ in examples(keys, w, 2, **settings) if r["request_index"] > 4]
            self.assertEqual([(counts[w], y) for counts, _, y in samples], replay)

    def test_zero_occurrences_and_singleton_transitions(self):
        samples = [
            ({2: 0, 4: 1}, 1, 0),  # No observation in the shorter window.
            ({2: 1, 4: 1}, 2, 0),
            ({2: 1, 4: 2}, 2, 1),
            ({2: 1, 4: 3}, 3, 0),
            ({2: 2, 4: 3}, 4, 1),
        ]
        overview, cohort = summarize(samples, [2, 4], 2, tail_size=5)
        self.assertEqual(overview[0]["singleton_pct"], 60)
        self.assertEqual(overview[0]["one_plus_gap_pct"], 20)
        self.assertEqual(overview[1]["two_plus_gaps_pct"], 40)
        self.assertEqual(overview[1]["singleton_in_all_observed_past_pct"], 20)
        self.assertIsNone(cohort[0]["return_pct_if_gained"])
        self.assertEqual(cohort[1]["base_singletons"], 3)
        self.assertEqual(cohort[1]["gained_gap"], 2)
        self.assertEqual(cohort[1]["gained_two_or_more"], 1)
        self.assertEqual(cohort[1]["return_pct_if_gained"], 50)
        self.assertEqual(cohort[1]["gap_coverage_of_positives_pct"], 100)


if __name__ == "__main__":
    unittest.main()
