"""Integration regression for the real H=10,000 split threshold in PR 6."""

import unittest
from importlib.util import find_spec

from src.build_dataset import SELECTED_FEATURES, TRACE, examples, ml_features, read_train

HAS_DEPS = all(find_spec(name) for name in ("numpy", "pandas", "sklearn"))
if HAS_DEPS:
    import numpy as np
    import pandas as pd

    from models.decision_tree.policy import DecisionTreePolicy
    from models.decision_tree.train import fit


@unittest.skipUnless(HAS_DEPS and TRACE.exists(), "Requires the training trace and analysis packages")
class TreeBoundaryReplayTests(unittest.TestCase):
    def test_full_cache_victim_matches_pipeline(self):
        # Selected H=10,000 model, exactly as in the submitted replay.
        keys = read_train(TRACE)
        rows = (row for row, _ in examples(keys, 50_000, 10_000, ml=True))
        frame = pd.DataFrame.from_records(rows, columns=[*SELECTED_FEATURES, "label"])
        model = fit(frame, criterion="entropy", class_weight=None, max_depth=8, min_samples_leaf=64)
        policy = DecisionTreePolicy(1024, model, tail_size=16, window=50_000)

        # A and B have an older record. Their recent histories are set independently.
        stream = ["A", "B"] + ["X"] * 50_000
        for t in (2, 3, 4, 5, 17002, 17003):
            stream[t] = "A"
        for t in (18759, 25654):
            stream[t] = "B"
        for obj in range(14):
            for j in range(16):
                stream[38800 + 600 * j + 400 * (j % 2) + obj] = obj
        stream[-1007:] = range(100, 1107)
        for obj in stream:
            policy.access(obj)
        self.assertEqual(len(policy.cache), 1024)
        candidates = list(policy.cache)[:16]
        self.assertEqual(candidates[:2], ["A", "B"])

        raw = []
        for obj in candidates:
            positions = [t for t in range(2, len(stream)) if stream[t] == obj]
            raw.append(ml_features(positions, len(stream), 50_000, obj in stream[:2]))
        inputs = pd.DataFrame(raw)[list(SELECTED_FEATURES)]
        reference = model.predict_proba(inputs)[:, 1]
        actual = [policy._score(policy._features(key)) for key in candidates]
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)
        expected = candidates[int(np.argmin(reference))]
        self.assertEqual(expected, "A")
        policy.access("incoming")
        self.assertEqual(set(candidates).difference(policy.cache), {expected})
