import unittest
from importlib.util import find_spec


HAS_DEPS = all(find_spec(name) for name in ("numpy", "pandas", "sklearn"))
if HAS_DEPS:
    import pandas as pd

    from models.decision_tree.train import chronological_split


@unittest.skipUnless(HAS_DEPS, "Install requirements-analysis.txt to run split tests")
class DecisionTreeSplitTests(unittest.TestCase):
    def test_chronological_split_blocks_horizon_leakage(self):
        frame = pd.DataFrame({
            "request_index": sum(([t] * 16 for t in range(100, 200)), []),
            "label": [0] * (100 * 16),
        })
        train, val, train_decisions, val_decisions = chronological_split(frame, horizon=10)
        self.assertTrue(train.request_index.max() + 10 < val.request_index.min())
        self.assertTrue(set(train_decisions).isdisjoint(set(val_decisions)))
        self.assertEqual(len(train), len(train_decisions) * 16)
        self.assertEqual(len(val), len(val_decisions) * 16)


if __name__ == "__main__":
    unittest.main()
