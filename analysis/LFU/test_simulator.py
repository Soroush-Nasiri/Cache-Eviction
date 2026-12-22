import gzip
import os
import random
import tempfile
import unittest

from policies import LFU, LRU
from simulate import load_trace, replay, split_bounds


def brute_force(seq, capacity, lfu):
    """Slow, obvious version of each policy, used as an oracle."""
    cache, out = {}, []                      # obj -> (count, last used)
    for t, obj in enumerate(seq):
        hit = obj in cache
        out.append(hit)
        if not hit and len(cache) >= capacity:
            key = (lambda o: cache[o]) if lfu else (lambda o: cache[o][1])
            del cache[min(cache, key=key)]
        cache[obj] = (cache[obj][0] + 1 if hit else 1, t)
    return out


class Tests(unittest.TestCase):
    def run_seq(self, cls, seq, cap):
        p = cls(cap)
        return [p.access(x) for x in seq], p

    def test_hand_worked_difference(self):
        # A A B C A, 2 slots: C evicts B under LFU (A is frequent), A under LRU.
        hits, p = self.run_seq(LFU, "AABCA", 2)
        self.assertEqual(hits, [False, True, False, False, True])
        self.assertNotIn("B", p)
        hits, _ = self.run_seq(LRU, "AABCA", 2)
        self.assertEqual(hits, [False, True, False, False, False])

    def test_lfu_tie_evicts_least_recent(self):
        _, p = self.run_seq(LFU, "ABC", 2)
        self.assertNotIn("A", p)
        self.assertIn("B", p)

    def test_lfu_count_resets_after_eviction(self):
        _, p = self.run_seq(LFU, "AAABBCCCCD", 2)   # B out for C, A out for D
        self.assertNotIn("A", p)
        p.access("A")                               # D (count 1) leaves
        self.assertEqual(p.freq["A"], 1)

    def test_against_brute_force(self):
        rng = random.Random(0)
        for _ in range(500):
            seq = [int(rng.paretovariate(1)) % 30 for _ in range(300)]
            cap = rng.randint(1, 12)
            for cls in (LRU, LFU):
                self.assertEqual(self.run_seq(cls, seq, cap)[0],
                                 brute_force(seq, cap, cls is LFU))

    def test_warmup_not_counted(self):
        misses, sizes, _ = replay(LRU(2), [1, 2], [1, 2, 3], blocks=1)
        self.assertEqual((misses, sizes), ([1], [3]))

    def test_split(self):
        self.assertEqual(split_bounds(100, "validation"), (60, 80))
        self.assertEqual(split_bounds(100, "test"), (80, 100))

    def test_loader(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "t.csv.gz")
            with gzip.open(path, "wt") as f:
                f.write("# c\ntime, object, size, next\n0, 7, 10, 2\n0, 8, 5, -1\n")
            self.assertEqual(load_trace(path), [7, 8])


if __name__ == "__main__":
    unittest.main()
