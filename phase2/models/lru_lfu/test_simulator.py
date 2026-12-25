import gzip
import io
import json
import os
import random
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

if __package__:
    from .policies import LFU, LRU
    from .simulate import load_trace, main, replay, split_bounds
else:
    from policies import LFU, LRU
    from simulate import load_trace, main, replay, split_bounds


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

    def test_bad_first_request_is_not_a_header(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.csv"
            for header in ("", "# time, object, size, next_access_vtime\n",
                           "time, object, size, next\n"):
                with self.subTest(header=header):
                    path.write_text(header + "0, bad, 20, -1\n1, 7, 10, -1\n")
                    line = 2 if header else 1
                    with self.assertRaisesRegex(SystemExit, f"bad row at line {line}"):
                        load_trace(path)

    def run_cli(self, path, split):
        out = path.with_name("output.json")
        argv = ["simulate.py", str(path), "--total-requests", "10",
                "--split", split, "--capacities", "2", "--repeats", "1",
                "--out", str(out)]
        stdout = io.StringIO()
        with patch("sys.argv", argv), redirect_stdout(stdout):
            main()
        return stdout.getvalue(), json.loads(out.read_text())

    def test_validation_stops_before_test_and_counts_only_loaded_ids(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.csv"
            prefix = "# time, object, size, next_access_vtime\n" + "".join(
                f"{i}, {obj}, 1, -1\n" for i, obj in enumerate([1, 1, 1, 2, 2, 3, 1, 2])
            )
            path.write_text(prefix + "8, 9, 0, -1\n9, 10, 1, -1\n")
            stdout, result = self.run_cli(path, "validation")
            self.assertIn("distinct=3", stdout)
            self.assertEqual((result["total_requests"], result["warmup"]), (10, 6))
            self.assertEqual([r["requests"] for r in result["results"]], [2, 2])
            self.assertEqual([r["misses"] for r in result["results"]], [2, 1])
            with self.assertRaisesRegex(SystemExit, "non-positive size at line 10"):
                self.run_cli(path, "test")
            path.write_text(prefix + "8, 9, 1, -1\n9, 10, 1, -1\n")
            stdout, result = self.run_cli(path, "test")
            self.assertIn("distinct=5", stdout)
            self.assertEqual(result["warmup"], 8)
            self.assertEqual([r["requests"] for r in result["results"]], [2, 2])

    def test_short_prefix_fails_instead_of_changing_the_split(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.csv"
            path.write_text("0, 7, 10, -1\n" * 7)
            with self.assertRaisesRegex(SystemExit, "expected 8 requests"):
                self.run_cli(path, "validation")


if __name__ == "__main__":
    unittest.main()
