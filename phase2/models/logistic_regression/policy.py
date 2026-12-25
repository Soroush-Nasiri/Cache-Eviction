"""Logistic regression eviction policy, same access() interface as LRU and LFU.

At each full-cache miss, score the 16 least recently used objects and evict the
one with the lowest score. Ties go to the least recently used candidate.
"""

from collections import OrderedDict, deque
from math import log1p, sqrt

from src.build_dataset import SELECTED_FEATURES, TAIL_SIZE, WINDOW


class LogisticPolicy:
    name = "LogReg"

    def __init__(self, capacity, pipeline, tail_size=TAIL_SIZE, window=WINDOW):
        if min(capacity, tail_size, window) < 1:
            raise ValueError("capacity, tail_size and window must be positive")
        prep = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["classifier"]
        if (tuple(prep.columns_) != SELECTED_FEATURES
                or tuple(prep.numeric_) != SELECTED_FEATURES[:4]):
            raise ValueError("The fast scorer expects the five team features")
        self.center = [float(v) for v in prep.scaler_.mean_]
        self.scale = [float(v) for v in prep.scaler_.scale_]
        self.coef = [float(v) for v in clf.coef_[0]]
        self.intercept = float(clf.intercept_[0])
        self.capacity, self.tail_size, self.window = capacity, tail_size, window
        self.cache = OrderedDict()  # oldest first
        self.recent = deque()       # the last `window` requests
        self.history = {}           # obj -> [positions, sum of squared gaps]
        self.older = set()          # objects seen before the window
        self.t = 0

    def score(self, obj):
        """Linear score (log-odds). Same transform as LogisticPreprocessor."""
        record = self.history.get(obj)
        n = len(record[0]) if record else 0
        c, s, w = self.center, self.scale, self.coef
        z = self.intercept + w[0] * (log1p(n) - c[0]) / s[0]
        if n >= 2:
            positions = record[0]
            last = positions[-1] - positions[-2]
            mean = (positions[-1] - positions[0]) / (n - 1)
            z += w[1] * (log1p(last) - c[1]) / s[1]
            z += w[2] * (log1p(mean) - c[2]) / s[2]
            if n >= 3:
                variance = max(record[1] / (n - 1) - mean * mean, 0.0)
                z += w[3] * (sqrt(sqrt(variance)) - c[3]) / s[3]
        if obj in self.older:
            z += w[4]
        return z

    def access(self, obj):
        cache = self.cache
        hit = obj in cache
        if hit:
            cache.move_to_end(obj)
        else:
            if len(cache) >= self.capacity:
                victim, best = None, float("inf")
                for i, candidate in enumerate(cache):
                    if i == self.tail_size:
                        break
                    z = self.score(candidate)
                    if z < best:  # strict: a tie keeps the older one
                        victim, best = candidate, z
                del cache[victim]
            cache[obj] = None
        self._remember(obj)  # only after the decision, so no leakage
        return hit

    def _remember(self, obj):
        if self.t >= self.window:
            expired = self.recent.popleft()
            self.older.add(expired)
            record = self.history[expired]
            positions = record[0]
            first = positions.popleft()
            if positions:
                record[1] -= (positions[0] - first) ** 2
            else:
                del self.history[expired]
        record = self.history.get(obj)
        if record is None:
            self.history[obj] = [deque([self.t]), 0]
        else:
            record[1] += (self.t - record[0][-1]) ** 2
            record[0].append(self.t)
        self.recent.append(obj)
        self.t += 1
