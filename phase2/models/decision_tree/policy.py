"""Decision-tree eviction policy, same access() interface as LRU and LFU."""

from collections import OrderedDict, deque
from math import sqrt

import numpy as np

from src.build_dataset import SELECTED_FEATURES, TAIL_SIZE, WINDOW


class DecisionTreePolicy:
    name = "Tree"

    def __init__(self, capacity, pipeline, tail_size=TAIL_SIZE, window=WINDOW):
        if min(capacity, tail_size, window) < 1:
            raise ValueError("capacity, tail_size and window must be positive")
        prep = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["classifier"]
        if tuple(prep.columns_) != SELECTED_FEATURES:
            raise ValueError("The policy expects the five team features")
        classes = clf.classes_.tolist()
        if 1 not in classes:
            raise ValueError("Classifier must include the positive class")
        tree = clf.tree_
        self.children_left = tree.children_left.tolist()
        self.children_right = tree.children_right.tolist()
        self.feature = tree.feature.tolist()
        self.threshold = tree.threshold.tolist()
        # Store only the positive probability needed at each leaf.
        self.probability = clf.tree_.value[:, 0, classes.index(1)].tolist()
        self.capacity, self.tail_size, self.window = capacity, tail_size, window
        self.cache = OrderedDict()  # oldest first
        self.recent = deque()       # last `window` requests
        self.history = {}           # obj -> [positions, sum squared gaps]
        self.older = set()          # objects seen before the window
        self.t = 0

    def _features(self, obj):
        record = self.history.get(obj)
        n = len(record[0]) if record else 0
        values = [float(n), -1.0, -1.0, -1.0, float(obj in self.older)]
        if n >= 2:
            positions = record[0]
            values[1] = positions[-1] - positions[-2]
            mean = (positions[-1] - positions[0]) / (n - 1)
            values[2] = mean
            if n >= 3:
                variance = max(record[1] / (n - 1) - mean * mean, 0.0)
                values[3] = sqrt(variance)
        return values

    def _score(self, features):
        # sklearn casts inputs to float32 but compares them to float64 thresholds.
        features = np.asarray(features, dtype=np.float32).tolist()
        node = 0
        while self.children_left[node] != self.children_right[node]:
            node = (self.children_left[node] if features[self.feature[node]] <= self.threshold[node]
                    else self.children_right[node])
        return self.probability[node]

    def access(self, obj):
        cache = self.cache
        hit = obj in cache
        if hit:
            cache.move_to_end(obj)
        elif len(cache) >= self.capacity:
            best = float("inf")
            for i, (candidate, score) in enumerate(cache.items()):
                if i == self.tail_size:
                    break
                # These five features change only on an access or window expiry
                # for this object. Updating a value preserves the LRU order.
                if score is None:
                    score = self._score(self._features(candidate))
                    cache[candidate] = score
                if score < best:  # oldest wins ties
                    victim, best = candidate, score
            del cache[victim]
        cache[obj] = None
        self._remember(obj)
        return hit

    def _remember(self, obj):
        if self.t >= self.window:
            expired = self.recent.popleft()
            self.older.add(expired)
            if expired in self.cache:
                self.cache[expired] = None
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
