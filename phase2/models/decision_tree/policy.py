"""Decision-tree eviction policy, same access() interface as LRU and LFU."""

from collections import OrderedDict, deque
from math import sqrt

from models.decision_tree.train import FEATURES
from src.build_dataset import TAIL_SIZE, WINDOW


class DecisionTreePolicy:
    name = "Tree"

    def __init__(self, capacity, pipeline, tail_size=TAIL_SIZE, window=WINDOW):
        prep = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["classifier"]
        if list(prep.columns_) != FEATURES:
            raise ValueError("The policy expects the five team features")
        classes = clf.classes_.tolist()
        if 1 not in classes:
            raise ValueError("Classifier must include the positive class")
        tree = clf.tree_
        self.class1_index = classes.index(1)
        self.children_left = tree.children_left
        self.children_right = tree.children_right
        self.feature = tree.feature
        self.threshold = tree.threshold
        self.value = tree.value[:, 0, :]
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
        node = 0
        while self.children_left[node] != self.children_right[node]:
            node = (self.children_left[node] if features[self.feature[node]] <= self.threshold[node]
                    else self.children_right[node])
        counts = self.value[node]
        total = counts.sum()
        return counts[self.class1_index] / total if total else 0.0

    def access(self, obj):
        cache = self.cache
        hit = obj in cache
        if hit:
            cache.move_to_end(obj)
        else:
            if len(cache) >= self.capacity:
                candidates = []
                scores = []
                for i, candidate in enumerate(cache):
                    if i == self.tail_size:
                        break
                    candidates.append(candidate)
                    scores.append(self._score(self._features(candidate)))
                victim = candidates[scores.index(min(scores))]  # first min keeps LRU tie-break
                del cache[victim]
            cache[obj] = None
        self._remember(obj)  # update history only after the decision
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
