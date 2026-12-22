"""Eviction policies. Every object takes one slot, whatever its size.

access(obj) processes one request and returns True on a hit, False on a miss.
"""
from collections import OrderedDict


class LRU:
    name = "LRU"

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.cache = OrderedDict()          # oldest first

    def access(self, obj):
        if obj in self.cache:
            self.cache.move_to_end(obj)
            return True
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
        self.cache[obj] = None
        return False

    def __contains__(self, obj):
        return obj in self.cache


class LFU:
    """In-cache LFU with O(1) work per request.

    The count covers requests since the object last entered the cache and is
    dropped on eviction. Among equal counts, the least recently used goes first.
    """
    name = "LFU"

    def __init__(self, capacity):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.freq = {}                      # obj -> count
        self.buckets = {}                   # count -> OrderedDict, oldest first
        self.min_freq = 0

    def access(self, obj):
        count = self.freq.get(obj)
        if count is not None:
            bucket = self.buckets[count]
            del bucket[obj]
            if not bucket:
                del self.buckets[count]
                if self.min_freq == count:
                    self.min_freq = count + 1
            self.freq[obj] = count + 1
            self.buckets.setdefault(count + 1, OrderedDict())[obj] = None
            return True

        if len(self.freq) >= self.capacity:
            bucket = self.buckets[self.min_freq]
            victim, _ = bucket.popitem(last=False)
            del self.freq[victim]
            if not bucket:
                del self.buckets[self.min_freq]
        self.freq[obj] = 1
        self.buckets.setdefault(1, OrderedDict())[obj] = None
        self.min_freq = 1
        return False

    def __contains__(self, obj):
        return obj in self.freq


POLICIES = {"lru": LRU, "lfu": LFU}
