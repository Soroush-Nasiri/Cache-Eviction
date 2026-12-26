"""Observe the trained policies without feeding future requests to either cache."""

import json
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import numpy as np
import pandas as pd

from models.decision_tree.policy import DecisionTreePolicy
from models.decision_tree.train import SEED, fit as tree_fit
from models.logistic_regression.policy import LogisticPolicy
from models.logistic_regression.train import fit as logistic_fit
from models.lru_lfu.policies import LRU
from models.lru_lfu.simulate import CAPACITIES
from models.validation import validation_stream
from src.analyze_features import load_training_table
from src.build_dataset import (CAPACITY, HORIZON, SELECTED_FEATURES, TAIL_SIZE, TRACE,
                               TRAIN_SIZE, WINDOW, ml_features)


ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "evaluation/results/tables"
FIGURES = ROOT / "evaluation/results/figures"
LR, DT = "Logistic regression", "Decision tree"
BLOCKS = 10


@dataclass
class Decision:
    offset: int
    candidates: tuple
    picks: dict
    features: tuple = ()


def load_models():
    data, _ = load_training_table(WINDOW, HORIZON)
    models, saved = {}, {}
    for name, folder, fit, params in [
        (LR, "logistic_regression", logistic_fit, ("C", "class_weight")),
        (DT, "decision_tree", tree_fit, ("criterion", "max_depth", "min_samples_leaf", "class_weight")),
    ]:
        path = ROOT / "models" / folder / "results" / f"h{HORIZON}" / "replay_results.json"
        config = json.loads(path.read_text())
        expected = dict(split="validation", window=WINDOW, horizon=HORIZON,
                        warmup=TRAIN_SIZE, tail_size=TAIL_SIZE)
        if name == DT:
            expected.update(random_state=SEED, class_weight=None)
        if any(config[key] != value for key, value in expected.items()):
            raise ValueError(f"Incompatible configuration in {path}")
        models[name] = fit(data, **{k: config[k] for k in params})
        saved[name] = {r["capacity"]: r for r in config["results"]}
    return models, saved


def choose(policy, candidates):
    """The tuple is oldest first, so min reproduces the deployed tie rule."""
    if isinstance(policy, LogisticPolicy):
        scores = [policy.score(k) for k in candidates]
    else:
        scores = [policy._score(policy._features(k)) for k in candidates]
    return scores.index(min(scores))


def observe(warm, measured, policies, horizon, tail_size):
    """Log actions and pre-access features. No labels are calculated in this pass."""
    reference = LRU(next(iter(policies.values())).capacity)
    for policy in [reference, *policies.values()]:
        for key in warm:
            policy.access(key)
        if len(policy.cache) != policy.capacity:
            raise ValueError("Warm-up must fill each cache")
    events = {name: [] for name in policies}
    shared = []
    misses = {name: np.zeros(len(measured), dtype=bool) for name in policies}
    for t, key in enumerate(measured):
        complete = t + horizon < len(measured)
        if complete and key not in reference.cache:
            residents = tuple(islice(reference.cache, tail_size))
            # Both histories cover every request, even when cache contents differ.
            picks = {name: choose(policy, residents) for name, policy in policies.items()}
            shared.append(Decision(t, residents, picks))
        reference.access(key)
        for name, policy in policies.items():
            track = complete and key not in policy.cache
            if track:
                candidates = tuple(islice(policy.cache, tail_size))
                pick = choose(policy, candidates)
                victim = candidates[pick]
                record = policy.history.get(victim)
                raw = ml_features(record[0] if record else (), policy.t, policy.window,
                                  victim in policy.older)
                # Copy the five values while the pre-decision history is still live.
                values = tuple(raw[f] for f in SELECTED_FEATURES)
                events[name].append(Decision(t, candidates, {name: pick}, values))
            misses[name][t] = not policy.access(key)
            if track and victim in policy.cache:
                raise RuntimeError(f"Recorded victim disagrees with {name} at offset {t}")
    return events, shared, misses


def label_events(events, measured, horizon, names):
    """Find strictly later returns in validation. H+1 denotes no observed return by H."""
    next_pos, rows = {}, []
    j = len(events) - 1
    for t in range(len(measured) - 1, -1, -1):
        if j >= 0 and events[j].offset == t:
            if t + horizon >= len(measured):
                raise ValueError("Incomplete future window")
            event = events[j]
            far = t + horizon + 1
            distances = [min(far, next_pos.get(k, far)) - t for k in event.candidates]
            row = dict(offset=t, returning=sum(d <= horizon for d in distances),
                       oldest_distance=distances[0])
            for name in names:
                row[name] = distances[event.picks[name]]
            if event.features:
                row.update(zip(SELECTED_FEATURES, event.features))
            rows.append(row)
            j -= 1
        next_pos[measured[t]] = t
    if j != -1:
        raise ValueError("Events must be unique and chronological")
    return pd.DataFrame.from_records(rows[::-1])


def block_rows(misses, capacity, saved):
    for name, mask in misses.items():
        expected = saved[name][capacity]
        chunks = np.split(mask, BLOCKS)
        if (len(mask) != expected["requests"] or mask.sum() != expected["misses"]
                or [float(c.mean()) for c in chunks] != expected["block_miss_rates"]):
            raise ValueError(f"Replay mismatch for {name} at {capacity} slots")
    for i, (a, b) in enumerate(zip(np.split(misses[LR], BLOCKS), np.split(misses[DT], BLOCKS))):
        start = TRAIN_SIZE + i * len(a)
        yield dict(capacity=capacity, block=i + 1, start_request=start + 1,
                   end_request=start + len(a), requests=len(a),
                   lr_misses=a.sum(), tree_misses=b.sum(),
                   lr_miss_rate=a.mean(), tree_miss_rate=b.mean(),
                   lr_only_misses=(a & ~b).sum(), tree_only_misses=(b & ~a).sum(),
                   tree_misses_saved=a.sum() - b.sum(),
                   tree_gain_pp=100 * (a.mean() - b.mean()))


def replay():
    models, saved = load_models()
    warm, measured = validation_stream(TRACE)
    blocks = []
    for capacity in CAPACITIES:
        policies = {LR: LogisticPolicy(capacity, models[LR]), DT: DecisionTreePolicy(capacity, models[DT])}
        if capacity == CAPACITY:
            logs, shared, misses = observe(warm, measured, policies, HORIZON, TAIL_SIZE)
            own = {k: label_events(log, measured, HORIZON, [k]) for k, log in logs.items()}
            paired = label_events(shared, measured, HORIZON, policies)
            del logs, shared
        else:
            misses = {}
            for name, policy in policies.items():
                for key in warm:
                    policy.access(key)
                misses[name] = np.fromiter((not policy.access(k) for k in measured), dtype=bool)
        blocks.extend(block_rows(misses, capacity, saved))
        print(f"Verified both policies at {capacity} slots", flush=True)
    return own, paired, pd.DataFrame(blocks)
