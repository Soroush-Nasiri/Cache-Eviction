# Cache policies

[Four-policy comparison](../evaluation/results/) · [Full experiment](../run_all.py) · [Error analysis](../evaluation/)

| Implementation | Decision on a full-cache miss | Measurements |
| --- | --- | --- |
| [LRU and LFU](lru_lfu/) | Evict the oldest resident or the least frequently accessed resident since admission, with LRU ties | [Classical replay](lru_lfu/results.json) |
| [Logistic regression](logistic_regression/) | Rank the 16 oldest residents by predicted log-odds of reuse | [Logistic replay](logistic_regression/results/h1000/replay_results.json) |
| [Decision tree](decision_tree/) | Rank the same number of residents by leaf probability under the equal-weight tree | [Tree replay](decision_tree/results/h1000/replay_results.json) |

The [shared validation module](validation.py) keeps decisions together, excludes labels crossing the internal holdout and stops replay at the end of validation. [Common preprocessing](common.py) identifies unavailable gaps. Each model controls its transformations. The [simulator](lru_lfu/simulate.py) supplies timing and block measurements to all policies.

The model folders retain their original per-run files so that individual commands can be rerun and checked. The [combined tables](../evaluation/results/tables/) use those measurements. The trace, row-level predictions, transformed inputs and serialized models stay local.
