# Four-feature pilot · Proposal sections 2 and 3

This pilot follows the original feature definitions. The [window comparison](../window_sweep/) and [selected five features](../five_features/) extend it.


Run from `phase2/` with Python 3.11+ and the standard library. The default input
is `../phase1/twitter_cluster52.csv`. See the [Phase 1 data instructions](../../../phase1/README.md)
for the sample version, or supply the same file with `--trace PATH`.

```sh
python3 src/build_dataset.py -W 10000 -H 1000
python3 -m unittest discover -s tests -v
```

The run is deterministic. Each window and horizon pair gets its own CSV in
`data/` and a [summary](profile_w10000_h1000.json) in `results/pilot/`. Repeating a pair replaces those two files.

## Sampling and labels

Replay in file order with a 1,024-object LRU cache, initially empty. At every
50th eviction, record the 16 least recently used residents before removal,
oldest first. The first W requests warm up the cache and count toward the
eviction schedule. Retain a decision only if it has W prior requests and H
future requests inside training. Each request counts once regardless of size
or timestamp.

For a miss at request t, the feature window spans requests t−W through t−1.
The binary label is 1 if the candidate occurs at least once from t+1 through
t+H. The incoming request at t belongs to neither window. The file's
`next_access_vtime` is ignored. Future requests never change LRU decisions.

| CSV field | Meaning |
| --- | --- |
| `request_index` | One-based trace index. Keep the 16 rows of each decision together. |
| `object_id` | Exact object identifier. Read as a string or unsigned 64-bit integer. |
| `recency_w` | Requests since last use, capped at W+1 if absent from the window. |
| `frequency_w` | Number of occurrences in the past W requests. |
| `last_gap_w` | Difference between the last two positions in the window. Blank if fewer than two. |
| `is_singleton_w` | 1 when frequency in the window equals one. |
| `label` | Observed return within the next H requests. |

Use only the four fields ending in `_w` as candidate predictors. The first
two fields are metadata. Keep rows with a missing gap. One possible encoding
for training is 0, since a real gap is always positive. The singleton flag is
derived from frequency, so its incremental value can be tested separately.

## Pilot observations

With W = 10,000 and H = 1,000, the CSV contains 4,188 decisions, 67,008
candidate rows and 3,176 positive labels. Counts differ from the Phase 1
multi-horizon analysis because this run requires a full history and reserves
only H future requests at the end of the training prefix.

The JSON groups beginning with `frequency_` partition the rows. The remaining
groups overlap. The two `one_in_window_` groups split the singletons by
whether the object was also observed before the window. This comparison uses
an additional set of older IDs for diagnostics only. No such flag goes into
the training CSV. “First ever” means first observed since the trace began.

Only 14,090 rows have at least two complete gaps. They contain 1,854 of the
3,176 positives.
