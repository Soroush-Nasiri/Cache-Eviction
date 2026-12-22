# Cache eviction simulator (LRU, LFU)

Proposal section 5 and Phase 2 sections 4–5. The simulator requires Python 3.8+
and the standard library. Run from `phase2/models/lru_lfu/` after downloading
the sample to `phase1/` as described in the [data instructions](../../../phase1/README.md).

    python3 -m unittest -v
    python3 simulate.py ../../../phase1/twitter_cluster52.csv

The input is `twitter_cluster52.csv`, the Cluster 52 sample from the libCacheSim
repository (columns: time, object, size, next_access_vtime). `.gz` also works.
The default split uses the sample's known length of 1,000,000 requests.
For other traces, pass the full number of data rows with `--total-requests N`,
excluding headers and comments. The simulator uses this count to set the
boundaries before loading any rows. Validation stops after 800,000 requests
on the sample and reports distinct IDs only for that prefix. The JSON field
`total_requests` records the declared length. A short prefix raises an error.

We use a chronological 60/20/20 split. Policies start empty, warm up on the
first 60% and are measured on the next 20% (validation). The final 20% is held
out for Phase 3 (`--split test`). Capacities are 512, 1024 and 2048 objects.
Each object takes one slot. LFU counts requests since an object entered the
cache and breaks ties by least recent use. Time is the median of 5 runs. Memory
is the peak allocated by the policy, measured in a separate pass.

Output is printed and saved to `results.json`, including miss rates for ten
consecutive blocks of the measured part.

## Validation summary

At 1,024 slots the measured miss rates were 35.845% for LRU and 48.9515%
for LFU. [The original run](results.json) also records timing and memory
on the team's machine. Compare timing across policies on the same machine.

![Miss rates at three capacities and across ten validation blocks](validation.png)

From `phase2/`, use `python3 -m models.lru_lfu.plot_results` to redraw the PNG
with Matplotlib from the saved measurements. Replaying the simulator replaces
`results.json` unless you pass a different `--out` path.
