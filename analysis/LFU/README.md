# Cache eviction simulator (LRU, LFU)

Python 3.8+, standard library only.

    python3 -m unittest -v
    python3 simulate.py ../../twitter_cluster52.csv

Data: `twitter_cluster52.csv`, the Cluster 52 sample from the libCacheSim
repository (columns: time, object, size, next_access_vtime). `.gz` also works.
Run the commands from `analysis/LFU` after downloading the sample to the
repository root as described in the [project README](../../README.md).

The default split uses the sample's known length of 1,000,000 requests.
For other traces, pass the full number of data rows with `--total-requests N`,
excluding headers and comments. The simulator uses this count to set the
boundaries before loading any rows. Validation stops after 800,000 requests
on the sample and reports distinct IDs only for that prefix. The JSON field
`total_requests` records the declared length. A short prefix raises an error.

Protocol: chronological 60/20/20 split. Policies start empty, warm up on the
first 60% and are measured on the next 20% (validation). The final 20% is held
out for Phase 3 (`--split test`). Capacities are 512, 1024 and 2048 objects;
each object takes one slot. LFU counts requests since an object entered the
cache and breaks ties by least recent use. Time is the median of 5 runs; memory
is the peak allocated by the policy, measured in a separate pass.

Output is printed and saved to `results.json`, including miss rates for ten
consecutive blocks of the measured part.
