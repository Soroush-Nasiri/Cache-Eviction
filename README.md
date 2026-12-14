# Learning What to Evict from a Software Cache

Can recent requests help a cache decide which object to evict? This first phase replays one million requests from Twitter’s Cluster 52 and measures how often the least recently used objects return. The [project proposal](report/phase1-proposal.pdf) describes the planned comparison with logistic regression and decision trees.

A 1,024-object LRU cache missed on **35.73%** of requests. Across 7,054 sampled evictions, only **4.79%** of candidates returned within the next 1,000 requests, yet **54.42%** of those decisions included at least one such candidate. Predicting which object returns could change the eviction choice in those cases.

## Reproduce the analysis

From this project folder, download the trace sample and run the replay with Python 3.11 or newer. The script uses only the standard library.

```sh
curl -fL -o twitter_cluster52.csv https://raw.githubusercontent.com/cacheMon/libCacheSim/2ed586fdfa9dcc12f2617d92698ced6d51f95e2a/data/twitter_cluster52.csv
python3 analysis/analyze.py
```

The script writes [cache statistics](analysis/summary.json), [reuse counts by prediction window](analysis/label_balance.tsv), and two tables for the workload plot. [Analysis and plotting details](analysis/README.md) · [Original Twitter trace and attribution](https://github.com/twitter/cache-trace)
