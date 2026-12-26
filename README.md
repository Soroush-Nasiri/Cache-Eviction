# Learning what to evict from a software cache

Can a cache reduce misses by predicting which of its 16 oldest objects will return soon?
We study this question on one million Twitter Cluster 52 requests. Each object occupies one slot.

**[All Phase 2 results](phase2/evaluation/results/)** · [Run the experiments](phase2/run_all.py) · [Error analysis](phase2/evaluation/) · [Data and features](phase2/results/)

We evaluated four policies on 200,000 validation requests. At 1,024 slots and H = 1,000 the equal-weight decision tree missed 35.1410% of requests, logistic regression 35.2055%, LRU 35.8450% and LFU 48.9515%. Both learned policies use the same five predictors and validation stream for tuning. The [Phase 1 proposal](phase1/report/phase1-proposal.pdf) documents the original plan.

## Where each part of the proposal lives

| Proposal section | Implementation and evidence | Status |
| --- | --- | --- |
| 1 · Problem and motivation | [Phase 1 overview](phase1/) and [label balance at three horizons](phase1/analysis/label_balance.tsv) | Initial replay complete |
| 2 · Dataset and initial analysis | [Trace checks, workload and reuse](phase1/analysis/), [candidate builder](phase2/src/build_dataset.py) and [window comparison](phase2/results/window_sweep/) | Cluster 52 sample |
| 3 · Initial ML approaches and related work | [Report source](phase1/report/phase1-proposal.tex), [original pilot](phase2/results/pilot/), [eight-feature study](phase2/results/eight_features/), [selected five](phase2/results/five_features/) and [model folders](phase2/models/) | Both classifiers trained |
| 4 · Research question and proposed idea | [Proposal](phase1/report/phase1-proposal.pdf), section 4 | Weighted tree experiments planned for Phase 3 |
| 5 · Evaluation and experimental plan | [Split and sampling](phase2/), [combined validation measurements](phase2/evaluation/results/) and [eviction errors](phase2/evaluation/) | Four policies measured |
| 6 · Feasibility, risks and team plan | [Proposal](phase1/report/phase1-proposal.pdf), section 6 and [implementation checks](phase2/tests/) | See proposal for roles and risks |

![Miss rates for all four policies at three cache sizes](phase2/evaluation/results/figures/miss_rate.png)

## Reproduce the results

From the repository root, use Python 3.13 for the pinned analysis environment. Download the [libCacheSim sample](https://github.com/cacheMon/libCacheSim/blob/2ed586fdfa9dcc12f2617d92698ced6d51f95e2a/data/twitter_cluster52.csv) derived from [Twitter's cache trace, CC BY 4.0](https://github.com/twitter/cache-trace).

```sh
curl -fL -o phase1/twitter_cluster52.csv https://raw.githubusercontent.com/cacheMon/libCacheSim/2ed586fdfa9dcc12f2617d92698ced6d51f95e2a/data/twitter_cluster52.csv
python3 -m venv .venv
. .venv/bin/activate
cd phase2
python3 -m pip install -r requirements-analysis.txt
python3 run_all.py --jobs 3
python3 -m unittest discover -s tests -v
python3 -m unittest models.lru_lfu.test_simulator -v
```

The expected SHA-256 is `cf4d37d041569bb30c3bc32b7b54dd40b40438c53ee72e4919acf810063d189a`.
The trace, candidate tables, fitted pipelines and individual predictions stay local. The repository includes summary tables, plots and the scripts that produce them.

The [Phase 2 runner](phase2/run_all.py) rebuilds the training analyses, tunes both learned models, benchmarks all four policies and generates the [combined results](phase2/evaluation/results/). The three workers tune different horizons. Runtime and memory measurements always run sequentially. Omit `--jobs 3` for the single-worker version.

To refresh just the comparison from committed measurements, use `python3 phase2/run_all.py --summary-only` from the repository root with the dependencies installed. This path requires no trace. [Phase 1](phase1/) covers the original exploration and [Phase 2](phase2/) documents individual steps.
