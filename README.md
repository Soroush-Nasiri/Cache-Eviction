# Learning what to evict from a software cache

Can a cache reduce misses by predicting which of its 16 oldest objects will return soon?
We study this question on one million Twitter Cluster 52 requests. Each object occupies one slot.

**Current work** · [Five-feature results](phase2/results/five_features/) · [Logistic regression inputs](phase2/models/logistic_regression/) · [Decision tree inputs](phase2/models/decision_tree/) · [LRU and LFU validation](phase2/models/lru_lfu/)

The two classifiers now have separate preprocessing pipelines. Training and validation replay for the learned policies are pending. The [Phase 1 proposal](phase1/report/phase1-proposal.pdf) documents the original plan.

## Where each part of the proposal lives

| Proposal section | Implementation and evidence | Status |
| --- | --- | --- |
| 1 · Problem and motivation | [Phase 1 overview](phase1/) and [label balance at three horizons](phase1/analysis/label_balance.tsv) | Initial replay complete |
| 2 · Dataset and initial analysis | [Trace checks, workload and reuse](phase1/analysis/), [candidate builder](phase2/src/build_dataset.py) and [window comparison](phase2/results/window_sweep/) | Cluster 52 sample |
| 3 · Initial ML approaches and related work | [Report source](phase1/report/phase1-proposal.tex), [original pilot](phase2/results/pilot/), [eight-feature study](phase2/results/eight_features/), [selected five](phase2/results/five_features/) and [model folders](phase2/models/) | Inputs ready |
| 4 · Research question and proposed idea | [Proposal](phase1/report/phase1-proposal.pdf), section 4 | Weighted tree experiments planned for Phase 3 |
| 5 · Evaluation and experimental plan | [Split and sampling](phase2/), [LRU and LFU simulator](phase2/models/lru_lfu/) and [validation measurements](phase2/models/lru_lfu/results.json) | Classical baselines measured |
| 6 · Feasibility, risks and team plan | [Proposal](phase1/report/phase1-proposal.pdf), section 6 and [implementation checks](phase2/tests/) | See proposal for roles and risks |

![Frequency, gaps and earlier history compared with the reuse label](phase2/results/five_features/mutual_information.png)

## Reproduce the results

From the repository root, use Python 3.13 for the pinned analysis environment. Download the [libCacheSim sample](https://github.com/cacheMon/libCacheSim/blob/2ed586fdfa9dcc12f2617d92698ced6d51f95e2a/data/twitter_cluster52.csv) derived from [Twitter's cache trace, CC BY 4.0](https://github.com/twitter/cache-trace).

```sh
curl -fL -o phase1/twitter_cluster52.csv https://raw.githubusercontent.com/cacheMon/libCacheSim/2ed586fdfa9dcc12f2617d92698ced6d51f95e2a/data/twitter_cluster52.csv
python3 -m venv .venv
. .venv/bin/activate
cd phase2
python3 -m pip install -r requirements-analysis.txt
python3 -m src.reproduce
python3 -m unittest discover -s tests -v
(cd models/lru_lfu && python3 -m unittest -v)
```

The expected SHA-256 is `cf4d37d041569bb30c3bc32b7b54dd40b40438c53ee72e4919acf810063d189a`.
The raw trace and training tables stay local. The repository includes summary tables, plots and the scripts that produce them.

[Phase 1](phase1/) explains the original full-trace exploration. [Phase 2](phase2/) lists the individual commands. The reproduction command reads the training prefix for feature analysis and redraws the classical baseline plot from saved validation results. To time a new replay, follow the [simulator instructions](phase2/models/lru_lfu/).
