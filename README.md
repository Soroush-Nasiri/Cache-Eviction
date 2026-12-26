# Learning what to evict from a software cache

Can a cache reduce misses by predicting which of its 16 oldest objects will return soon?
We study this question on one million Twitter Cluster 52 requests. Each object occupies one slot.

**Current work** · [Five-feature results](phase2/results/five_features/) · [Logistic regression and validation](phase2/models/logistic_regression/) · [Decision tree validation](phase2/models/decision_tree/) · [LRU and LFU validation](phase2/models/lru_lfu/)

We evaluated four policies on 200,000 validation requests. At 1,024 slots and H = 1,000 the equal-weight decision tree missed 35.1410% of requests, logistic regression 35.2055%, LRU 35.8450% and LFU 48.9515%. Both learned policies use the same five predictors and validation stream for tuning. The [Phase 1 proposal](phase1/report/phase1-proposal.pdf) documents the original plan.

## Where each part of the proposal lives

| Proposal section | Implementation and evidence | Status |
| --- | --- | --- |
| 1 · Problem and motivation | [Phase 1 overview](phase1/) and [label balance at three horizons](phase1/analysis/label_balance.tsv) | Initial replay complete |
| 2 · Dataset and initial analysis | [Trace checks, workload and reuse](phase1/analysis/), [candidate builder](phase2/src/build_dataset.py) and [window comparison](phase2/results/window_sweep/) | Cluster 52 sample |
| 3 · Initial ML approaches and related work | [Report source](phase1/report/phase1-proposal.tex), [original pilot](phase2/results/pilot/), [eight-feature study](phase2/results/eight_features/), [selected five](phase2/results/five_features/) and [model folders](phase2/models/) | Both classifiers trained |
| 4 · Research question and proposed idea | [Proposal](phase1/report/phase1-proposal.pdf), section 4 | Weighted tree experiments planned for Phase 3 |
| 5 · Evaluation and experimental plan | [Split and sampling](phase2/), [LRU and LFU simulator](phase2/models/lru_lfu/), [logistic replay](phase2/models/logistic_regression/results/h1000/replay_results.json) and [tree validation](phase2/models/decision_tree/results/summary/final_report.md) | Four policies measured |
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
python3 -m unittest models.lru_lfu.test_simulator -v
```

The expected SHA-256 is `cf4d37d041569bb30c3bc32b7b54dd40b40438c53ee72e4919acf810063d189a`.
The trace, candidate tables, fitted pipelines and individual predictions stay local. The repository includes summary tables, plots and the scripts that produce them.

[Phase 1](phase1/) explains the original full-trace exploration. [Phase 2](phase2/) lists the individual commands. The reproduction command above rebuilds the training analyses, model inputs and classical baseline chart. For fitting, tuning and validation replay, see the [logistic regression](phase2/models/logistic_regression/#reproduce-the-saved-experiments) and [decision tree](phase2/models/decision_tree/#reproduce-the-saved-experiments) run guides. The [simulator instructions](phase2/models/lru_lfu/) cover fresh LRU and LFU measurements.
