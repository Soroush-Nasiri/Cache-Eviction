# Phase 2 · Baseline policies and training data

**[All validation results](evaluation/results/)** · **[Five-feature analysis](results/five_features/)** · **[Logistic regression](models/logistic_regression/)** · **[Decision tree](models/decision_tree/)** · **[LRU and LFU](models/lru_lfu/)**

We use the original Cluster 52 sample with a history of 50,000 requests and a prediction horizon of 1,000 requests. The shared table has 62,496 training candidates and five predictors. At 1,024 slots on 200,000 validation requests, the equal-weight tree recorded 70,282 misses (35.1410%) and logistic regression recorded 70,411 (35.2055%). Both policies used this stream for tuning.

## Map to the Phase 2 report

| Report section | Material available now | Related proposal section |
| --- | --- | --- |
| 2 · Problem and data | [Phase 1 context](../phase1/README.md), [four-feature pilot](results/pilot/), [window sweep](results/window_sweep/), [eight features](results/eight_features/), [selected five](results/five_features/) | 1–3 |
| 3 · Related work | The original literature discussion and references are in the Phase 1 proposal. The Phase 2 review remains to be written. | 3 |
| 4 · Baseline implementation | [Candidate extraction](src/build_dataset.py), [LRU and LFU](models/lru_lfu/), [logistic training and policy](models/logistic_regression/) and [decision tree training and policy](models/decision_tree/) | 3 |
| 5 · Evaluation | [Four-policy comparison](evaluation/results/), [timing and memory](evaluation/results/tables/baselines.csv), [horizons](evaluation/results/tables/horizons.csv) and [eviction errors](evaluation/) | 5 |
| 6–7 · Contributions and references | See the Phase 1 team plan and trace citation. Record actual Phase 2 contributions and references in the final report. | 3, 6 |

The weighted tree in proposal section 4 belongs to the later experiment. The current inputs do not include a training weight.

## Sampling and labels

Replay the stream in file order with an initially empty 1,024-object LRU cache. Each object takes one slot. On every 50th eviction, collect the 16 least recently used residents **before** removing the oldest. Warm-up evictions count toward the sampling interval. Keep only decisions with a complete history and label horizon inside training.

For a miss at position `t`, count requests from `t−W` to `t−1`. The older-history flag also tracks IDs seen before `t−W`. Set `label = 1` if the candidate appears at least once from `t+1` to `t+H`. The current miss lies outside both intervals. The loader ignores `next_access_vtime`. The future affects only the label.

| Requests, one-based | Purpose |
| --- | --- |
| 1–600,000 | Training examples, feature selection, statistics and preprocessing fits |
| 600,001–800,000 | Validation replay after warming each cache on training requests |
| 800,001–1,000,000 | Reserved for later evaluation in Phase 3 |

Phase 1 already summarized the full sample. Document this exposure when choosing the final evaluation stream. The Phase 2 feature builder reads only the training prefix. Keep all candidates of a decision together and preserve chronological order.

## Run from this directory

Use Python 3.13, place the [sample](../phase1/README.md) at `../phase1/twitter_cluster52.csv` and install the pinned packages with `python3 -m pip install -r requirements-analysis.txt`. Run the entire experiment with one command.

```sh
python3 run_all.py --jobs 3
```

The runner uses the current Python interpreter and resolves input and output paths from its own location. It always starts with the classical validation replay, then rebuilds training data, feature analyses, preprocessing, classifier diagnostics, tuning and candidate sweeps. It measures the selected policies, verifies eviction outcomes and rebuilds the [combined result tables and figures](evaluation/results/). The command regenerates experimental outputs in place. The optional Word export and the course report are separate.

- Omit `--jobs 3` to use one tuning worker. Jobs parallelize the three horizons only. The timing and memory stages run one at a time. Expect timing and allocation measurements to vary.
- `python3 run_all.py --summary-only` checks saved results and redraws the comparison without fitting models or opening the trace. It works on a fresh checkout with the dependencies installed.
- `python3 -m src.reproduce` remains available for training analyses and preprocessing only. It also redraws the classical chart using the existing simulator JSON.

## Project layout

| Location | Role |
| --- | --- |
| [run_all.py](run_all.py) | Entry point for the complete Phase 2 run |
| [src/](src/) and [results/](results/) | Training table construction, window sweep, feature statistics and plots |
| [models/](models/) | Shared validation code and separate policy implementations with their per-run measurements |
| [evaluation/](evaluation/) | Cross-policy comparisons, error analysis and plotting code |
| [evaluation/results/](evaluation/results/) | Main results page with [CSV tables](evaluation/results/tables/) and [PNG figures](evaluation/results/figures/) |
| [tests/](tests/) and [simulator tests](models/lru_lfu/test_simulator.py) | Data, model, simulation and reproducibility checks |

## Individual commands

| Task | Command | Output |
| --- | --- | --- |
| Original four-feature experiment | `python3 -m src.build_dataset -W 10000 -H 1000` | [Pilot profile](results/pilot/) |
| Compare 20 windows | `python3 -m src.window_sweep` then `python3 -m src.plot_window_sweep` | [Coverage study](results/window_sweep/) |
| Build matched five- and eight-feature tables | `python3 -m src.build_dataset --ml -W 50000 -H 1000` | `data/train_five_w50000_h1000.csv` and `data/train_ml_w50000_h1000.csv` |
| Analyze the five predictors | `python3 -m src.analyze_features` then `python3 -m src.mutual_information` | [CSVs, PNGs and interpretation](results/five_features/) |
| Revisit the eight-feature study | Add `--full` to both analysis commands, then run `python3 -m src.preprocessing` | [Earlier analysis](results/eight_features/) |
| Prepare logistic regression | `python3 -m models.logistic_regression.preprocessing` | [Training moments and skewness](models/logistic_regression/) |
| Check logistic classification within training | `python3 -m models.logistic_regression.train -H 1000` | [Internal holdout metrics](models/logistic_regression/results/h1000/metrics.csv) |
| Tune the cache policy | `python3 -m models.logistic_regression.tune grid -H 1000` | [Validation miss rates](models/logistic_regression/results/h1000/tuning.csv) |
| Measure the logistic policy | Run `python3 -m models.logistic_regression.tune tail` and then `python3 -m models.logistic_regression.tune final` | [Candidate sweep](models/logistic_regression/results/h1000/tail_size.csv) and [replay results](models/logistic_regression/results/h1000/replay_results.json) |
| Redraw the logistic figures | `python3 -m models.logistic_regression.plot_results` | [Validation](models/logistic_regression/results/validation.png) and [tuning](models/logistic_regression/results/tuning.png) |
| Prepare the decision tree | `python3 -m models.decision_tree.preprocessing` | [Counts of missing values and genuine zeros](models/decision_tree/) |
| Evaluate decision tree classifier | `python3 -m models.decision_tree.train -H 1000` | [Internal holdout metrics](models/decision_tree/results/h1000/metrics.csv) |
| Tune decision tree cache policy | `python3 -m models.decision_tree.tune grid -H 1000`, then `tail`, then `final` | `models/decision_tree/results/h1000/{tuning.csv,tail_size.csv,replay_results.json}` |
| Inspect feature usage in the fitted tree | `python3 -m models.decision_tree.inspect_tree -H 1000` | `models/decision_tree/results/h1000/{feature_usage.csv,feature_usage.json}` |
| Summarize all three tree horizons | `python3 -m models.decision_tree.make_report` | [Tables, plots and split checks](models/decision_tree/results/summary/) |
| Combine the four policies | `python3 run_all.py --summary-only` | [Results index, charts and tables](evaluation/results/) |
| Analyze eviction errors for both models | `python3 -m evaluation.error_analysis` | [Return distances, feature groups, stability and ranking](evaluation/) |
| Redraw the classical baseline plot | `python3 -m models.lru_lfu.plot_results` | [Validation figure](models/lru_lfu/validation.png) from the saved JSON |

Follow the [logistic](models/logistic_regression/#reproduce-the-saved-experiments) and [tree](models/decision_tree/#reproduce-the-saved-experiments) guides for all three horizons. Classifier diagnostics use an internal chronological holdout within the first 600,000 requests. Cache miss rates use the next 200,000 requests. The `final` command measures the chosen configuration on validation and never opens the test suffix.

Each preprocessor writes `data/train.csv` inside its own model folder. The raw and transformed tables stay local. Keep `object_id` as a string to preserve large identifiers. Use only `SELECTED_FEATURES` from [the schema](src/build_dataset.py) as model inputs. The two metadata columns identify candidates. The target is `label`.

## Checks and next experiment

```sh
python3 -m unittest discover -s tests -v
python3 -m unittest models.lru_lfu.test_simulator -v
```

Phase 3 can compare the proposed weighting scheme against the equal-weight decision tree. Keep the candidate tables, horizon, capacities, warm-up and tie rule fixed. The balanced-class grid rows are exploratory controls. Compare runtime and memory only under matching conditions.
