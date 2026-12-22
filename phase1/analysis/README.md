# Twitter Cluster 52 initial analysis

## Reproduce the analysis

Download `twitter_cluster52.csv` and place it next to the `analysis` folder. The original anonymized trace is available under CC BY 4.0. [Download the CSV sample](https://raw.githubusercontent.com/cacheMon/libCacheSim/2ed586fdfa9dcc12f2617d92698ced6d51f95e2a/data/twitter_cluster52.csv) · [Twitter trace and license](https://github.com/twitter/cache-trace)

From inside `analysis`, run with Python 3.11 or newer. The script uses the standard library.

```sh
python3 analyze.py
```

The script writes `summary.json` (data checks, checksum, trace and LRU statistics), `label_balance.tsv` (candidate label counts), and the plot inputs `requests_per_second.tsv` and `reuse_gaps.tsv`.

## Method and results

The script replays requests in file order using an empty LRU cache with 1,024 object slots. At every 50th eviction, it records the 16 least recently used residents if the CSV contains the next 10,000 requests. A candidate is positive if it appears in the next 100, 1,000 or 10,000 requests for the corresponding window. Labels use requests observed in the CSV.

The sample contains 1,000,000 requests to 143,542 objects over about 8.5 minutes. LRU missed on 35.73% of requests. The analysis sampled 7,054 eviction decisions and 112,864 candidates. At the 1,000-request horizon, 4.79% of candidates were positive.

## Rebuild the figure

From the analysis folder, use TeX Live with PGFPlots and Poppler.

```sh
build_dir=$(mktemp -d)
pdflatex -halt-on-error -output-directory="$build_dir" workload.tex
pdftoppm -r 330 -singlefile -png "$build_dir/workload.pdf" workload
```
