"""Run Phase 2 from the Cluster 52 CSV through the validation comparisons."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys

from src.build_dataset import HORIZON, HORIZONS, ROOT, TRACE, WINDOW


def run(module, *args):
    command = [sys.executable, "-m", module, *map(str, args)]
    print("\n>>> " + " ".join(command[1:]), flush=True)
    subprocess.run(command, cwd=ROOT, check=True, env={**os.environ, "MPLBACKEND": "Agg"})


def tune(h):
    settings = ("-W", WINDOW, "-H", h)
    if h != HORIZON:  # src.reproduce builds the primary tables
        run("src.build_dataset", "--ml", *settings)
    for model in ("logistic_regression", "decision_tree"):
        run(f"models.{model}.train", *settings)
        for stage in ("grid", "tail"):
            run(f"models.{model}.tune", stage, *settings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, len(HORIZONS) + 1),
                        help="Parallel tuning horizons. Timed runs always execute sequentially.")
    parser.add_argument("--summary-only", action="store_true",
                        help="Rebuild the combined tables and charts from saved validation results")
    args = parser.parse_args()
    if not args.summary_only:
        if not TRACE.is_file():
            parser.error(f"Missing trace at {TRACE}. See the repository README for the download command.")
        run("models.lru_lfu.simulate", os.path.relpath(TRACE, ROOT), "--split", "validation",
            "--out", "models/lru_lfu/results.json")
        run("src.reproduce")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            list(pool.map(tune, HORIZONS))

        # Benchmark one process at a time, after every tuning job has finished.
        run("models.logistic_regression.tune", "final", "-H", HORIZON)
        for h in HORIZONS:
            run("models.decision_tree.tune", "final", "-H", h)
            run("models.decision_tree.inspect_tree", "-H", h)
        run("models.logistic_regression.plot_results")
        run("models.decision_tree.make_report", "--skip-docx")
        run("evaluation.error_analysis")

    run("evaluation.compare_baselines")
    print("\nResults:", ROOT / "evaluation/results/README.md")


if __name__ == "__main__":
    main()
