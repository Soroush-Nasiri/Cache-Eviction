"""Analyze the selected five features or reproduce the initial eight-feature study."""

import argparse

import numpy as np
import pandas as pd

from .build_dataset import (ML_COLUMNS, SELECTED_COLUMNS, ROOT, TAIL_SIZE, TRAIN_SIZE,
                            WINDOW, HORIZON, analysis_folder)


GAP_COLUMNS = ["last_gap", "mean_gap", "normalized_recency"]
FREQ_EDGES = [-1, 0, 1, 2, 3, 4, 9, 19, 49, np.inf]
FREQ_LABELS = ["0", "1", "2", "3", "4", "5-9", "10-19", "20-49", "50+"]


def observed_values(encoded):
    """Mask undefined gaps by frequency. Genuine zero dispersion is valid."""
    data = encoded.copy()
    for column in GAP_COLUMNS:
        if column in data:
            data.loc[data.frequency < 2, column] = np.nan
    if "std_gap" in data:
        data.loc[data.frequency < 3, "std_gap"] = np.nan
    return data


def frequency_groups(freq):
    return pd.cut(freq, bins=FREQ_EDGES, labels=FREQ_LABELS)


def return_rates(data):
    """Keep ties together and report the actual range of each group."""
    records = []
    for name in data.columns.drop("label"):
        x = data[name].dropna()
        if name == "frequency":
            group = frequency_groups(x)
        elif name in ("seen_before_window", "is_singleton"):
            group = x
        else:
            group = pd.qcut(x, 5, labels=False, duplicates="drop")
            group = "Q" + (group + 1).astype(str)
        for key, values in x.groupby(group, observed=True):
            y = data.loc[values.index, "label"]
            records.append({
                "feature": name, "group": str(key),
                "minimum": values.min(), "maximum": values.max(),
                "rows": len(y), "positives": y.sum(), "return_pct": 100 * y.mean(),
            })
    return pd.DataFrame(records)


def load_training_table(window=WINDOW, horizon=HORIZON, *, full=False):
    stem = f"w{window}_h{horizon}"
    schema = ML_COLUMNS if full else SELECTED_COLUMNS
    table = ROOT / "data" / f"train_{'ml' if full else 'five'}_{stem}.csv"
    out = analysis_folder(window, horizon, full=full)
    frame = pd.read_csv(table, dtype={"object_id": "string"})
    if (tuple(frame.columns) != schema or frame.empty or frame.isna().any().any()
            or not frame.request_index.is_monotonic_increasing
            or not frame.label.isin([0, 1]).all()
            or not frame.request_index.between(window + 1, TRAIN_SIZE - horizon).all()
            or frame.duplicated(["request_index", "object_id"]).any()
            or not frame.groupby("request_index").size().eq(TAIL_SIZE).all()):
        raise ValueError(f"Unexpected ML schema, decision groups or training bounds in {table}")
    out.mkdir(exist_ok=True, parents=True)
    return frame, out


def within_decision(data):
    """Compare every returning candidate with each non-returning peer at the same miss."""
    labels = data.label.to_numpy().reshape(-1, TAIL_SIZE)
    mixed = (labels.sum(axis=1) > 0) & (labels.sum(axis=1) < TAIL_SIZE)
    pairs = (labels[:, :, None] == 1) & (labels[:, None, :] == 0)
    records = []
    for key in data.columns.drop("label"):
        x = data[key].to_numpy(dtype=float).reshape(labels.shape)
        delta = (x[:, :, None] - x[:, None, :])[pairs]
        valid = delta[np.isfinite(delta)]
        records.append(dict(feature=key, mixed_decisions=mixed.sum(), total_pairs=len(delta),
                            observed_pairs=len(valid),
                            coverage_pct=100 * len(valid) / len(delta) if len(delta) else np.nan,
                            higher_pct=100 * (valid > 0).mean() if len(valid) else np.nan,
                            equal_pct=100 * (valid == 0).mean() if len(valid) else np.nan,
                            lower_pct=100 * (valid < 0).mean() if len(valid) else np.nan))
    return pd.DataFrame(records)


def analyze(window=WINDOW, horizon=HORIZON, *, full=False):
    from .plot_features import plot_correlations, plot_rates, plot_pairs, plot_history

    frame, out = load_training_table(window, horizon, full=full)

    def save(name, table, index=True):
        table.to_csv(out / f"{name}.csv", index=index, float_format="%.10g")

    encoded = frame.drop(columns=["request_index", "object_id"])
    data = observed_values(encoded)
    stats = data.describe().T
    stats["available_pct"] = 100 * stats["count"] / len(data)
    stats["median_label_0"] = data[data.label == 0].median()
    stats["median_label_1"] = data[data.label == 1].median()
    save("descriptive", stats)

    valid = data.notna().astype("int64")
    save("pairwise_counts", valid.T @ valid)
    label = pd.DataFrame(index=pd.Index(encoded.columns.drop("label"), name="feature"))
    label["available"] = data.count()
    label["positives"] = data[data.label == 1].count()
    observed_corr = {}
    for method in ("pearson", "spearman"):
        for suffix, values in [("", data), ("_encoded", encoded)]:
            matrix = values.corr(method=method)
            save(method + suffix, matrix)
            label[method + suffix] = matrix["label"]
            if not suffix:
                observed_corr[method] = matrix
    save("label_associations", label)

    rates = return_rates(data)
    save("return_rates", rates, index=False)
    by_history = data.groupby([frequency_groups(data.frequency), "seen_before_window"],
                              observed=True).label.agg(rows="size", positives="sum")
    by_history["return_pct"] = 100 * by_history.positives / by_history.rows
    save("frequency_by_history", by_history)

    # Keep whole decisions together, including all 16 candidates for each miss.
    edges = np.linspace(window, TRAIN_SIZE - horizon, 6, dtype=int)
    blocks = []
    for start, end in zip(edges, edges[1:]):
        part = data[frame.request_index.between(start + 1, end)]
        rho = part.corr("spearman")["label"].drop("label")
        blocks.append({"first_request": start + 1, "last_request": end,
                       "rows": len(part), "positives": part.label.sum(), **rho})
    save("spearman_by_time", pd.DataFrame(blocks), index=False)

    plot_correlations(observed_corr["pearson"], observed_corr["spearman"], label, out,
                      window, horizon)
    plot_rates(rates, out, window, horizon)
    if not full:
        plot_history(by_history.reset_index(), pd.DataFrame(blocks), out)
        comparison = within_decision(data)
        save("within_decision", comparison, index=False)
        plot_pairs(comparison, out, horizon)
    print(f"{len(frame):,} training rows, {frame.label.sum():,} positives")
    print(label.round(4).to_string())
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", "-W", type=int, default=WINDOW)
    parser.add_argument("--horizon", "-H", type=int, default=HORIZON)
    parser.add_argument("--full", action="store_true", help="Run the prior eight-feature analysis")
    args = parser.parse_args()
    analyze(args.window, args.horizon, full=args.full)
