"""Compare empirical mutual information and correlations on training candidates."""

import argparse

import numpy as np
import pandas as pd

from .analyze_features import frequency_groups, load_training_table, observed_values
from .build_dataset import WINDOW, HORIZON, TAIL_SIZE
from .plot_features import plot_information


QUANTILES = 20


def bits(groups, y):
    """Plug-in I(group; binary label) in bits. Both inputs use zero-based integer codes."""
    counts = np.bincount(2 * groups + y, minlength=2 * (groups.max() + 1)).reshape(-1, 2)
    joint = counts / len(y)
    independent = np.outer(joint.sum(axis=1), joint.sum(axis=0))
    ok = joint > 0
    return float((joint[ok] * np.log2(joint[ok] / independent[ok])).sum())


def group_codes(x, q):
    """Bin observed values without using labels. Reserve code 0 for missing history."""
    observed = x.dropna()
    if x.name == "frequency":
        group = frequency_groups(observed)
    elif x.name in ("seen_before_window", "is_singleton") or observed.nunique() <= 1:
        group = observed
    else:
        group = pd.qcut(observed, q, labels=False, duplicates="drop")
    return pd.factorize(group.reindex(x.index), sort=True)[0] + 1


def extra_bits(group, given, y):
    """Empirical conditional MI using the same fixed bins for both features."""
    pair = given * (group.max() + 1) + group
    return bits(pair, y) - bits(given, y)


def analyze(encoded):
    data = observed_values(encoded)
    y = data.label.to_numpy(dtype=np.int64)
    entropy = bits(y, y)
    pearson = data.corr("pearson")["label"]
    spearman = data.corr("spearman")["label"]
    groups = {name: group_codes(data[name], QUANTILES) for name in data.columns.drop("label")}
    # Break local label alignment while keeping each 16-candidate group intact.
    # This is a noise reference, not a significance test.
    shifts = np.linspace(50, len(y) // TAIL_SIZE - 50, 200, dtype=int)
    records, sensitivity = [], []
    for name, codes in groups.items():
        present = codes != 0
        availability = bits(present.astype(int), y)
        measured = bits(codes[present], y[present])
        total = bits(codes, y)
        weighted = present.mean() * measured
        if not np.isclose(total, availability + weighted, atol=1e-12):
            raise ValueError(f"Invalid MI decomposition for {name}")

        # A true zero SD and an undefined SD can share a zero in the ML table.
        # Measure what the individual column alone can distinguish as well.
        standalone = codes.copy()
        if name == "std_gap":
            standalone[encoded[name].eq(0).to_numpy()] = 0
        null = [bits(codes, np.roll(y, shift * TAIL_SIZE)) for shift in shifts]
        records.append({
            "feature": name, "available": present.sum(),
            "pearson": pearson[name], "spearman": spearman[name],
            "observed_mi_bits": measured,
            "availability_bits": availability, "weighted_value_bits": weighted,
            "total_bits": total, "label_entropy_bits": entropy,
            "entropy_pct": 100 * total / entropy,
            "standalone_bits": bits(standalone, y),
            "given_frequency_group_bits": extra_bits(codes, groups["frequency"], y),
            "given_mean_gap_bits": extra_bits(codes, groups["mean_gap"], y),
            "shift_median_bits": np.median(null), "shift_p95_bits": np.quantile(null, .95),
        })
        for q in (5, 10, QUANTILES, 40):
            bins = group_codes(data[name], q)
            sensitivity.append({
                "feature": name, "target_quantiles": q,
                "observed_groups": len(np.unique(bins[present])),
                "observed_mi_bits": bits(bins[present], y[present]),
                "total_bits": bits(bins, y),
                "given_mean_gap_bits": extra_bits(bins, group_codes(data.mean_gap, q), y),
            })
    return pd.DataFrame(records).sort_values("total_bits", ascending=False), pd.DataFrame(sensitivity)


def main(full=False):
    frame, folder = load_training_table(full=full)
    summary, sensitivity = analyze(frame.drop(columns=["request_index", "object_id"]))
    summary.to_csv(folder / "mutual_information.csv", index=False, float_format="%.10g")
    sensitivity.to_csv(folder / "mi_sensitivity.csv", index=False, float_format="%.10g")
    plot_information(summary, folder, len(frame), WINDOW, HORIZON)
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run the prior eight-feature analysis")
    main(full=parser.parse_args().full)
