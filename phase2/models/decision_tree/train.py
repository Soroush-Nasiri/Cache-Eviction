import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, log_loss, precision_score, recall_score,
                             roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from models.decision_tree.preprocessing import TreePreprocessor
from src.analyze_features import load_training_table
from src.build_dataset import HORIZON, TRAIN_SIZE, WINDOW


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
PHASE2_ROOT = ROOT.parents[1]

FEATURES = ["frequency", "last_gap", "mean_gap", "std_gap", "seen_before_window"]
TARGET = "label"
VALIDATION_RATIO = 0.2


def results_dir(window, horizon):
    name = f"h{horizon}" if window == WINDOW else f"w{window}_h{horizon}"
    return RESULTS_DIR / name


def parse_settings(parser):
    parser.add_argument("--window", "-W", type=int, default=WINDOW)
    parser.add_argument("--horizon", "-H", type=int, default=HORIZON)
    args = parser.parse_args()
    if min(args.window, args.horizon) < 1 or args.window + args.horizon >= TRAIN_SIZE:
        parser.error("W and H must be positive and fit inside the training part")
    return args


def chronological_split(frame, horizon, validation_ratio=VALIDATION_RATIO):
    """Split by decision time, keep full decisions together, and prevent horizon leakage."""
    decisions = np.sort(frame["request_index"].unique())
    split = int(len(decisions) * (1 - validation_ratio))
    train_decisions = decisions[:split]
    validation_decisions = decisions[split:]
    if len(validation_decisions) == 0:
        raise ValueError("Validation split is empty")
    # Keep only training decisions whose label horizon ends before validation begins.
    train_decisions = train_decisions[train_decisions + horizon < validation_decisions[0]]
    if len(train_decisions) == 0:
        raise ValueError("Training split is empty after leakage guard")
    train = frame[frame.request_index.isin(train_decisions)].copy()
    val = frame[frame.request_index.isin(validation_decisions)].copy()
    return train, val, train_decisions, validation_decisions


def main():
    args = parse_settings(argparse.ArgumentParser(description="Decision-tree evaluation"))
    out = results_dir(args.window, args.horizon)
    out.mkdir(parents=True, exist_ok=True)

    frame, _ = load_training_table(args.window, args.horizon)
    missing = set([*FEATURES, TARGET, "request_index", "object_id"]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    train, val, train_decisions, validation_decisions = chronological_split(frame, args.horizon)
    X_train, y_train = train[FEATURES], train[TARGET]
    X_val, y_val = val[FEATURES], val[TARGET]

    print(f"Training rows:       {len(train):,}")
    print(f"Validation rows:     {len(val):,}")
    print(f"Training decisions:  {len(train_decisions):,}")
    print(f"Validation decisions:{len(validation_decisions):,}")
    print(f"Positive rate (train): {y_train.mean():.4f}")
    print(f"Positive rate (val):   {y_val.mean():.4f}")

    pipeline = Pipeline([
        ("preprocessor", TreePreprocessor(features=FEATURES)),
        ("classifier", DecisionTreeClassifier(max_depth=8, min_samples_leaf=64,
                                               class_weight=None, random_state=0)),
    ])
    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(y_val, predictions, zero_division=0),
        "recall": recall_score(y_val, predictions, zero_division=0),
        "f1": f1_score(y_val, predictions, zero_division=0),
        "pr_auc": average_precision_score(y_val, probabilities),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "log_loss": log_loss(y_val, probabilities, labels=[0, 1]),
    }

    print("\nValidation results")
    print("-" * 35)
    for name, value in metrics.items():
        print(f"{name:12s}: {value:.4f}")
    print("\nConfusion matrix:")
    print(confusion_matrix(y_val, predictions))

    tree = pipeline.named_steps["classifier"]
    print(f"\nTree depth: {tree.get_depth()}")
    print(f"Leaves: {tree.get_n_leaves()}")

    model_path = out / "classifier_pipeline.joblib"
    metrics_path = out / "metrics.csv"
    predictions_path = out / "validation_predictions.csv"
    joblib.dump(pipeline, model_path)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    report = val[["request_index", "object_id", TARGET]].copy()
    report["predicted_probability"] = probabilities
    report["predicted_label"] = predictions
    report.to_csv(predictions_path, index=False)

    def short(path):
        try:
            return path.relative_to(PHASE2_ROOT)
        except ValueError:
            return path

    print("\nSaved:")
    print(short(model_path))
    print(short(metrics_path))
    print(short(predictions_path))


if __name__ == "__main__":
    main()
