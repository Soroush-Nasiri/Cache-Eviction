"""Internal classifier diagnostics on a chronological subset of training decisions."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.analyze_features import load_training_table
from src.build_dataset import HORIZON, SELECTED_FEATURES, TRAIN_SIZE, WINDOW
from models.logistic_regression.preprocessing import LogisticPreprocessor


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

FEATURES = list(SELECTED_FEATURES)
TARGET = "label"
INTERNAL_VALIDATION_RATIO = 0.2


def results_dir(window, horizon):
    """One folder per setting, so that runs never overwrite each other."""
    name = f"h{horizon}" if window == WINDOW else f"w{window}_h{horizon}"
    return RESULTS_DIR / name


def parse_settings(parser):
    parser.add_argument("--window", "-W", type=int, default=WINDOW)
    parser.add_argument("--horizon", "-H", type=int, default=HORIZON)
    args = parser.parse_args()
    if min(args.window, args.horizon) < 1 or args.window + args.horizon >= TRAIN_SIZE:
        parser.error("W and H must be positive and fit inside the training part")
    return args


def split_decisions(frame, horizon):
    """Keep groups intact and exclude training labels reaching the first holdout miss."""
    indices = frame["request_index"]
    decisions = indices.drop_duplicates().sort_values()
    cut = int(len(decisions) * (1 - INTERNAL_VALIDATION_RATIO))
    if cut == 0 or horizon < 1:
        raise ValueError("Need a positive horizon and at least two decisions")
    first = decisions.iloc[cut]
    train = frame.loc[indices + horizon < first]
    if train.empty:
        raise ValueError("No complete training label window before the internal holdout")
    return train, frame.loc[indices >= first]


def fit(frame, C=1.0, class_weight=None):
    """Use the same raw feature pipeline for diagnostics and policy tuning."""
    pipeline = Pipeline([
        ("preprocessor", LogisticPreprocessor(features=FEATURES)),
        ("classifier", LogisticRegression(
            C=C, class_weight=class_weight, max_iter=2000, solver="lbfgs",
        )),
    ])
    return pipeline.fit(frame[FEATURES], frame[TARGET])


def main():
    args = parse_settings(argparse.ArgumentParser(description=__doc__))
    out = results_dir(args.window, args.horizon)
    out.mkdir(parents=True, exist_ok=True)
    df, _ = load_training_table(args.window, args.horizon)
    train_df, val_df = split_decisions(df, args.horizon)
    X_val = val_df[FEATURES]
    y_val = val_df[TARGET]

    print(f"Training rows:       {len(train_df):,}")
    print(f"Internal holdout:    {len(val_df):,}")
    print(f"Excluded rows:       {len(df) - len(train_df) - len(val_df):,}")
    print(f"Training decisions:  {train_df.request_index.nunique():,}")
    print(f"Holdout decisions:   {val_df.request_index.nunique():,}")
    print(f"Positive rate (train): {train_df[TARGET].mean():.4f}")
    print(f"Positive rate (holdout): {y_val.mean():.4f}")

    pipeline = fit(train_df)
    probabilities = pipeline.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    # Evaluate the classifier.
    metrics = {
        "accuracy": accuracy_score(y_val, predictions),
        "precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_val, predictions, zero_division=0
        ),
        "pr_auc": average_precision_score(y_val, probabilities),
        "roc_auc": roc_auc_score(y_val, probabilities),
        "log_loss": log_loss(
            y_val, probabilities, labels=[0, 1]
        ),
    }

    print("\nInternal validation results")
    print("-" * 35)

    for name, value in metrics.items():
        print(f"{name:12s}: {value:.4f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_val, predictions))

    # Show classifier coefficients.
    classifier = pipeline.named_steps["classifier"]

    print("\nModel coefficients:")
    for feature, coefficient in zip(
        FEATURES, classifier.coef_[0]
    ):
        print(f"{feature:22s}: {coefficient:.4f}")

    print(f"{'intercept':22s}: {classifier.intercept_[0]:.4f}")

    # Save the complete pipeline, including the fitted preprocessor.
    model_path = out / "classifier_pipeline.joblib"
    joblib.dump(pipeline, model_path)

    # Save evaluation metrics.
    metrics_path = out / "metrics.csv"
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

    # Save validation predictions for further analysis.
    output = val_df[
        ["request_index", "object_id", TARGET]
    ].copy()

    output["predicted_probability"] = probabilities
    output["predicted_label"] = predictions

    predictions_path = out / "validation_predictions.csv"
    output.to_csv(predictions_path, index=False)

    print("\nSaved:")
    print(model_path)
    print(metrics_path)
    print(predictions_path)


if __name__ == "__main__":
    main()
