
import argparse
from pathlib import Path

import joblib
import numpy as np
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
from src.build_dataset import HORIZON, TRAIN_SIZE, WINDOW
from models.logistic_regression.preprocessing import LogisticPreprocessor


ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"

FEATURES = [
    "frequency",
    "last_gap",
    "mean_gap",
    "std_gap",
    "seen_before_window",
]

TARGET = "label"
VALIDATION_RATIO = 0.2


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


def main():
    args = parse_settings(argparse.ArgumentParser(description="Classifier evaluation"))
    out = results_dir(args.window, args.horizon)
    out.mkdir(parents=True, exist_ok=True)

    # Load the raw candidate dataset.
    df, _ = load_training_table(args.window, args.horizon)

    required_columns = FEATURES + [
        TARGET,
        "request_index",
        "object_id",
    ]
    missing_columns = set(required_columns) - set(df.columns)

    if missing_columns:
        raise ValueError(f"Missing columns: {missing_columns}")

    # Split chronologically by eviction decisions.
    # Candidates from the same decision must stay together.
    decision_indices = np.sort(df["request_index"].unique())

    split_position = int(
        len(decision_indices) * (1 - VALIDATION_RATIO)
    )

    train_decisions = decision_indices[:split_position]
    validation_decisions = decision_indices[split_position:]

    # A training label looks H requests ahead. Drop decisions whose label
    # window reaches the first validation decision.
    train_decisions = train_decisions[
        train_decisions + args.horizon < validation_decisions[0]
    ]

    train_df = df[df["request_index"].isin(train_decisions)].copy()
    val_df = df[df["request_index"].isin(validation_decisions)].copy()

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_val = val_df[FEATURES]
    y_val = val_df[TARGET]

    print(f"Training rows:       {len(train_df):,}")
    print(f"Validation rows:     {len(val_df):,}")
    print(f"Training decisions:  {len(train_decisions):,}")
    print(f"Validation decisions:{len(validation_decisions):,}")
    print(f"Positive rate (train): {y_train.mean():.4f}")
    print(f"Positive rate (val):   {y_val.mean():.4f}")

    # Preprocessing is fitted only on the training data.
    pipeline = Pipeline([
        ("preprocessor", LogisticPreprocessor(features=FEATURES)),
        (
            "classifier",
            LogisticRegression(
                C=1.0,
                max_iter=2000,
                solver="lbfgs",
            ),
        ),
    ])

    pipeline.fit(X_train, y_train)

    # Predict probabilities on the untouched validation data.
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

    print("\nValidation results")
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
