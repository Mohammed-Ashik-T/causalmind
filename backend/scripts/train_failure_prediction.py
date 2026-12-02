
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "processed" / "failure_prediction"
RUN_DATA_DIR = PROJECT_ROOT / "data" / "processed" / "run_based"

MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORT_DIR = PROJECT_ROOT / "artifacts" / "experiments"

TARGET = "failure_prediction_label"

EXCLUDED_FEATURES = {
    TARGET,
    "failure_active",
    "failure_severity",
    "failure_mode",
    "anomaly_label",
    "run_id",
    "time_seconds",
}


def load_split(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    dataframe = pd.read_csv(path)

    if TARGET not in dataframe.columns:
        raise ValueError(f"Missing target column: {TARGET}")

    return dataframe


def select_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[list[str], pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    candidate_columns = [
        column
        for column in train.columns
        if column not in EXCLUDED_FEATURES
    ]

    # Keep only numeric features.
    feature_columns = [
        column
        for column in candidate_columns
        if pd.api.types.is_numeric_dtype(train[column])
    ]

    if not feature_columns:
        raise ValueError("No numeric training features were found.")

    missing_validation = set(feature_columns) - set(validation.columns)
    missing_test = set(feature_columns) - set(test.columns)

    if missing_validation or missing_test:
        raise ValueError(
            "Feature mismatch between dataset splits. "
            f"Validation missing: {missing_validation}; "
            f"Test missing: {missing_test}"
        )

    X_train = train[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    X_validation = validation[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )
    X_test = test[feature_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    # Remove features that are entirely missing in training.
    usable_features = [
        column
        for column in feature_columns
        if X_train[column].notna().any()
    ]

    if not usable_features:
        raise ValueError("All selected features are missing.")

    return (
        usable_features,
        X_train[usable_features],
        X_validation[usable_features],
        X_test[usable_features],
    )


def build_models() -> dict[str, Pipeline]:
    logistic_regression = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    random_forest = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "logistic_regression": logistic_regression,
        "random_forest": random_forest,
    }


def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    predictions = (probabilities >= threshold).astype(int)

    return {
        "threshold": float(threshold),
        "precision": float(
            precision_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                predictions,
                zero_division=0,
            )
        ),
        "average_precision": float(
            average_precision_score(
                y_true,
                probabilities,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        ),
        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
        ).tolist(),
    }


def select_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict]:
    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = {}

    # Select threshold using validation data only.
    for threshold in np.arange(0.10, 0.91, 0.01):
        metrics = calculate_metrics(
            y_true,
            probabilities,
            float(threshold),
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def calculate_run_level_metrics(
    test_dataframe: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:
    run_data_path = RUN_DATA_DIR / "test.csv"

    if not run_data_path.exists():
        raise FileNotFoundError(
            f"Original run-based test data not found: {run_data_path}"
        )

    original_test = pd.read_csv(run_data_path)

    required_columns = {
        "run_id",
        "time_seconds",
        "failure_active",
        "failure_mode",
    }

    missing = required_columns - set(original_test.columns)

    if missing:
        raise ValueError(
            f"Original test data is missing columns: {missing}"
        )

    onset_by_run = {}

    for run_id, group in original_test.groupby("run_id"):
        active = group[
            pd.to_numeric(
                group["failure_active"],
                errors="coerce",
            ).eq(1)
        ]

        if not active.empty:
            onset_by_run[run_id] = float(
                active["time_seconds"].min()
            )

    evaluated = test_dataframe[
        ["run_id", "time_seconds", TARGET]
    ].copy()

    evaluated["probability"] = probabilities
    evaluated["prediction"] = (
        evaluated["probability"] >= threshold
    ).astype(int)

    detected_failure_runs = 0
    failure_run_count = len(onset_by_run)
    lead_times = []

    false_alert_runs = 0
    normal_run_count = 0

    for run_id, group in evaluated.groupby("run_id"):
        has_alert = bool(group["prediction"].any())

        if run_id in onset_by_run:
            if has_alert:
                detected_failure_runs += 1

                first_alert_time = float(
                    group.loc[
                        group["prediction"].eq(1),
                        "time_seconds",
                    ].min()
                )

                lead_time = (
                    onset_by_run[run_id] - first_alert_time
                )

                if lead_time > 0:
                    lead_times.append(lead_time)

        else:
            normal_run_count += 1

            if has_alert:
                false_alert_runs += 1

    return {
        "failure_runs": failure_run_count,
        "detected_failure_runs": detected_failure_runs,
        "failure_run_detection_rate": (
            detected_failure_runs / failure_run_count
            if failure_run_count
            else None
        ),
        "mean_lead_time_seconds": (
            float(np.mean(lead_times))
            if lead_times
            else None
        ),
        "median_lead_time_seconds": (
            float(np.median(lead_times))
            if lead_times
            else None
        ),
        "normal_runs": normal_run_count,
        "false_alert_runs": false_alert_runs,
        "false_alert_run_rate": (
            false_alert_runs / normal_run_count
            if normal_run_count
            else None
        ),
    }


def main() -> None:
    print("=" * 68)
    print("CAUSALMIND - FAILURE PREDICTION TRAINING")
    print("=" * 68)

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("test")

    print(f"Train rows:      {len(train):,}")
    print(f"Validation rows: {len(validation):,}")
    print(f"Test rows:       {len(test):,}")

    y_train = train[TARGET].astype(int).to_numpy()
    y_validation = validation[TARGET].astype(int).to_numpy()
    y_test = test[TARGET].astype(int).to_numpy()

    (
        feature_columns,
        X_train,
        X_validation,
        X_test,
    ) = select_features(
        train,
        validation,
        test,
    )

    print(f"\nNumeric features: {len(feature_columns)}")
    print(f"Positive train labels: {int(y_train.sum()):,}")
    print(f"Positive validation labels: {int(y_validation.sum()):,}")
    print(f"Positive test labels: {int(y_test.sum()):,}")

    models = build_models()

    validation_results = {}
    trained_models = {}

    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")

        model.fit(X_train, y_train)

        validation_probabilities = model.predict_proba(
            X_validation
        )[:, 1]

        threshold, validation_metrics = select_threshold(
            y_validation,
            validation_probabilities,
        )

        validation_results[model_name] = {
            "threshold": threshold,
            "metrics": validation_metrics,
        }

        trained_models[model_name] = model

        print(
            f"Validation AP: {validation_metrics['average_precision']:.4f}"
        )
        print(
            f"Validation F1: {validation_metrics['f1']:.4f}"
        )
        print(
            f"Validation recall: {validation_metrics['recall']:.4f}"
        )
        print(
            f"Selected threshold: {threshold:.2f}"
        )

    # Choose the model using validation average precision.
    selected_model_name = max(
        validation_results,
        key=lambda name: validation_results[name][
            "metrics"
        ]["average_precision"],
    )

    selected_model = trained_models[selected_model_name]
    selected_threshold = validation_results[
        selected_model_name
    ]["threshold"]

    print("\n" + "=" * 68)
    print(f"Selected model: {selected_model_name}")
    print(f"Selected threshold: {selected_threshold:.2f}")
    print("=" * 68)

    # Test data is evaluated only after model and threshold selection.
    test_probabilities = selected_model.predict_proba(
        X_test
    )[:, 1]

    test_metrics = calculate_metrics(
        y_test,
        test_probabilities,
        selected_threshold,
    )

    run_metrics = calculate_run_level_metrics(
        test,
        test_probabilities,
        selected_threshold,
    )

    print("\nTEST ROW-LEVEL METRICS")
    print("-" * 40)

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print("\nTEST RUN-LEVEL METRICS")
    print("-" * 40)

    for key, value in run_metrics.items():
        print(f"{key}: {value}")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "failure_prediction_model.joblib"
    report_path = (
        REPORT_DIR / "failure_prediction_evaluation.json"
    )

    joblib.dump(
        {
            "model": selected_model,
            "model_name": selected_model_name,
            "threshold": selected_threshold,
            "feature_columns": feature_columns,
        },
        model_path,
    )

    report = {
        "selected_model": selected_model_name,
        "selected_threshold": selected_threshold,
        "feature_count": len(feature_columns),
        "feature_columns": feature_columns,
        "validation_results": validation_results,
        "test_metrics": test_metrics,
        "run_level_metrics": run_metrics,
        "dataset_sizes": {
            "train": len(train),
            "validation": len(validation),
            "test": len(test),
        },
    }

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print("\nArtifacts saved:")
    print(f"Model:  {model_path}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
