
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


# Ensure the backend src directory is importable when running this script.
BACKEND_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = BACKEND_DIR.parent
SRC_DIR = BACKEND_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from causalmind.anomaly_detection import (
    IsolationForestConfig,
    IsolationForestDetector,
    ThresholdDetector,
    ThresholdRule,
)
from causalmind.evaluation import evaluate_run_level
from causalmind.evaluation.alert_persistence import (
    evaluate_persistent_alerts,
)
from causalmind.features import SENSOR_COLUMNS, get_feature_columns


DATA_DIR = PROJECT_ROOT / "data" / "processed" / "run_based"
MODEL_DIR = PROJECT_ROOT / "artifacts" / "models"
REPORT_DIR = PROJECT_ROOT / "artifacts" / "experiments"

TARGET_COLUMN = "anomaly_label"

METADATA_COLUMNS = {
    "time_seconds",
    "failure_mode",
    "failure_severity",
    "failure_active",
    "run_id",
    "split",
}

# Persistent alert evaluation configuration.
CONSECUTIVE_ANOMALIES = 5
ALERT_EPISODE_GAP_SECONDS = 5.0
EXPECTED_SAMPLE_INTERVAL = 1.0

# Initial heuristic limits for this simulated motor.
# These are baseline rules, not universal industrial safety limits.
THRESHOLD_RULES = [
    ThresholdRule("temperature_c", upper=85.0),
    ThresholdRule("vibration_mm_s", upper=4.5),
    ThresholdRule("motor_current_a", upper=20.0),
    ThresholdRule("bearing_health", lower=0.65),
    ThresholdRule("lubrication_quality", lower=0.55),
    ThresholdRule("cooling_effectiveness", lower=0.55),
    ThresholdRule("operating_load", upper=0.95),
]


def load_split(name: str) -> pd.DataFrame:
    path = DATA_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Run scripts/prepare_runs_dataset.py first."
        )

    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError(f"The {name} dataset is empty.")

    required_columns = {
        TARGET_COLUMN,
        "run_id",
        "failure_mode",
        *SENSOR_COLUMNS,
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"{name} dataset is missing required columns: "
            f"{sorted(missing)}"
        )

    labels = dataframe[TARGET_COLUMN]

    if labels.isna().any() or not labels.isin([0, 1]).all():
        raise ValueError(
            f"{name} dataset contains invalid anomaly labels."
        )

    return dataframe


def validate_split_integrity(
    train_df: pd.DataFrame,
    validation_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, int]:
    train_runs = set(train_df["run_id"].unique())
    validation_runs = set(validation_df["run_id"].unique())
    test_runs = set(test_df["run_id"].unique())

    if train_runs & validation_runs:
        raise ValueError(
            "Run leakage detected between train and validation."
        )

    if train_runs & test_runs:
        raise ValueError(
            "Run leakage detected between train and test."
        )

    if validation_runs & test_runs:
        raise ValueError(
            "Run leakage detected between validation and test."
        )

    return {
        "train_runs": len(train_runs),
        "validation_runs": len(validation_runs),
        "test_runs": len(test_runs),
    }


def calculate_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    labels = np.asarray(labels, dtype=np.int8)
    predictions = np.asarray(predictions, dtype=np.int8)
    scores = np.asarray(scores, dtype=np.float64)

    if not (
        len(labels) == len(predictions) == len(scores)
    ):
        raise ValueError(
            "Labels, predictions and scores must have equal lengths."
        )

    if len(labels) == 0:
        raise ValueError("Evaluation arrays cannot be empty.")

    if not np.isfinite(scores).all():
        raise ValueError("Anomaly scores contain non-finite values.")

    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must contain only 0 and 1.")

    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1.")

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    )

    true_normal = int(matrix[0, 0])
    false_alarm = int(matrix[0, 1])
    missed_anomaly = int(matrix[1, 0])
    detected_anomaly = int(matrix[1, 1])

    metrics: dict[str, Any] = {
        "observations": int(len(labels)),
        "normal_observations": int(np.sum(labels == 0)),
        "anomaly_observations": int(np.sum(labels == 1)),
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "confusion_matrix": {
            "true_normal": true_normal,
            "false_alarm": false_alarm,
            "missed_anomaly": missed_anomaly,
            "detected_anomaly": detected_anomaly,
        },
    }

    if len(np.unique(labels)) == 2:
        metrics.update({
            "balanced_accuracy": float(
                balanced_accuracy_score(labels, predictions)
            ),
            "precision": float(
                precision_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
            "recall": float(
                recall_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
            "f1": float(
                f1_score(
                    labels,
                    predictions,
                    zero_division=0,
                )
            ),
            "roc_auc": float(
                roc_auc_score(labels, scores)
            ),
            "average_precision": float(
                average_precision_score(labels, scores)
            ),
        })
    else:
        metrics.update({
            "balanced_accuracy": None,
            "precision": None,
            "recall": None,
            "f1": None,
            "roc_auc": None,
            "average_precision": None,
            "single_class_evaluation": True,
        })

        if np.all(labels == 0):
            metrics["false_alarm_rate"] = (
                false_alarm / len(labels)
            )
        else:
            metrics["miss_rate"] = (
                missed_anomaly / len(labels)
            )

    return metrics


def evaluate_by_failure_mode(
    dataframe: pd.DataFrame,
    predictions: np.ndarray,
    scores: np.ndarray,
) -> dict[str, Any]:
    results: dict[str, Any] = {}

    predictions = np.asarray(predictions)
    scores = np.asarray(scores)

    for failure_mode in sorted(
        dataframe["failure_mode"].unique()
    ):
        mask = (
            dataframe["failure_mode"].to_numpy()
            == failure_mode
        )

        labels = dataframe.loc[
            mask,
            TARGET_COLUMN,
        ].to_numpy(dtype=np.int8)

        mode_predictions = predictions[mask]
        mode_scores = scores[mask]

        if failure_mode == "normal":
            false_alarms = int(
                np.sum(mode_predictions == 1)
            )

            results[str(failure_mode)] = {
                "observations": int(len(labels)),
                "false_alarms": false_alarms,
                "false_alarm_rate": float(
                    false_alarms / len(labels)
                ),
                "predicted_anomalies": false_alarms,
            }
        else:
            results[str(failure_mode)] = calculate_metrics(
                labels=labels,
                predictions=mode_predictions,
                scores=mode_scores,
            )

    return results


def evaluate_run_level_model(
    dataframe: pd.DataFrame,
    predictions: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """
    Evaluate machine-level failure detection.

    The evaluator uses failure_active to find the ground-truth
    onset within each run. It does not assume a fixed onset time.
    """

    result = evaluate_run_level(
        dataframe=dataframe,
        predictions=predictions,
    )

    return {
        "model": model_name,
        "definition": {
            "failure_detection": (
                "At least one predicted anomaly at or after "
                "the ground-truth failure onset."
            ),
            "detection_delay": (
                "First alarm at or after failure onset minus "
                "failure onset time."
            ),
            "pre_failure_alarm": (
                "At least one predicted anomaly before failure onset."
            ),
            "normal_run_false_alarm": (
                "At least one predicted anomaly in a normal run."
            ),
        },
        "metrics": result,
    }


def evaluate_persistent_alert_model(
    dataframe: pd.DataFrame,
    predictions: np.ndarray,
    model_name: str,
) -> dict[str, Any]:
    """
    Evaluate persistent alerts and early-warning behavior.

    Uses the same predictions as the original test evaluation.
    No model retraining or threshold recalibration occurs here.
    """

    result = evaluate_persistent_alerts(
        dataframe=dataframe,
        predictions=predictions,
        consecutive_anomalies=CONSECUTIVE_ANOMALIES,
        episode_gap_seconds=ALERT_EPISODE_GAP_SECONDS,
        expected_sample_interval=EXPECTED_SAMPLE_INTERVAL,
    )

    return {
        "model": model_name,
        "definition": {
            "alert_confirmation": (
                f"{CONSECUTIVE_ANOMALIES} consecutive positive "
                "anomaly predictions are required."
            ),
            "alert_episode": (
                "Anomaly predictions grouped using the configured "
                "maximum episode gap."
            ),
            "early_warning": (
                "A confirmed alert before the ground-truth "
                "failure onset."
            ),
            "early_warning_lead_time": (
                "Failure onset time minus alert confirmation time."
            ),
            "persistent_failure_detection": (
                "A confirmed alert episode active at failure onset "
                "or confirmed at/after failure onset."
            ),
            "persistent_detection_delay": (
                "Confirmed detection time minus failure onset, "
                "with zero delay when the alert is already active "
                "at failure onset."
            ),
            "false_alert_episode": (
                "A confirmed alert episode in a normal run."
            ),
        },
        "metrics": result,
    }


def print_metric(
    label: str,
    value: Any,
    digits: int = 4,
) -> None:
    if value is None:
        print(f"{label:<28} N/A")
    elif isinstance(value, (float, np.floating)):
        print(f"{label:<28} {value:.{digits}f}")
    else:
        print(f"{label:<28} {value}")


def print_overall_metrics(
    model_name: str,
    metrics: dict[str, Any],
) -> None:
    print(f"\n{model_name}")
    print("-" * 40)

    print_metric("Accuracy:", metrics.get("accuracy"))
    print_metric(
        "Balanced accuracy:",
        metrics.get("balanced_accuracy"),
    )
    print_metric("Precision:", metrics.get("precision"))
    print_metric("Recall:", metrics.get("recall"))
    print_metric("F1 score:", metrics.get("f1"))
    print_metric("ROC-AUC:", metrics.get("roc_auc"))
    print_metric(
        "Average precision:",
        metrics.get("average_precision"),
    )

    print("Confusion matrix:  ", metrics["confusion_matrix"])


def print_run_level_metrics(
    model_name: str,
    run_level_report: dict[str, Any],
) -> None:
    metrics = run_level_report["metrics"]

    print(f"\n{model_name} - RUN-LEVEL EVALUATION")
    print("-" * 48)

    print_metric(
        "Failure runs:",
        metrics["failure_runs"],
    )
    print_metric(
        "Detected runs:",
        metrics["detected_failure_runs"],
    )
    print_metric(
        "Missed runs:",
        metrics["missed_failure_runs"],
    )
    print_metric(
        "Event detection rate:",
        metrics["event_detection_rate"],
    )
    print_metric(
        "Mean delay (sec):",
        metrics["mean_detection_delay_seconds"],
    )
    print_metric(
        "Median delay (sec):",
        metrics["median_detection_delay_seconds"],
    )
    print_metric(
        "Normal runs:",
        metrics["normal_runs"],
    )
    print_metric(
        "False alarm runs:",
        metrics["false_alarm_runs"],
    )
    print_metric(
        "Normal run FA rate:",
        metrics["normal_run_false_alarm_rate"],
    )
    print_metric(
        "Pre-failure alarm runs:",
        metrics["pre_failure_alarm_runs"],
    )


def print_persistent_alert_metrics(
    model_name: str,
    alert_report: dict[str, Any],
) -> None:
    metrics = alert_report["metrics"]

    print(f"\n{model_name} - PERSISTENT ALERT EVALUATION")
    print("-" * 52)

    print_metric(
        "Failure runs:",
        metrics["failure_runs"],
    )
    print_metric(
        "Detected failure runs:",
        metrics["detected_failure_runs"],
    )
    print_metric(
        "Missed failure runs:",
        metrics["missed_failure_runs"],
    )
    print_metric(
        "Persistent detection rate:",
        metrics["persistent_event_detection_rate"],
    )
    print_metric(
        "Mean persistent delay (sec):",
        metrics[
            "mean_persistent_detection_delay_seconds"
        ],
    )
    print_metric(
        "Median persistent delay (sec):",
        metrics[
            "median_persistent_detection_delay_seconds"
        ],
    )
    print_metric(
        "Early-warning runs:",
        metrics["early_warning_runs"],
    )
    print_metric(
        "Mean warning lead (sec):",
        metrics["mean_early_warning_lead_seconds"],
    )
    print_metric(
        "Median warning lead (sec):",
        metrics["median_early_warning_lead_seconds"],
    )
    print_metric(
        "Normal runs:",
        metrics["normal_runs"],
    )
    print_metric(
        "False alert runs:",
        metrics["false_alert_runs"],
    )
    print_metric(
        "Normal run FA rate:",
        metrics["normal_false_alert_run_rate"],
    )
    print_metric(
        "False alert episodes:",
        metrics["false_alert_episode_count"],
    )
    print_metric(
        "Confirmed alert episodes:",
        metrics["confirmed_alert_episode_count"],
    )


def main() -> None:
    print("=" * 68)
    print("CAUSALMIND - ANOMALY DETECTION TRAINING AND EVALUATION")
    print("=" * 68)

    # ---------------------------------------------------------
    # 1. Load datasets
    # ---------------------------------------------------------
    print("\n[1/9] Loading run-based datasets...")

    train_df = load_split("train")
    validation_df = load_split("validation")
    test_df = load_split("test")

    split_counts = validate_split_integrity(
        train_df,
        validation_df,
        test_df,
    )

    print(f"Training rows:   {len(train_df):,}")
    print(f"Validation rows: {len(validation_df):,}")
    print(f"Test rows:      {len(test_df):,}")
    print(f"Distinct runs:   {split_counts}")

    # ---------------------------------------------------------
    # 2. Select features
    # ---------------------------------------------------------
    print("\n[2/9] Selecting engineered features...")

    feature_columns = list(get_feature_columns())

    if not feature_columns:
        raise ValueError(
            "No engineered feature columns were returned."
        )

    forbidden_columns = (
        METADATA_COLUMNS
        | {TARGET_COLUMN}
        | set(SENSOR_COLUMNS)
    )

    leaked_features = (
        set(feature_columns) & forbidden_columns
    )

    if leaked_features:
        raise ValueError(
            "Feature selection includes target, metadata or raw "
            f"sensor columns: {sorted(leaked_features)}"
        )

    missing_features = (
        set(feature_columns) - set(train_df.columns)
    )

    if missing_features:
        raise ValueError(
            "Training dataset is missing engineered features: "
            f"{sorted(missing_features)}"
        )

    print(f"Engineered features: {len(feature_columns)}")

    # ---------------------------------------------------------
    # 3. Train Isolation Forest on normal training rows only
    # ---------------------------------------------------------
    print(
        "\n[3/9] Training Isolation Forest on healthy observations..."
    )

    healthy_train_df = train_df.loc[
        train_df[TARGET_COLUMN] == 0
    ]

    if healthy_train_df.empty:
        raise ValueError(
            "No healthy observations exist in training data."
        )

    isolation_forest = IsolationForestDetector(
        feature_columns=feature_columns,
        config=IsolationForestConfig(
            n_estimators=200,
            max_samples="auto",
            random_state=42,
            n_jobs=-1,
        ),
    )

    isolation_forest.fit(healthy_train_df)

    print(
        f"Healthy training rows: {len(healthy_train_df):,}"
    )
    print("Isolation Forest training completed.")

    # ---------------------------------------------------------
    # 4. Calibrate threshold using validation labels
    # ---------------------------------------------------------
    print(
        "\n[4/9] Calibrating threshold using validation data..."
    )

    validation_labels = validation_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.int8)

    selected_threshold = (
        isolation_forest.calibrate_threshold(
            validation_df,
            validation_labels,
        )
    )

    print(
        f"Selected anomaly threshold: "
        f"{selected_threshold:.8f}"
    )

    # ---------------------------------------------------------
    # 5. Evaluate Isolation Forest on test data
    # ---------------------------------------------------------
    print(
        "\n[5/9] Evaluating Isolation Forest on test data..."
    )

    isolation_result = isolation_forest.predict(test_df)

    test_labels = test_df[
        TARGET_COLUMN
    ].to_numpy(dtype=np.int8)

    isolation_metrics = calculate_metrics(
        labels=test_labels,
        predictions=isolation_result.predictions,
        scores=isolation_result.anomaly_scores,
    )

    isolation_by_mode = evaluate_by_failure_mode(
        test_df,
        isolation_result.predictions,
        isolation_result.anomaly_scores,
    )

    # ---------------------------------------------------------
    # 6. Evaluate engineering threshold baseline
    # ---------------------------------------------------------
    print(
        "\n[6/9] Evaluating engineering threshold baseline..."
    )

    threshold_detector = ThresholdDetector(
        THRESHOLD_RULES
    )

    threshold_detector.fit(train_df)

    threshold_result = threshold_detector.predict(test_df)

    threshold_metrics = calculate_metrics(
        labels=test_labels,
        predictions=threshold_result.predictions,
        scores=threshold_result.anomaly_scores,
    )

    threshold_by_mode = evaluate_by_failure_mode(
        test_df,
        threshold_result.predictions,
        threshold_result.anomaly_scores,
    )

    # ---------------------------------------------------------
    # 7. Original run-level evaluation
    # ---------------------------------------------------------
    print("\n[7/9] Evaluating machine-level failure detection...")

    isolation_run_level = evaluate_run_level_model(
        dataframe=test_df,
        predictions=isolation_result.predictions,
        model_name="Isolation Forest",
    )

    threshold_run_level = evaluate_run_level_model(
        dataframe=test_df,
        predictions=threshold_result.predictions,
        model_name="Engineering Threshold",
    )

    # ---------------------------------------------------------
    # 8. Persistent alert and early-warning evaluation
    # ---------------------------------------------------------
    print(
        "\n[8/9] Evaluating persistent alerts and early warnings..."
    )

    isolation_persistent_alerts = (
        evaluate_persistent_alert_model(
            dataframe=test_df,
            predictions=isolation_result.predictions,
            model_name="Isolation Forest",
        )
    )

    threshold_persistent_alerts = (
        evaluate_persistent_alert_model(
            dataframe=test_df,
            predictions=threshold_result.predictions,
            model_name="Engineering Threshold",
        )
    )

    # ---------------------------------------------------------
    # 9. Save model and evaluation report
    # ---------------------------------------------------------
    print("\n[9/9] Saving model and evaluation report...")

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    model_path = (
        MODEL_DIR / "isolation_forest.joblib"
    )

    report_path = (
        REPORT_DIR / "anomaly_detection_evaluation.json"
    )

    joblib.dump(
        {
            "detector": isolation_forest,
            "feature_columns": feature_columns,
            "threshold": selected_threshold,
            "config": {
                "n_estimators": 200,
                "max_samples": "auto",
                "random_state": 42,
            },
        },
        model_path,
    )

    report = {
        "project": "CausalMind",
        "experiment": "Anomaly Detection Comparison",
        "training": {
            "method": "Isolation Forest",
            "training_rows": int(len(train_df)),
            "healthy_training_rows": int(
                len(healthy_train_df)
            ),
            "feature_count": len(feature_columns),
            "feature_columns": feature_columns,
            "threshold": float(selected_threshold),
            "training_runs": split_counts["train_runs"],
            "validation_runs": split_counts[
                "validation_runs"
            ],
            "test_runs": split_counts["test_runs"],
        },
        "test_evaluation": {
            "isolation_forest": {
                "overall": isolation_metrics,
                "by_failure_mode": isolation_by_mode,
                "run_level": isolation_run_level,
                "persistent_alerts": (
                    isolation_persistent_alerts
                ),
            },
            "engineering_threshold": {
                "overall": threshold_metrics,
                "by_failure_mode": threshold_by_mode,
                "run_level": threshold_run_level,
                "persistent_alerts": (
                    threshold_persistent_alerts
                ),
                "rules": [
                    {
                        "column": rule.column,
                        "lower": rule.lower,
                        "upper": rule.upper,
                    }
                    for rule in THRESHOLD_RULES
                ],
            },
        },
        "persistent_alert_configuration": {
            "consecutive_anomalies": (
                CONSECUTIVE_ANOMALIES
            ),
            "episode_gap_seconds": (
                ALERT_EPISODE_GAP_SECONDS
            ),
            "expected_sample_interval_seconds": (
                EXPECTED_SAMPLE_INTERVAL
            ),
        },
        "evaluation_notes": [
            (
                "The test data is synthetic and generated by a "
                "simplified simulator."
            ),
            (
                "Run-level event detection requires at least one "
                "alarm at or after the ground-truth failure onset."
            ),
            (
                "Detection delay is measured from failure onset "
                "to the first alarm at or after onset."
            ),
            (
                "Pre-failure alarms are reported separately and "
                "are not counted as successful event detections "
                "in the original run-level evaluation."
            ),
            (
                "Persistent alert evaluation requires the "
                "configured number of consecutive anomaly "
                "predictions to confirm an alert."
            ),
            (
                "Early-warning lead time is measured from "
                "confirmed alert time to failure onset."
            ),
            (
                "Persistent alert episode grouping and alert "
                "confirmation are separate concepts."
            ),
            (
                "The test set contains a limited number of runs; "
                "results should not be interpreted as real-world "
                "industrial reliability estimates."
            ),
        ],
        "artifacts": {
            "model": str(
                model_path.relative_to(PROJECT_ROOT)
            ),
            "report": str(
                report_path.relative_to(PROJECT_ROOT)
            ),
        },
    }

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    # ---------------------------------------------------------
    # Display results
    # ---------------------------------------------------------
    print("\n" + "=" * 68)
    print("FINAL TEST RESULTS")
    print("=" * 68)

    print_overall_metrics(
        "ISOLATION FOREST",
        isolation_metrics,
    )

    print_overall_metrics(
        "ENGINEERING THRESHOLD",
        threshold_metrics,
    )

    print("\nIsolation Forest results by failure mode:")

    for mode, metrics in isolation_by_mode.items():
        if mode == "normal":
            print(
                f"  {mode}: "
                f"false_alarms={metrics['false_alarms']}, "
                f"false_alarm_rate="
                f"{metrics['false_alarm_rate']:.4f}"
            )
        else:
            print(
                f"  {mode}: "
                f"precision={metrics['precision']:.4f}, "
                f"recall={metrics['recall']:.4f}, "
                f"f1={metrics['f1']:.4f}"
            )

    print_run_level_metrics(
        "ISOLATION FOREST",
        isolation_run_level,
    )

    print_run_level_metrics(
        "ENGINEERING THRESHOLD",
        threshold_run_level,
    )

    print_persistent_alert_metrics(
        "ISOLATION FOREST",
        isolation_persistent_alerts,
    )

    print_persistent_alert_metrics(
        "ENGINEERING THRESHOLD",
        threshold_persistent_alerts,
    )

    print("\nSaved model:", model_path)
    print("Saved report:", report_path)
    print("\nAnomaly detection experiment completed.")


if __name__ == "__main__":
    main()
