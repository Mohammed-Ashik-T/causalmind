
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


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "robustness_v1"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "robustness_v1"
)

REPORT_DIR = (
    PROJECT_ROOT
    / "artifacts"
    / "experiments"
    / "robustness_v1"
)

TARGET = "failure_prediction_label"

RANDOM_STATE = 42


# ============================================================
# FEATURE LEAKAGE PREVENTION
# ============================================================

EXCLUDED_FEATURES = {
    # Target and direct failure information
    TARGET,
    "failure_active",
    "failure_severity",
    "failure_mode",
    "anomaly_label",

    # Run and temporal identifiers
    "run_id",
    "time_seconds",

    # Experiment metadata
    "split",
    "shift_type",
    "seed",

    # Failure timing metadata
    "physical_failure_start_seconds",
    "label_failure_onset_seconds",

    # Simulator configuration
    "duration_seconds",
    "sample_interval_seconds",
    "failure_ramp_seconds",
    "precursor_duration_seconds",
    "ambient_temperature_c",
    "base_temperature_c",
    "base_vibration_mm_s",
    "base_current_a",
    "base_load",
    "sensor_noise_temperature",
    "sensor_noise_vibration",
    "sensor_noise_current",
}


# ============================================================
# DATA LOADING
# ============================================================

def load_split(name: str) -> pd.DataFrame:

    path = DATA_DIR / f"{name}.csv"

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}"
        )

    dataframe = pd.read_csv(path)

    required_columns = {
        TARGET,
        "run_id",
        "time_seconds",
        "failure_mode",
        "shift_type",
        "label_failure_onset_seconds",
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"{name} dataset is missing columns: {missing}"
        )

    return dataframe


# ============================================================
# FEATURE SELECTION
# ============================================================

def select_features(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
) -> tuple[
    list[str],
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:

    candidate_columns = [
        column
        for column in train.columns
        if column not in EXCLUDED_FEATURES
    ]

    feature_columns = [
        column
        for column in candidate_columns
        if pd.api.types.is_numeric_dtype(train[column])
    ]

    if not feature_columns:
        raise ValueError(
            "No numeric model features were found."
        )

    missing_validation = (
        set(feature_columns) - set(validation.columns)
    )

    missing_test = (
        set(feature_columns) - set(test.columns)
    )

    if missing_validation or missing_test:
        raise ValueError(
            "Feature mismatch between dataset partitions. "
            f"Validation missing: {missing_validation}; "
            f"Test missing: {missing_test}"
        )

    X_train = train[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X_validation = validation[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    X_test = test[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Remove features that contain no usable training values.
    usable_features = [
        column
        for column in feature_columns
        if X_train[column].notna().any()
    ]

    if not usable_features:
        raise ValueError(
            "All selected features are missing."
        )

    return (
        usable_features,
        X_train[usable_features],
        X_validation[usable_features],
        X_test[usable_features],
    )


# ============================================================
# MODEL DEFINITIONS
# ============================================================

def build_models() -> dict[str, Pipeline]:

    logistic_regression = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
            (
                "classifier",
                LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    random_forest = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=None,
                    min_samples_leaf=2,
                    max_features="sqrt",
                    class_weight="balanced_subsample",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    return {
        "logistic_regression": logistic_regression,
        "random_forest": random_forest,
    }


# ============================================================
# ROW-LEVEL EVALUATION
# ============================================================

def calculate_metrics(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:

    predictions = (
        probabilities >= threshold
    ).astype(int)

    if len(np.unique(y_true)) < 2:
        roc_auc = None
    else:
        roc_auc = float(
            roc_auc_score(
                y_true,
                probabilities,
            )
        )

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

        "roc_auc": roc_auc,

        "confusion_matrix": confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1],
        ).tolist(),

        "rows": int(len(y_true)),
        "positive_rows": int(np.sum(y_true)),
        "negative_rows": int(len(y_true) - np.sum(y_true)),
    }


# ============================================================
# VALIDATION THRESHOLD SELECTION
# ============================================================

def select_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
) -> tuple[float, dict]:

    best_threshold = 0.5
    best_f1 = -1.0
    best_metrics = {}

    # Threshold selection uses validation data only.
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


# ============================================================
# RUN-LEVEL EVALUATION
# ============================================================

def calculate_run_level_metrics(
    dataframe: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:

    evaluated = dataframe[
        [
            "run_id",
            "time_seconds",
            "failure_mode",
            "label_failure_onset_seconds",
        ]
    ].copy()

    evaluated["probability"] = probabilities

    evaluated["prediction"] = (
        evaluated["probability"] >= threshold
    ).astype(int)

    failure_runs = 0
    detected_failure_runs = 0

    normal_runs = 0
    false_alert_runs = 0

    lead_times = []

    for run_id, group in evaluated.groupby("run_id"):

        modes = group["failure_mode"].dropna().unique()

        if len(modes) != 1:
            raise ValueError(
                f"Inconsistent failure mode in run {run_id}"
            )

        failure_mode = modes[0]

        has_alert = bool(
            group["prediction"].any()
        )

        if failure_mode == "normal":

            normal_runs += 1

            if has_alert:
                false_alert_runs += 1

            continue

        failure_runs += 1

        if not has_alert:
            continue

        detected_failure_runs += 1

        onset_values = (
            group["label_failure_onset_seconds"]
            .dropna()
            .unique()
        )

        if len(onset_values) != 1:
            raise ValueError(
                f"Missing or inconsistent label onset "
                f"for run {run_id}: {onset_values}"
            )

        label_onset = float(onset_values[0])

        first_alert_time = float(
            group.loc[
                group["prediction"].eq(1),
                "time_seconds",
            ].min()
        )

        lead_time = label_onset - first_alert_time

        if lead_time > 0:
            lead_times.append(lead_time)

    return {
        "failure_runs": int(failure_runs),

        "detected_failure_runs": int(
            detected_failure_runs
        ),

        "missed_failure_runs": int(
            failure_runs - detected_failure_runs
        ),

        "failure_run_detection_rate": (
            float(
                detected_failure_runs / failure_runs
            )
            if failure_runs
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

        "lead_time_measurements": int(
            len(lead_times)
        ),

        "normal_runs": int(normal_runs),

        "false_alert_runs": int(
            false_alert_runs
        ),

        "false_alert_run_rate": (
            float(
                false_alert_runs / normal_runs
            )
            if normal_runs
            else None
        ),
    }


# ============================================================
# SHIFT-WISE EVALUATION
# ============================================================

def evaluate_by_shift(
    dataframe: pd.DataFrame,
    probabilities: np.ndarray,
    threshold: float,
) -> dict:

    results = {}

    working = dataframe.copy()
    working["_probability"] = probabilities

    for shift_type, group in working.groupby("shift_type"):

        y_true = group[TARGET].astype(int).to_numpy()

        shift_probabilities = (
            group["_probability"].to_numpy()
        )

        row_metrics = calculate_metrics(
            y_true,
            shift_probabilities,
            threshold,
        )

        run_metrics = calculate_run_level_metrics(
            group.drop(columns=["_probability"]),
            shift_probabilities,
            threshold,
        )

        results[str(shift_type)] = {
            "row_level": row_metrics,
            "run_level": run_metrics,
            "failure_mode_counts": {
                str(key): int(value)
                for key, value in (
                    group.groupby("failure_mode")["run_id"]
                    .nunique()
                    .items()
                )
            },
        }

    return results


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - ROBUSTNESS FAILURE PREDICTION EXPERIMENT")
    print("=" * 72)

    # --------------------------------------------------------
    # 1. Load datasets
    # --------------------------------------------------------

    train = load_split("train")
    validation = load_split("validation")
    test = load_split("unseen_test")

    print("\nDATASET SIZES")
    print("-" * 45)

    print(
        f"Train:      {len(train):,} rows | "
        f"{train['run_id'].nunique()} runs"
    )

    print(
        f"Validation: {len(validation):,} rows | "
        f"{validation['run_id'].nunique()} runs"
    )

    print(
        f"Unseen test:{len(test):,} rows | "
        f"{test['run_id'].nunique()} runs"
    )

    # --------------------------------------------------------
    # 2. Prepare targets and features
    # --------------------------------------------------------

    y_train = train[TARGET].astype(int).to_numpy()

    y_validation = (
        validation[TARGET].astype(int).to_numpy()
    )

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

    print("\nFEATURE VALIDATION")
    print("-" * 45)

    print(f"Selected numeric features: {len(feature_columns)}")

    print(f"Training positive labels: {int(y_train.sum()):,}")

    print(
        "Validation positive labels: "
        f"{int(y_validation.sum()):,}"
    )

    print(f"Unseen test positive labels: {int(y_test.sum()):,}")

    print(
        "Excluded metadata columns: "
        f"{len(EXCLUDED_FEATURES)}"
    )

    # --------------------------------------------------------
    # 3. Train and validate candidate models
    # --------------------------------------------------------

    models = build_models()

    validation_results = {}
    trained_models = {}

    for model_name, model in models.items():

        print("\n" + "=" * 60)
        print(f"TRAINING: {model_name}")
        print("=" * 60)

        model.fit(
            X_train,
            y_train,
        )

        validation_probabilities = (
            model.predict_proba(X_validation)[:, 1]
        )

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
            f"Validation AP: "
            f"{validation_metrics['average_precision']:.4f}"
        )

        print(
            f"Validation F1: "
            f"{validation_metrics['f1']:.4f}"
        )

        print(
            f"Validation recall: "
            f"{validation_metrics['recall']:.4f}"
        )

        print(
            f"Selected threshold: {threshold:.2f}"
        )

    # --------------------------------------------------------
    # 4. Select model using validation AP
    # --------------------------------------------------------

    selected_model_name = max(
        validation_results,
        key=lambda name: validation_results[name][
            "metrics"
        ]["average_precision"],
    )

    selected_model = trained_models[
        selected_model_name
    ]

    selected_threshold = validation_results[
        selected_model_name
    ]["threshold"]

    print("\n" + "=" * 72)
    print("MODEL SELECTION COMPLETED")
    print("=" * 72)

    print(f"Selected model: {selected_model_name}")

    print(f"Selected threshold: {selected_threshold:.2f}")

    print(
        "Selection criterion: validation average precision"
    )

    # --------------------------------------------------------
    # 5. Evaluate unseen test once
    # --------------------------------------------------------

    print("\n" + "=" * 72)
    print("UNSEEN TEST EVALUATION")
    print("=" * 72)

    test_probabilities = (
        selected_model.predict_proba(X_test)[:, 1]
    )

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

    shift_metrics = evaluate_by_shift(
        test,
        test_probabilities,
        selected_threshold,
    )

    print("\nOVERALL ROW-LEVEL METRICS")
    print("-" * 45)

    for key, value in test_metrics.items():
        print(f"{key}: {value}")

    print("\nOVERALL RUN-LEVEL METRICS")
    print("-" * 45)

    for key, value in run_metrics.items():
        print(f"{key}: {value}")

    print("\nDISTRIBUTION SHIFT RESULTS")
    print("-" * 72)

    for shift_type, result in shift_metrics.items():

        row = result["row_level"]
        run = result["run_level"]

        print(f"\n{shift_type}")

        print(
            f"  AP: {row['average_precision']:.4f} | "
            f"F1: {row['f1']:.4f} | "
            f"Recall: {row['recall']:.4f}"
        )

        print(
            f"  Failure detection: "
            f"{run['detected_failure_runs']}/"
            f"{run['failure_runs']}"
        )

        print(
            f"  Normal false alerts: "
            f"{run['false_alert_runs']}/"
            f"{run['normal_runs']}"
        )

        print(
            f"  Mean lead time: "
            f"{run['mean_lead_time_seconds']}"
        )

    # --------------------------------------------------------
    # 6. Save model and report
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = (
        MODEL_DIR
        / "failure_prediction_model.joblib"
    )

    report_path = (
        REPORT_DIR
        / "failure_prediction_robustness_evaluation.json"
    )

    joblib.dump(
        {
            "model": selected_model,
            "model_name": selected_model_name,
            "threshold": selected_threshold,
            "feature_columns": feature_columns,
            "experiment": "robustness_v1",
        },
        model_path,
    )

    report = {
        "experiment": "robustness_v1",

        "selected_model": selected_model_name,

        "selected_threshold": float(
            selected_threshold
        ),

        "selection_criterion": (
            "validation_average_precision"
        ),

        "feature_count": len(feature_columns),

        "feature_columns": feature_columns,

        "excluded_features": sorted(
            EXCLUDED_FEATURES
        ),

        "validation_results": validation_results,

        "unseen_test_metrics": test_metrics,

        "run_level_metrics": run_metrics,

        "shift_metrics": shift_metrics,

        "dataset_sizes": {
            "train": {
                "rows": int(len(train)),
                "runs": int(train["run_id"].nunique()),
            },
            "validation": {
                "rows": int(len(validation)),
                "runs": int(validation["run_id"].nunique()),
            },
            "unseen_test": {
                "rows": int(len(test)),
                "runs": int(test["run_id"].nunique()),
            },
        },

        "test_shift_types": sorted(
            test["shift_type"].dropna().unique().tolist()
        ),

        "notes": [
            "Model selection used validation data only.",
            "Threshold selection used validation data only.",
            "Unseen test data was not used for model selection.",
            "Simulator configuration and experiment metadata "
            "were excluded from model features.",
            "Evaluation uses synthetic simulated sensor data.",
            "Results do not establish real-world industrial performance.",
            "Run-level lead time is measured relative to the "
            "label failure onset, not the physical failure start.",
        ],
    }

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
        )

    print("\n" + "=" * 72)
    print("ROBUSTNESS EXPERIMENT ARTIFACTS SAVED")
    print("=" * 72)

    print(f"Model:  {model_path}")

    print(f"Report: {report_path}")

    print("\nROBUSTNESS TRAINING AND EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
