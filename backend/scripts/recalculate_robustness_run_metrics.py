
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "robustness_v1"
    / "unseen_test.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "robustness_v1"
    / "failure_prediction_model.joblib"
)

REPORT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "experiments"
    / "robustness_v1"
    / "failure_prediction_robustness_evaluation.json"
)

TARGET = "failure_prediction_label"


def calculate_corrected_run_metrics(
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
            TARGET,
        ]
    ].copy()

    evaluated["probability"] = probabilities

    evaluated["prediction"] = (
        evaluated["probability"] >= threshold
    ).astype(int)

    failure_runs = 0
    detected_failure_runs = 0
    missed_failure_runs = 0

    normal_runs = 0
    false_alert_normal_runs = 0

    failure_runs_with_out_of_window_alerts = 0
    out_of_window_alert_rows = 0

    lead_times = []

    for run_id, group in evaluated.groupby("run_id"):

        modes = group["failure_mode"].dropna().unique()

        if len(modes) != 1:
            raise ValueError(
                f"Inconsistent failure mode in run {run_id}"
            )

        failure_mode = modes[0]

        # Normal runs have no positive prediction window.
        if failure_mode == "normal":

            normal_runs += 1

            if group["prediction"].any():
                false_alert_normal_runs += 1

            continue

        failure_runs += 1

        # A valid detection must occur on a positive-label row.
        in_window_alerts = group[
            group[TARGET].eq(1)
            & group["prediction"].eq(1)
        ]

        # Predictions on negative-label rows in a failure run
        # are outside the defined prediction window.
        out_of_window_alerts = group[
            group[TARGET].eq(0)
            & group["prediction"].eq(1)
        ]

        out_of_window_alert_rows += len(
            out_of_window_alerts
        )

        if not out_of_window_alerts.empty:
            failure_runs_with_out_of_window_alerts += 1

        if in_window_alerts.empty:
            missed_failure_runs += 1
            continue

        detected_failure_runs += 1

        onset_values = (
            group["label_failure_onset_seconds"]
            .dropna()
            .unique()
        )

        if len(onset_values) != 1:
            raise ValueError(
                f"Invalid label onset for run {run_id}"
            )

        label_onset = float(onset_values[0])

        first_valid_alert_time = float(
            in_window_alerts["time_seconds"].min()
        )

        lead_time = (
            label_onset - first_valid_alert_time
        )

        if lead_time < 0 or lead_time > 300.0 + 1e-6:
            raise ValueError(
                f"Lead time outside 300-second horizon "
                f"for {run_id}: {lead_time}"
            )

        lead_times.append(lead_time)

    return {
        "evaluation_definition": (
            "A failure run is detected only if at least one "
            "predicted positive occurs on a positive-label row."
        ),

        "prediction_horizon_seconds": 300.0,

        "failure_runs": failure_runs,

        "detected_failure_runs": detected_failure_runs,

        "missed_failure_runs": missed_failure_runs,

        "failure_run_detection_rate": (
            detected_failure_runs / failure_runs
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

        "lead_time_measurements": len(lead_times),

        "normal_runs": normal_runs,

        "false_alert_normal_runs": (
            false_alert_normal_runs
        ),

        "false_alert_normal_run_rate": (
            false_alert_normal_runs / normal_runs
            if normal_runs
            else None
        ),

        "failure_runs_with_out_of_window_alerts": (
            failure_runs_with_out_of_window_alerts
        ),

        "failure_run_out_of_window_alert_rate": (
            failure_runs_with_out_of_window_alerts
            / failure_runs
            if failure_runs
            else None
        ),

        "out_of_window_alert_rows": (
            out_of_window_alert_rows
        ),
    }


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - CORRECTED RUN-LEVEL EVALUATION")
    print("=" * 72)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not REPORT_PATH.exists():
        raise FileNotFoundError(REPORT_PATH)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    threshold = float(bundle["threshold"])
    feature_columns = bundle["feature_columns"]

    dataframe = pd.read_csv(DATA_PATH)

    missing_features = (
        set(feature_columns) - set(dataframe.columns)
    )

    if missing_features:
        raise ValueError(
            f"Test dataset missing model features: "
            f"{missing_features}"
        )

    X_test = dataframe[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    print(f"\nModel: {bundle['model_name']}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Features: {len(feature_columns)}")
    print(f"Test rows: {len(dataframe):,}")
    print(f"Test runs: {dataframe['run_id'].nunique()}")

    print("\nGenerating test probabilities...")

    probabilities = model.predict_proba(X_test)[:, 1]

    print("Calculating corrected overall run-level metrics...")

    overall_metrics = calculate_corrected_run_metrics(
        dataframe,
        probabilities,
        threshold,
    )

    shift_metrics = {}

    for shift_type, group in dataframe.groupby("shift_type"):

        indices = group.index.to_numpy()

        # The original dataframe index is preserved by groupby.
        shift_probabilities = probabilities[indices]

        shift_metrics[str(shift_type)] = (
            calculate_corrected_run_metrics(
                group,
                shift_probabilities,
                threshold,
            )
        )

    with REPORT_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        report = json.load(file)

    report["run_level_metrics"] = overall_metrics

    report["run_level_evaluation_definition"] = (
        "Corrected: a failure run is detected only when "
        "a predicted positive occurs within the 300-second "
        "positive-label window. Predictions outside this "
        "window are separately counted."
    )

    for shift_type, metrics in shift_metrics.items():

        report["shift_metrics"][shift_type][
            "run_level"
        ] = metrics

    report["run_level_metrics_corrected"] = True

    with REPORT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
        )

    print("\n" + "=" * 72)
    print("CORRECTED OVERALL RUN-LEVEL RESULTS")
    print("=" * 72)

    for key, value in overall_metrics.items():
        print(f"{key}: {value}")

    print("\n" + "=" * 72)
    print("CORRECTED SHIFT-WISE RUN-LEVEL RESULTS")
    print("=" * 72)

    for shift_type, metrics in shift_metrics.items():

        print(f"\n{shift_type}")

        print(
            f"  Detection: "
            f"{metrics['detected_failure_runs']}/"
            f"{metrics['failure_runs']}"
        )

        print(
            f"  Missed: {metrics['missed_failure_runs']}"
        )

        print(
            f"  Mean valid lead time: "
            f"{metrics['mean_lead_time_seconds']}"
        )

        print(
            f"  Normal false-alert runs: "
            f"{metrics['false_alert_normal_runs']}/"
            f"{metrics['normal_runs']}"
        )

        print(
            f"  Failure runs with out-of-window alerts: "
            f"{metrics['failure_runs_with_out_of_window_alerts']}"
        )

    print("\nUpdated report:")
    print(REPORT_PATH)

    print("\nCorrected evaluation completed.")


if __name__ == "__main__":
    main()
