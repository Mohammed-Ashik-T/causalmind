
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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

OUTPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "experiments"
    / "robustness_v1"
    / "alert_timing_diagnostics.json"
)

TARGET = "failure_prediction_label"
HORIZON_SECONDS = 300.0

REQUIRED_COLUMNS = [
    "run_id",
    "time_seconds",
    "failure_mode",
    "shift_type",
    "label_failure_onset_seconds",
    TARGET,
]


def safe_mean(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.mean(values))


def safe_median(values: list[float]) -> float | None:
    if not values:
        return None
    return float(np.median(values))


def diagnose_runs(
    dataframe: pd.DataFrame,
    group_name: str,
) -> dict[str, Any]:

    total_runs = 0
    failure_runs = 0
    normal_runs = 0

    early_warning_runs = 0
    valid_prediction_runs = 0
    late_alert_runs = 0
    boundary_runs = 0

    normal_false_alert_runs = 0

    early_alert_rows = 0
    valid_alert_rows = 0
    late_alert_rows = 0
    boundary_alert_rows = 0
    normal_alert_rows = 0

    early_lead_times: list[float] = []
    valid_lead_times: list[float] = []
    late_delay_times: list[float] = []

    run_details: list[dict[str, Any]] = []

    for run_id, group in dataframe.groupby("run_id"):

        total_runs += 1

        modes = group["failure_mode"].dropna().unique()

        if len(modes) != 1:
            raise ValueError(
                f"Inconsistent failure mode in run {run_id}"
            )

        failure_mode = str(modes[0])

        shifts = group["shift_type"].dropna().unique()

        if len(shifts) != 1:
            raise ValueError(
                f"Inconsistent shift type in run {run_id}"
            )

        shift_type = str(shifts[0])

        group = group.sort_values("time_seconds").copy()

        predictions = group["prediction"].eq(1)

        predicted_rows = group[predictions]

        detail: dict[str, Any] = {
            "run_id": str(run_id),
            "failure_mode": failure_mode,
            "shift_type": shift_type,
            "predicted_alert_rows": int(len(predicted_rows)),
        }

        # Normal runs have no failure onset or prediction window.
        if failure_mode == "normal":

            normal_runs += 1

            if not predicted_rows.empty:
                normal_false_alert_runs += 1
                normal_alert_rows += len(predicted_rows)

            detail.update({
                "run_type": "normal",
                "has_false_alert": bool(
                    not predicted_rows.empty
                ),
                "early_alert_rows": 0,
                "valid_alert_rows": 0,
                "late_alert_rows": 0,
                "boundary_alert_rows": 0,
            })

            run_details.append(detail)
            continue

        failure_runs += 1

        onset_values = (
            group["label_failure_onset_seconds"]
            .dropna()
            .unique()
        )

        if len(onset_values) != 1:
            raise ValueError(
                f"Invalid label onset for run {run_id}"
            )

        onset = float(onset_values[0])
        earliest_positive_time = onset - HORIZON_SECONDS

        # The target label is authoritative for valid predictions.
        valid_alerts = predicted_rows[
            predicted_rows[TARGET].eq(1)
        ]

        negative_alerts = predicted_rows[
            predicted_rows[TARGET].eq(0)
        ]

        # Separate negative-label alerts by their position
        # relative to the expected prediction window.
        early_alerts = negative_alerts[
            negative_alerts["time_seconds"]
            < earliest_positive_time - 1e-6
        ]

        late_alerts = negative_alerts[
            negative_alerts["time_seconds"]
            >= onset - 1e-6
        ]

        # This catches unexpected label/timestamp disagreement
        # instead of silently assigning it to early or late.
        boundary_alerts = negative_alerts[
            ~negative_alerts.index.isin(early_alerts.index)
            & ~negative_alerts.index.isin(late_alerts.index)
        ]

        early_count = len(early_alerts)
        valid_count = len(valid_alerts)
        late_count = len(late_alerts)
        boundary_count = len(boundary_alerts)

        early_alert_rows += early_count
        valid_alert_rows += valid_count
        late_alert_rows += late_count
        boundary_alert_rows += boundary_count

        if early_count:
            early_warning_runs += 1

        if valid_count:
            valid_prediction_runs += 1

        if late_count:
            late_alert_runs += 1

        if boundary_count:
            boundary_runs += 1

        # Early-warning lead time is measured from the first
        # early alert to the label onset.
        first_early_time = None
        early_lead = None

        if early_count:
            first_early_time = float(
                early_alerts["time_seconds"].min()
            )
            early_lead = onset - first_early_time
            early_lead_times.append(early_lead)

        # For valid predictions, use the earliest positive alert.
        first_valid_time = None
        valid_lead = None

        if valid_count:
            first_valid_time = float(
                valid_alerts["time_seconds"].min()
            )
            valid_lead = onset - first_valid_time

            if not (
                -1e-6
                <= valid_lead
                <= HORIZON_SECONDS + 1e-6
            ):
                raise ValueError(
                    f"Invalid valid-prediction lead time "
                    f"for {run_id}: {valid_lead}"
                )

            valid_lead_times.append(valid_lead)

        # Late delay is measured from label onset.
        first_late_time = None
        late_delay = None

        if late_count:
            first_late_time = float(
                late_alerts["time_seconds"].min()
            )
            late_delay = first_late_time - onset
            late_delay_times.append(late_delay)

        detail.update({
            "run_type": "failure",
            "label_onset_seconds": onset,
            "positive_window_start_seconds": (
                earliest_positive_time
            ),
            "early_alert_rows": early_count,
            "valid_alert_rows": valid_count,
            "late_alert_rows": late_count,
            "boundary_alert_rows": boundary_count,
            "first_early_alert_seconds": first_early_time,
            "first_early_warning_lead_seconds": early_lead,
            "first_valid_alert_seconds": first_valid_time,
            "first_valid_prediction_lead_seconds": valid_lead,
            "first_late_alert_seconds": first_late_time,
            "first_late_alert_delay_seconds": late_delay,
        })

        run_details.append(detail)

    return {
        "group": group_name,
        "total_runs": total_runs,
        "failure_runs": failure_runs,
        "normal_runs": normal_runs,

        "early_warning_runs": early_warning_runs,
        "early_warning_run_rate": (
            early_warning_runs / failure_runs
            if failure_runs else None
        ),

        "valid_prediction_runs": valid_prediction_runs,
        "valid_prediction_run_rate": (
            valid_prediction_runs / failure_runs
            if failure_runs else None
        ),

        "late_alert_runs": late_alert_runs,
        "late_alert_run_rate": (
            late_alert_runs / failure_runs
            if failure_runs else None
        ),

        "boundary_runs": boundary_runs,

        "normal_false_alert_runs": normal_false_alert_runs,
        "normal_false_alert_run_rate": (
            normal_false_alert_runs / normal_runs
            if normal_runs else None
        ),

        "early_alert_rows": early_alert_rows,
        "valid_alert_rows": valid_alert_rows,
        "late_alert_rows": late_alert_rows,
        "boundary_alert_rows": boundary_alert_rows,
        "normal_alert_rows": normal_alert_rows,

        "mean_early_warning_lead_seconds": safe_mean(
            early_lead_times
        ),
        "median_early_warning_lead_seconds": safe_median(
            early_lead_times
        ),

        "mean_valid_prediction_lead_seconds": safe_mean(
            valid_lead_times
        ),
        "median_valid_prediction_lead_seconds": safe_median(
            valid_lead_times
        ),

        "mean_late_alert_delay_seconds": safe_mean(
            late_delay_times
        ),
        "median_late_alert_delay_seconds": safe_median(
            late_delay_times
        ),

        "run_details": run_details,
    }


def print_summary(
    title: str,
    metrics: dict[str, Any],
) -> None:

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

    print(
        f"Failure runs: "
        f"{metrics['failure_runs']}"
    )

    print(
        f"Early-warning runs: "
        f"{metrics['early_warning_runs']}/"
        f"{metrics['failure_runs']}"
    )

    print(
        f"Valid-prediction runs: "
        f"{metrics['valid_prediction_runs']}/"
        f"{metrics['failure_runs']}"
    )

    print(
        f"Late-alert runs: "
        f"{metrics['late_alert_runs']}/"
        f"{metrics['failure_runs']}"
    )

    print(
        f"Boundary runs: "
        f"{metrics['boundary_runs']}"
    )

    print(
        f"Normal false-alert runs: "
        f"{metrics['normal_false_alert_runs']}/"
        f"{metrics['normal_runs']}"
    )

    print("\nAlert rows:")
    print(f"  Early: {metrics['early_alert_rows']}")
    print(f"  Valid: {metrics['valid_alert_rows']}")
    print(f"  Late: {metrics['late_alert_rows']}")
    print(f"  Boundary: {metrics['boundary_alert_rows']}")
    print(f"  Normal: {metrics['normal_alert_rows']}")

    print("\nLead / delay timing:")
    print(
        f"  Mean early-warning lead: "
        f"{metrics['mean_early_warning_lead_seconds']}"
    )
    print(
        f"  Mean valid-prediction lead: "
        f"{metrics['mean_valid_prediction_lead_seconds']}"
    )
    print(
        f"  Mean late-alert delay: "
        f"{metrics['mean_late_alert_delay_seconds']}"
    )


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - ALERT TIMING DIAGNOSTICS")
    print("=" * 72)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    bundle = joblib.load(MODEL_PATH)
    dataframe = pd.read_csv(DATA_PATH)

    missing_columns = (
        set(REQUIRED_COLUMNS) - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Dataset missing required columns: "
            f"{sorted(missing_columns)}"
        )

    feature_columns = bundle["feature_columns"]
    threshold = float(bundle["threshold"])
    model = bundle["model"]

    missing_features = (
        set(feature_columns) - set(dataframe.columns)
    )

    if missing_features:
        raise ValueError(
            f"Dataset missing model features: "
            f"{sorted(missing_features)}"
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

    print("\nGenerating probabilities...")

    dataframe["probability"] = (
        model.predict_proba(X_test)[:, 1]
    )

    dataframe["prediction"] = (
        dataframe["probability"] >= threshold
    ).astype(int)

    print("Classifying alert timing...")

    overall = diagnose_runs(
        dataframe,
        "overall",
    )

    by_shift = {}

    for shift_type, group in dataframe.groupby("shift_type"):

        by_shift[str(shift_type)] = diagnose_runs(
            group,
            str(shift_type),
        )

    by_failure_mode = {}

    for failure_mode, group in dataframe.groupby("failure_mode"):

        by_failure_mode[str(failure_mode)] = diagnose_runs(
            group,
            str(failure_mode),
        )

    by_shift_and_mode = {}

    for (shift_type, failure_mode), group in dataframe.groupby(
        ["shift_type", "failure_mode"]
    ):

        key = f"{shift_type}__{failure_mode}"

        by_shift_and_mode[key] = diagnose_runs(
            group,
            key,
        )

    report = {
        "experiment": "robustness_v1",
        "diagnostic": "alert_timing",
        "model_name": str(bundle["model_name"]),
        "threshold": threshold,
        "feature_count": len(feature_columns),
        "prediction_horizon_seconds": HORIZON_SECONDS,
        "test_rows": len(dataframe),
        "test_runs": int(dataframe["run_id"].nunique()),

        "classification_definition": {
            "early_warning": (
                "Predicted positive on a negative-label row "
                "strictly earlier than onset minus 300 seconds."
            ),
            "valid_prediction": (
                "Predicted positive on a positive-label row."
            ),
            "late_alert": (
                "Predicted positive on a negative-label row "
                "at or after label onset."
            ),
            "boundary_or_inconsistent": (
                "Predicted positive on a negative-label row "
                "that is neither early nor late by timestamp."
            ),
            "normal_false_alert": (
                "Any predicted positive in a normal run."
            ),
        },

        "overall": overall,
        "by_shift": by_shift,
        "by_failure_mode": by_failure_mode,
        "by_shift_and_failure_mode": by_shift_and_mode,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
        )

    print_summary(
        "OVERALL ALERT TIMING",
        overall,
    )

    print("\n" + "=" * 72)
    print("SHIFT-WISE ALERT TIMING")
    print("=" * 72)

    for shift_type, metrics in by_shift.items():

        print(f"\n{shift_type}")

        print(
            f"  Early-warning runs: "
            f"{metrics['early_warning_runs']}/"
            f"{metrics['failure_runs']}"
        )

        print(
            f"  Valid-prediction runs: "
            f"{metrics['valid_prediction_runs']}/"
            f"{metrics['failure_runs']}"
        )

        print(
            f"  Late-alert runs: "
            f"{metrics['late_alert_runs']}/"
            f"{metrics['failure_runs']}"
        )

        print(
            f"  Early alert rows: "
            f"{metrics['early_alert_rows']}"
        )

        print(
            f"  Late alert rows: "
            f"{metrics['late_alert_rows']}"
        )

        print(
            f"  Mean early lead: "
            f"{metrics['mean_early_warning_lead_seconds']}"
        )

    print("\n" + "=" * 72)
    print("FAILURE-MODE ALERT TIMING")
    print("=" * 72)

    for failure_mode, metrics in by_failure_mode.items():

        print(f"\n{failure_mode}")

        print(
            f"  Early: {metrics['early_warning_runs']}/"
            f"{metrics['failure_runs']}"
        )

        print(
            f"  Valid: {metrics['valid_prediction_runs']}/"
            f"{metrics['failure_runs']}"
        )

        print(
            f"  Late: {metrics['late_alert_runs']}/"
            f"{metrics['failure_runs']}"
        )

    print("\nDiagnostic saved:")
    print(OUTPUT_PATH)

    print("\nAlert timing diagnostics completed.")


if __name__ == "__main__":
    main()
