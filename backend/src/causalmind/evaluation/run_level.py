
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "run_id",
    "failure_mode",
    "time_seconds",
    "failure_active",
}


def evaluate_run_level(
    dataframe: pd.DataFrame,
    predictions: np.ndarray,
) -> dict[str, Any]:
    """
    Evaluate anomaly detection at the machine-run level.

    A failed run is detected when at least one predicted anomaly
    occurs at or after the ground-truth failure onset.

    Alarms before failure onset are tracked separately.
    Healthy runs are evaluated for false alarms.
    """

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame.")

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if dataframe.empty:
        raise ValueError("dataframe cannot be empty.")

    predictions = np.asarray(predictions)

    if predictions.ndim != 1:
        raise ValueError("predictions must be a one-dimensional array.")

    if len(predictions) != len(dataframe):
        raise ValueError(
            "Prediction count must match dataframe row count."
        )

    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("Predictions must contain only 0 and 1.")

    if dataframe[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError("Required columns cannot contain missing values.")

    if not np.isfinite(
        pd.to_numeric(dataframe["time_seconds"], errors="coerce")
    ).all():
        raise ValueError("time_seconds must contain finite numeric values.")

    if not dataframe["failure_active"].isin([True, False, 0, 1]).all():
        raise ValueError("failure_active must contain boolean values.")

    working = dataframe.copy()
    working["_prediction"] = predictions.astype(np.int8)

    run_results: list[dict[str, Any]] = []

    for run_id, run in working.groupby("run_id", sort=True):
        run = run.sort_values("time_seconds")

        if run["time_seconds"].duplicated().any():
            raise ValueError(
                f"Run {run_id} contains duplicate timestamps."
            )

        if run["failure_mode"].nunique() != 1:
            raise ValueError(
                f"Run {run_id} contains multiple failure modes."
            )

        failure_mode = str(run["failure_mode"].iloc[0])

        if not run["failure_active"].isin([True, False, 0, 1]).all():
            raise ValueError(
                f"Run {run_id} contains invalid failure_active values."
            )

        is_failure_run = failure_mode != "normal"

        alarm_times = run.loc[
            run["_prediction"] == 1,
            "time_seconds",
        ].to_numpy(dtype=float)

        if not is_failure_run:
            false_alarm_count = int(len(alarm_times))

            run_results.append(
                {
                    "run_id": str(run_id),
                    "failure_mode": failure_mode,
                    "run_type": "normal",
                    "false_alarm": false_alarm_count > 0,
                    "false_alarm_count": false_alarm_count,
                    "detected": None,
                    "detection_delay_seconds": None,
                    "pre_failure_alarm": False,
                }
            )
            continue

        active_times = run.loc[
            run["failure_active"].astype(bool),
            "time_seconds",
        ].to_numpy(dtype=float)

        if len(active_times) == 0:
            raise ValueError(
                f"Failure run {run_id} has no active failure onset."
            )

        onset_time = float(active_times.min())

        pre_failure_alarms = alarm_times[alarm_times < onset_time]
        post_onset_alarms = alarm_times[alarm_times >= onset_time]

        detected = len(post_onset_alarms) > 0

        detection_delay = (
            float(post_onset_alarms.min() - onset_time)
            if detected
            else None
        )

        run_results.append(
            {
                "run_id": str(run_id),
                "failure_mode": failure_mode,
                "run_type": "failure",
                "failure_onset_seconds": onset_time,
                "detected": detected,
                "detection_delay_seconds": detection_delay,
                "pre_failure_alarm": len(pre_failure_alarms) > 0,
                "pre_failure_alarm_count": int(
                    len(pre_failure_alarms)
                ),
                "false_alarm": False,
                "false_alarm_count": 0,
            }
        )

    results = pd.DataFrame(run_results)

    normal_runs = results[results["run_type"] == "normal"]
    failure_runs = results[results["run_type"] == "failure"]

    detected_runs = failure_runs[
        failure_runs["detected"] == True
    ]

    missed_runs = failure_runs[
        failure_runs["detected"] == False
    ]

    false_alarm_runs = normal_runs[
        normal_runs["false_alarm"] == True
    ]

    pre_failure_alarm_runs = failure_runs[
        failure_runs["pre_failure_alarm"] == True
    ]

    delays = detected_runs[
        "detection_delay_seconds"
    ].dropna().astype(float)

    return {
        "total_runs": int(len(results)),
        "failure_runs": int(len(failure_runs)),
        "detected_failure_runs": int(len(detected_runs)),
        "missed_failure_runs": int(len(missed_runs)),
        "event_detection_rate": (
            float(len(detected_runs) / len(failure_runs))
            if len(failure_runs)
            else None
        ),
        "mean_detection_delay_seconds": (
            float(delays.mean()) if len(delays) else None
        ),
        "median_detection_delay_seconds": (
            float(delays.median()) if len(delays) else None
        ),
        "normal_runs": int(len(normal_runs)),
        "false_alarm_runs": int(len(false_alarm_runs)),
        "normal_run_false_alarm_rate": (
            float(len(false_alarm_runs) / len(normal_runs))
            if len(normal_runs)
            else None
        ),
        "pre_failure_alarm_runs": int(
            len(pre_failure_alarm_runs)
        ),
        "per_run": (
            results.astype(object)
            .where(pd.notna(results), None)
            .to_dict(orient="records")
        ),
    }
