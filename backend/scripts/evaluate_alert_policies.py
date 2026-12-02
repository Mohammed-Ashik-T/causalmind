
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
    / "alert_policy_evaluation.json"
)

TARGET = "failure_prediction_label"
HORIZON_SECONDS = 300.0
PERSISTENCE_SECONDS = [1, 5, 10, 30]


def get_sample_interval(group: pd.DataFrame) -> float:

    timestamps = np.sort(
        group["time_seconds"].dropna().unique()
    )

    differences = np.diff(timestamps)
    differences = differences[differences > 0]

    if len(differences) == 0:
        raise ValueError(
            f"Cannot infer sample interval for {group['run_id'].iloc[0]}"
        )

    return float(np.median(differences))


def apply_persistence_policy(
    group: pd.DataFrame,
    persistence_seconds: int,
    sample_interval: float,
) -> pd.DataFrame:

    group = group.sort_values(
        "time_seconds"
    ).copy()

    raw_predictions = group["prediction"].to_numpy(
        dtype=int
    )

    timestamps = group["time_seconds"].to_numpy(
        dtype=float
    )

    required_samples = max(
        1,
        int(np.ceil(
            persistence_seconds / sample_interval - 1e-9
        )),
    )

    policy_predictions = np.zeros(
        len(group),
        dtype=int,
    )

    consecutive = 0

    for index, prediction in enumerate(raw_predictions):

        if prediction == 1:

            # Reset if observations are not consecutive.
            if index > 0:
                gap = timestamps[index] - timestamps[index - 1]

                if gap > sample_interval * 1.5:
                    consecutive = 0

            consecutive += 1

        else:
            consecutive = 0

        if consecutive >= required_samples:
            policy_predictions[index] = 1

    group["policy_prediction"] = policy_predictions

    return group


def calculate_episode_count(
    group: pd.DataFrame,
    sample_interval: float,
) -> int:

    alerts = group[
        group["policy_prediction"].eq(1)
    ].sort_values("time_seconds")

    if alerts.empty:
        return 0

    timestamps = alerts["time_seconds"].to_numpy(
        dtype=float
    )

    gaps = np.diff(timestamps)

    return int(
        1 + np.sum(
            gaps > sample_interval * 1.5
        )
    )


def evaluate_policy(
    dataframe: pd.DataFrame,
    persistence_seconds: int,
    group_name: str,
) -> dict[str, Any]:

    total_runs = 0
    failure_runs = 0
    normal_runs = 0

    detected_failure_runs = 0
    missed_failure_runs = 0

    false_alert_normal_runs = 0

    early_warning_runs = 0
    valid_prediction_runs = 0

    raw_detected_runs = 0

    first_alert_times = []
    raw_first_alert_times = []
    lead_times = []
    detection_delays = []

    total_policy_alert_rows = 0
    total_raw_alert_rows = 0
    total_policy_episodes = 0

    run_details = []

    for run_id, original_group in dataframe.groupby("run_id"):

        total_runs += 1

        group = original_group.sort_values(
            "time_seconds"
        ).copy()

        modes = group["failure_mode"].dropna().unique()

        if len(modes) != 1:
            raise ValueError(
                f"Inconsistent failure mode in {run_id}"
            )

        failure_mode = str(modes[0])

        sample_interval = get_sample_interval(group)

        raw_alerts = group[
            group["prediction"].eq(1)
        ]

        total_raw_alert_rows += len(raw_alerts)

        group = apply_persistence_policy(
            group,
            persistence_seconds,
            sample_interval,
        )

        policy_alerts = group[
            group["policy_prediction"].eq(1)
        ]

        total_policy_alert_rows += len(policy_alerts)

        episode_count = calculate_episode_count(
            group,
            sample_interval,
        )

        total_policy_episodes += episode_count

        detail = {
            "run_id": str(run_id),
            "failure_mode": failure_mode,
            "policy_alert_rows": int(len(policy_alerts)),
            "raw_alert_rows": int(len(raw_alerts)),
            "policy_episode_count": episode_count,
        }

        if failure_mode == "normal":

            normal_runs += 1

            false_alert = not policy_alerts.empty

            if false_alert:
                false_alert_normal_runs += 1

            detail["false_alert_normal_run"] = bool(
                false_alert
            )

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
                f"Invalid label onset in {run_id}"
            )

        onset = float(onset_values[0])
        window_start = onset - HORIZON_SECONDS

        raw_valid_alerts = group[
            group["prediction"].eq(1)
            & group[TARGET].eq(1)
        ]

        if not raw_valid_alerts.empty:
            raw_detected_runs += 1

        early_alerts = policy_alerts[
            policy_alerts["time_seconds"]
            < window_start - 1e-6
        ]

        valid_alerts = policy_alerts[
            policy_alerts[TARGET].eq(1)
        ]

        first_policy_alert = None
        first_raw_alert = None
        valid_lead = None
        detection_delay = None

        if not raw_alerts.empty:
            first_raw_alert = float(
                raw_alerts["time_seconds"].min()
            )

        if not policy_alerts.empty:

            first_policy_alert = float(
                policy_alerts["time_seconds"].min()
            )

            first_alert_times.append(
                first_policy_alert
            )

        if not early_alerts.empty:
            early_warning_runs += 1

        if not valid_alerts.empty:

            valid_prediction_runs += 1
            detected_failure_runs += 1

            first_valid = float(
                valid_alerts["time_seconds"].min()
            )

            valid_lead = onset - first_valid

            if not (
                -1e-6
                <= valid_lead
                <= HORIZON_SECONDS + 1e-6
            ):
                raise ValueError(
                    f"Invalid lead time for {run_id}: {valid_lead}"
                )

            lead_times.append(valid_lead)

            # Compare first valid detection with the original
            # immediate policy's first valid detection.
            if not raw_valid_alerts.empty:

                raw_first_valid = float(
                    raw_valid_alerts["time_seconds"].min()
                )

                detection_delay = (
                    first_valid - raw_first_valid
                )

                detection_delays.append(
                    detection_delay
                )

        else:
            missed_failure_runs += 1

        if first_raw_alert is not None:
            raw_first_alert_times.append(
                first_raw_alert
            )

        detail.update({
            "label_onset_seconds": onset,
            "positive_window_start_seconds": window_start,
            "first_raw_alert_seconds": first_raw_alert,
            "first_policy_alert_seconds": first_policy_alert,
            "valid_prediction": bool(
                not valid_alerts.empty
            ),
            "early_warning": bool(
                not early_alerts.empty
            ),
            "valid_prediction_lead_seconds": valid_lead,
            "detection_delay_seconds": detection_delay,
        })

        run_details.append(detail)

    return {
        "group": group_name,
        "persistence_seconds": persistence_seconds,
        "total_runs": total_runs,
        "failure_runs": failure_runs,
        "normal_runs": normal_runs,

        "raw_detected_failure_runs": raw_detected_runs,

        "detected_failure_runs": detected_failure_runs,
        "missed_failure_runs": missed_failure_runs,

        "failure_run_detection_rate": (
            detected_failure_runs / failure_runs
            if failure_runs else None
        ),

        "normal_false_alert_runs": false_alert_normal_runs,

        "normal_false_alert_run_rate": (
            false_alert_normal_runs / normal_runs
            if normal_runs else None
        ),

        "early_warning_runs": early_warning_runs,

        "early_warning_run_rate": (
            early_warning_runs / failure_runs
            if failure_runs else None
        ),

        "valid_prediction_runs": valid_prediction_runs,

        "mean_valid_prediction_lead_seconds": (
            float(np.mean(lead_times))
            if lead_times else None
        ),

        "median_valid_prediction_lead_seconds": (
            float(np.median(lead_times))
            if lead_times else None
        ),

        "mean_detection_delay_seconds": (
            float(np.mean(detection_delays))
            if detection_delays else None
        ),

        "total_raw_alert_rows": total_raw_alert_rows,
        "total_policy_alert_rows": total_policy_alert_rows,
        "total_policy_episodes": total_policy_episodes,

        "mean_first_alert_time_seconds": (
            float(np.mean(first_alert_times))
            if first_alert_times else None
        ),

        "run_details": run_details,
    }


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - ALERT POLICY EVALUATION")
    print("=" * 72)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    bundle = joblib.load(MODEL_PATH)
    dataframe = pd.read_csv(DATA_PATH)

    required_columns = {
        "run_id",
        "time_seconds",
        "failure_mode",
        "shift_type",
        "label_failure_onset_seconds",
        TARGET,
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    feature_columns = bundle["feature_columns"]

    missing_features = (
        set(feature_columns) - set(dataframe.columns)
    )

    if missing_features:
        raise ValueError(
            f"Missing model features: {sorted(missing_features)}"
        )

    X_test = dataframe[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    threshold = float(bundle["threshold"])

    print(f"\nModel: {bundle['model_name']}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Features: {len(feature_columns)}")
    print(f"Test rows: {len(dataframe):,}")
    print(f"Test runs: {dataframe['run_id'].nunique()}")

    print("\nGenerating raw probabilities...")

    probabilities = bundle["model"].predict_proba(
        X_test
    )[:, 1]

    dataframe["probability"] = probabilities

    dataframe["prediction"] = (
        probabilities >= threshold
    ).astype(int)

    policy_results = {}

    for persistence_seconds in PERSISTENCE_SECONDS:

        print(
            f"\nEvaluating {persistence_seconds}-second policy..."
        )

        overall = evaluate_policy(
            dataframe,
            persistence_seconds,
            "overall",
        )

        by_shift = {}

        for shift_type, group in dataframe.groupby(
            "shift_type"
        ):

            by_shift[str(shift_type)] = evaluate_policy(
                group,
                persistence_seconds,
                str(shift_type),
            )

        by_failure_mode = {}

        for failure_mode, group in dataframe.groupby(
            "failure_mode"
        ):

            by_failure_mode[str(failure_mode)] = evaluate_policy(
                group,
                persistence_seconds,
                str(failure_mode),
            )

        policy_results[str(persistence_seconds)] = {
            "overall": overall,
            "by_shift": by_shift,
            "by_failure_mode": by_failure_mode,
        }

        print(
            f"  Failure detection: "
            f"{overall['detected_failure_runs']}/"
            f"{overall['failure_runs']}"
        )

        print(
            f"  Normal false alerts: "
            f"{overall['normal_false_alert_runs']}/"
            f"{overall['normal_runs']}"
        )

        print(
            f"  Early-warning runs: "
            f"{overall['early_warning_runs']}/"
            f"{overall['failure_runs']}"
        )

        print(
            f"  Mean valid lead: "
            f"{overall['mean_valid_prediction_lead_seconds']}"
        )

        print(
            f"  Mean detection delay: "
            f"{overall['mean_detection_delay_seconds']}"
        )

        print(
            f"  Policy alert rows: "
            f"{overall['total_policy_alert_rows']}"
        )

        print(
            f"  Policy episodes: "
            f"{overall['total_policy_episodes']}"
        )

    report = {
        "experiment": "robustness_v1",
        "diagnostic": "alert_policy_comparison",
        "model_name": str(bundle["model_name"]),
        "threshold": threshold,
        "prediction_horizon_seconds": HORIZON_SECONDS,

        "policy_definition": (
            "A policy alert is activated only after the "
            "specified number of consecutive positive "
            "model predictions. A negative prediction "
            "resets the consecutive counter."
        ),

        "persistence_policies_seconds": PERSISTENCE_SECONDS,
        "results": policy_results,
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

    print("\n" + "=" * 72)
    print("POLICY COMPARISON")
    print("=" * 72)

    print(
        f"{'Policy':<12}"
        f"{'Detected':<14}"
        f"{'False normal':<16}"
        f"{'Early':<12}"
        f"{'Mean lead':<14}"
        f"{'Delay':<12}"
    )

    for policy, result in policy_results.items():

        metrics = result["overall"]

        lead = metrics["mean_valid_prediction_lead_seconds"]
        delay = metrics["mean_detection_delay_seconds"]

        print(
            f"{policy + ' sec':<12}"
            f"{metrics['detected_failure_runs']}/"
            f"{metrics['failure_runs']:<11}"
            f"{metrics['normal_false_alert_runs']}/"
            f"{metrics['normal_runs']:<13}"
            f"{metrics['early_warning_runs']}/"
            f"{metrics['failure_runs']:<9}"
            f"{lead if lead is not None else 'N/A':<14}"
            f"{delay if delay is not None else 'N/A':<12}"
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nAlert policy evaluation completed.")


if __name__ == "__main__":
    main()
