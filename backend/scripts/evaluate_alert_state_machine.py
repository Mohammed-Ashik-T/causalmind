
from __future__ import annotations

import json
from collections import deque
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
    / "alert_state_machine_evaluation.json"
)

TARGET = "failure_prediction_label"

ACTIVATION_REQUIRED = 5
ACTIVATION_WINDOW = 7

PREDICTION_HORIZON_SECONDS = 300.0
TIMESTAMP_TOLERANCE = 1.5

RECOVERY_POLICIES = {
    "recovery_5": 5,
    "recovery_10": 10,
}


def get_sample_interval(dataframe: pd.DataFrame) -> float:
    timestamps = np.sort(
        dataframe["time_seconds"].dropna().unique()
    )

    if len(timestamps) < 2:
        return 1.0

    differences = np.diff(timestamps)
    differences = differences[differences > 0]

    if len(differences) == 0:
        return 1.0

    return float(np.median(differences))


def apply_alert_state_machine(
    dataframe: pd.DataFrame,
    raw_predictions: np.ndarray,
    recovery_required: int,
    sample_interval: float,
) -> dict[str, Any]:
    """
    Latched alert state machine.

    NORMAL:
        Wait for 5 positive predictions within 7 observations.

    ACTIVE:
        Alert remains active.

    RECOVERY_PENDING:
        Alert remains active while consecutive negative
        predictions accumulate.

    Return to NORMAL after the configured number of
    consecutive negative predictions.

    Missing timestamp intervals reset activation and
    recovery counters. Existing active alerts remain
    latched across telemetry gaps.
    """

    ordered = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    predictions = np.asarray(
        raw_predictions,
        dtype=int,
    )

    if len(ordered) != len(predictions):
        raise ValueError(
            "Prediction count does not match dataframe rows."
        )

    timestamps = ordered["time_seconds"].to_numpy()

    alert_output = np.zeros(
        len(predictions),
        dtype=int,
    )

    state_history = []

    activation_history = deque(
        maxlen=ACTIVATION_WINDOW
    )

    state = "NORMAL"
    negative_count = 0

    activations = 0
    deactivations = 0
    recovery_events = 0
    interrupted_recovery_events = 0

    activation_indices = []
    recovery_indices = []

    for index, prediction in enumerate(predictions):

        if index > 0:
            gap = (
                timestamps[index]
                - timestamps[index - 1]
            )

            if (
                gap
                > TIMESTAMP_TOLERANCE * sample_interval
            ):
                activation_history.clear()
                negative_count = 0

                if state == "RECOVERY_PENDING":
                    state = "ACTIVE"

        if state == "NORMAL":

            activation_history.append(
                int(prediction)
            )

            if (
                len(activation_history) == ACTIVATION_WINDOW
                and sum(activation_history)
                >= ACTIVATION_REQUIRED
            ):
                state = "ACTIVE"

                activations += 1
                activation_indices.append(index)

                activation_history.clear()

        elif state == "ACTIVE":

            if prediction == 0:
                state = "RECOVERY_PENDING"
                negative_count = 1

        elif state == "RECOVERY_PENDING":

            if prediction == 1:
                state = "ACTIVE"
                negative_count = 0

                interrupted_recovery_events += 1

            else:
                negative_count += 1

                if negative_count >= recovery_required:
                    state = "NORMAL"

                    deactivations += 1
                    recovery_events += 1

                    recovery_indices.append(index)

                    negative_count = 0
                    activation_history.clear()

        alert_output[index] = (
            0 if state == "NORMAL" else 1
        )

        state_history.append(state)

    return {
        "alerts": alert_output,
        "states": state_history,
        "activations": activations,
        "deactivations": deactivations,
        "recovery_events": recovery_events,
        "interrupted_recovery_events": (
            interrupted_recovery_events
        ),
        "activation_indices": activation_indices,
        "recovery_indices": recovery_indices,
    }


def calculate_episodes(
    dataframe: pd.DataFrame,
    alerts: np.ndarray,
    sample_interval: float,
) -> list[dict[str, Any]]:

    ordered = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    timestamps = ordered["time_seconds"].to_numpy()

    if len(timestamps) != len(alerts):
        raise ValueError(
            "Alert count does not match dataframe rows."
        )

    episodes = []

    start_time = None
    end_time = None
    active_samples = 0

    def close_episode():

        nonlocal start_time
        nonlocal end_time
        nonlocal active_samples

        if start_time is None:
            return

        duration = (
            end_time - start_time + sample_interval
        )

        episodes.append(
            {
                "start_seconds": float(start_time),
                "end_seconds": float(end_time),
                "duration_seconds": float(duration),
                "active_samples": int(active_samples),
            }
        )

        start_time = None
        end_time = None
        active_samples = 0

    for index, alert in enumerate(alerts):

        if index > 0:
            gap = timestamps[index] - timestamps[index - 1]

            if (
                gap
                > TIMESTAMP_TOLERANCE * sample_interval
            ):
                close_episode()

        if alert == 1:

            if start_time is None:
                start_time = float(timestamps[index])

            end_time = float(timestamps[index])
            active_samples += 1

        else:
            close_episode()

    close_episode()

    return episodes


def get_failure_onset(
    ordered: pd.DataFrame,
) -> float:
    """
    Obtain the event onset from the run metadata.

    failure_active is not used because it is zero throughout
    the prepared robustness_v1 dataset.

    label_failure_onset_seconds represents the event boundary
    used when constructing the future-failure prediction labels.
    """

    onset_values = pd.to_numeric(
        ordered["label_failure_onset_seconds"],
        errors="coerce",
    ).dropna().unique()

    if len(onset_values) != 1:
        raise ValueError(
            "Expected exactly one valid "
            "label_failure_onset_seconds value per run. "
            f"Found: {onset_values}"
        )

    onset = float(onset_values[0])

    if not np.isfinite(onset):
        raise ValueError(
            "Failure onset must be a finite timestamp."
        )

    return onset


def evaluate_run(
    dataframe: pd.DataFrame,
    raw_predictions: np.ndarray,
    recovery_required: int,
) -> dict[str, Any]:

    ordered = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    raw_predictions = np.asarray(
        raw_predictions,
        dtype=int,
    )

    if len(ordered) != len(raw_predictions):
        raise ValueError(
            "Prediction count does not match run rows."
        )

    sample_interval = get_sample_interval(ordered)

    state_result = apply_alert_state_machine(
        ordered,
        raw_predictions,
        recovery_required,
        sample_interval,
    )

    alerts = state_result["alerts"]

    episodes = calculate_episodes(
        ordered,
        alerts,
        sample_interval,
    )

    timestamps = ordered["time_seconds"].to_numpy()

    target = (
        ordered[TARGET]
        .to_numpy()
        .astype(int)
    )

    failure_mode = str(
        ordered["failure_mode"].iloc[0]
    )

    failure_run = failure_mode != "normal"
    normal_run = failure_mode == "normal"

    if ordered["failure_mode"].nunique() != 1:
        raise ValueError(
            "A run contains multiple failure_mode values."
        )

    if failure_run and target.sum() == 0:
        raise ValueError(
            f"Failure scenario {ordered['run_id'].iloc[0]} "
            "has no positive prediction labels."
        )

    if normal_run and target.sum() != 0:
        raise ValueError(
            f"Normal scenario {ordered['run_id'].iloc[0]} "
            "contains positive prediction labels."
        )

    valid_alert_indices = np.where(
        (alerts == 1) & (target == 1)
    )[0]

    raw_valid_indices = np.where(
        (raw_predictions == 1) & (target == 1)
    )[0]

    early_alert_indices = np.array(
        [],
        dtype=int,
    )

    lead_time = None
    detection_delay = None

    if failure_run:

        failure_onset = get_failure_onset(ordered)

        window_start = (
            failure_onset
            - PREDICTION_HORIZON_SECONDS
        )

        early_alert_indices = np.where(
            (alerts == 1)
            & (timestamps < window_start)
        )[0]

        detected = len(valid_alert_indices) > 0

        if detected:

            first_valid_index = valid_alert_indices[0]

            first_valid_time = float(
                timestamps[first_valid_index]
            )

            lead_time = (
                failure_onset - first_valid_time
            )

            if len(raw_valid_indices) > 0:

                first_raw_time = float(
                    timestamps[raw_valid_indices[0]]
                )

                detection_delay = (
                    first_valid_time - first_raw_time
                )

    else:
        detected = False

    false_alert = bool(
        normal_run and np.any(alerts == 1)
    )

    durations = [
        episode["duration_seconds"]
        for episode in episodes
    ]

    return {
        "run_id": str(
            ordered["run_id"].iloc[0]
        ),
        "failure_mode": failure_mode,
        "shift_type": str(
            ordered["shift_type"].iloc[0]
        ),
        "failure_run": failure_run,
        "normal_run": normal_run,
        "detected": bool(detected),
        "false_alert": false_alert,
        "early_warning": bool(
            len(early_alert_indices) > 0
        ),
        "early_alert_rows": int(
            len(early_alert_indices)
        ),
        "lead_time_seconds": lead_time,
        "detection_delay_seconds": detection_delay,
        "alert_activations": int(
            state_result["activations"]
        ),
        "alert_deactivations": int(
            state_result["deactivations"]
        ),
        "recovery_events": int(
            state_result["recovery_events"]
        ),
        "interrupted_recovery_events": int(
            state_result["interrupted_recovery_events"]
        ),
        "alert_episodes": len(episodes),
        "alert_rows": int(alerts.sum()),
        "active_percentage": round(
            100.0 * alerts.mean(),
            4,
        ),
        "mean_episode_duration_seconds": (
            round(float(np.mean(durations)), 3)
            if durations else 0.0
        ),
        "median_episode_duration_seconds": (
            round(float(np.median(durations)), 3)
            if durations else 0.0
        ),
        "maximum_episode_duration_seconds": (
            round(max(durations), 3)
            if durations else 0.0
        ),
        "episodes": episodes,
    }


def aggregate_results(
    run_results: list[dict[str, Any]],
) -> dict[str, Any]:

    failure_runs = [
        result
        for result in run_results
        if result["failure_run"]
    ]

    normal_runs = [
        result
        for result in run_results
        if result["normal_run"]
    ]

    detected_runs = [
        result
        for result in failure_runs
        if result["detected"]
    ]

    false_alert_runs = [
        result
        for result in normal_runs
        if result["false_alert"]
    ]

    early_runs = [
        result
        for result in failure_runs
        if result["early_warning"]
    ]

    lead_times = [
        result["lead_time_seconds"]
        for result in detected_runs
        if result["lead_time_seconds"] is not None
    ]

    detection_delays = [
        result["detection_delay_seconds"]
        for result in detected_runs
        if result["detection_delay_seconds"] is not None
    ]

    durations = [
        episode["duration_seconds"]
        for result in run_results
        for episode in result["episodes"]
    ]

    total_activations = sum(
        result["alert_activations"]
        for result in run_results
    )

    total_deactivations = sum(
        result["alert_deactivations"]
        for result in run_results
    )

    total_episodes = sum(
        result["alert_episodes"]
        for result in run_results
    )

    return {
        "total_runs": len(run_results),
        "failure_runs": len(failure_runs),
        "normal_runs": len(normal_runs),
        "detected_failure_runs": len(detected_runs),
        "missed_failure_runs": (
            len(failure_runs) - len(detected_runs)
        ),
        "failure_detection_rate": round(
            len(detected_runs) / len(failure_runs),
            4,
        ) if failure_runs else 0.0,
        "normal_false_alert_runs": len(false_alert_runs),
        "normal_false_alert_rate": round(
            len(false_alert_runs) / len(normal_runs),
            4,
        ) if normal_runs else 0.0,
        "early_warning_runs": len(early_runs),
        "mean_valid_lead_seconds": (
            round(float(np.mean(lead_times)), 3)
            if lead_times else None
        ),
        "median_valid_lead_seconds": (
            round(float(np.median(lead_times)), 3)
            if lead_times else None
        ),
        "mean_detection_delay_seconds": (
            round(float(np.mean(detection_delays)), 3)
            if detection_delays else None
        ),
        "total_alert_activations": total_activations,
        "total_alert_deactivations": total_deactivations,
        "total_recovery_events": sum(
            result["recovery_events"]
            for result in run_results
        ),
        "interrupted_recovery_events": sum(
            result["interrupted_recovery_events"]
            for result in run_results
        ),
        "total_alert_episodes": total_episodes,
        "runs_with_multiple_episodes": sum(
            result["alert_episodes"] > 1
            for result in run_results
        ),
        "total_alert_rows": sum(
            result["alert_rows"]
            for result in run_results
        ),
        "mean_episode_duration_seconds": (
            round(float(np.mean(durations)), 3)
            if durations else 0.0
        ),
        "median_episode_duration_seconds": (
            round(float(np.median(durations)), 3)
            if durations else 0.0
        ),
        "maximum_episode_duration_seconds": (
            round(max(durations), 3)
            if durations else 0.0
        ),
    }


def aggregate_by_group(
    run_results: list[dict[str, Any]],
    group_field: str,
) -> dict[str, Any]:

    grouped = {}

    for result in run_results:

        group_name = result[group_field]

        grouped.setdefault(
            group_name,
            [],
        ).append(result)

    return {
        group_name: aggregate_results(results)
        for group_name, results in grouped.items()
    }


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - ALERT STATE MACHINE EVALUATION")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    dataframe = pd.read_csv(DATA_PATH)

    required_columns = [
        "run_id",
        "time_seconds",
        "failure_mode",
        "shift_type",
        "label_failure_onset_seconds",
        TARGET,
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required dataset columns: {missing_columns}"
        )

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    threshold = float(bundle["threshold"])
    model_name = bundle["model_name"]
    feature_columns = bundle["feature_columns"]

    dataframe = dataframe.reset_index(drop=True)

    run_modes = (
        dataframe.groupby("run_id")["failure_mode"]
        .first()
    )

    failure_run_count = int(
        (run_modes != "normal").sum()
    )

    normal_run_count = int(
        (run_modes == "normal").sum()
    )

    print(f"\nModel: {model_name}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Test rows: {len(dataframe):,}")
    print(
        f"Test runs: {dataframe['run_id'].nunique()}"
    )

    print(
        f"Failure-scenario runs: {failure_run_count}"
    )

    print(
        f"Normal-scenario runs: {normal_run_count}"
    )

    print(
        f"Positive target rows: "
        f"{int(dataframe[TARGET].sum()):,}"
    )

    missing_features = [
        column
        for column in feature_columns
        if column not in dataframe.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    print("\nGenerating model predictions...")

    probabilities = model.predict_proba(
        dataframe[feature_columns]
    )[:, 1]

    raw_predictions = (
        probabilities >= threshold
    ).astype(int)

    all_policy_results = {}

    for policy_name, recovery_required in (
        RECOVERY_POLICIES.items()
    ):

        print(f"\nEvaluating {policy_name}...")

        run_results = []

        for run_id, run_dataframe in dataframe.groupby(
            "run_id",
            sort=False,
        ):

            ordered = run_dataframe.sort_values(
                "time_seconds"
            )

            prediction_indices = ordered.index.to_numpy()

            run_predictions = raw_predictions[
                prediction_indices
            ]

            result = evaluate_run(
                ordered,
                run_predictions,
                recovery_required,
            )

            run_results.append(result)

        overall = aggregate_results(run_results)

        by_shift = aggregate_by_group(
            run_results,
            "shift_type",
        )

        by_failure_mode = aggregate_by_group(
            run_results,
            "failure_mode",
        )

        all_policy_results[policy_name] = {
            "recovery_consecutive_negative_predictions": (
                recovery_required
            ),
            "activation_rule": {
                "positive_predictions_required": (
                    ACTIVATION_REQUIRED
                ),
                "observation_window": ACTIVATION_WINDOW,
            },
            "overall": overall,
            "by_shift": by_shift,
            "by_failure_mode": by_failure_mode,
            "per_run": run_results,
        }

        print(
            f"  Failure detection: "
            f"{overall['detected_failure_runs']}/"
            f"{overall['failure_runs']}"
        )

        print(
            f"  Normal false-alert runs: "
            f"{overall['normal_false_alert_runs']}/"
            f"{overall['normal_runs']}"
        )

        print(
            f"  Early-warning runs: "
            f"{overall['early_warning_runs']}"
        )

        print(
            f"  Alert episodes: "
            f"{overall['total_alert_episodes']}"
        )

        print(
            f"  Activations: "
            f"{overall['total_alert_activations']}"
        )

        print(
            f"  Deactivations: "
            f"{overall['total_alert_deactivations']}"
        )

        print(
            f"  Interrupted recoveries: "
            f"{overall['interrupted_recovery_events']}"
        )

        print(
            f"  Mean episode duration: "
            f"{overall['mean_episode_duration_seconds']}"
        )

    report = {
        "experiment": (
            "robustness_v1_latched_alert_state_machine"
        ),
        "model_name": model_name,
        "threshold": threshold,
        "test_rows": int(len(dataframe)),
        "test_runs": int(
            dataframe["run_id"].nunique()
        ),
        "failure_runs": failure_run_count,
        "normal_runs": normal_run_count,
        "prediction_horizon_seconds": (
            PREDICTION_HORIZON_SECONDS
        ),
        "run_classification": (
            "failure_mode != normal identifies failure-scenario "
            "runs; failure_mode == normal identifies normal runs"
        ),
        "event_onset_reference": (
            "label_failure_onset_seconds from run metadata"
        ),
        "activation_rule": (
            "At least 5 positive predictions "
            "within the latest 7 observations"
        ),
        "recovery_policies": all_policy_results,
        "limitations": [
            (
                "Evaluation uses synthetic robustness test data."
            ),
            (
                "Failure-scenario classification uses configured "
                "failure_mode, not the physical failure_active flag."
            ),
            (
                "The prepared robustness dataset contains zero "
                "failure_active values; event onset is therefore "
                "taken from label_failure_onset_seconds."
            ),
            (
                "The state machine is an experimental alert "
                "lifecycle, not a validated industrial control system."
            ),
            (
                "Recovery is based on consecutive negative model "
                "predictions, not verified physical machine recovery."
            ),
            (
                "A missing timestamp interval resets activation "
                "and recovery counters. Existing active alerts "
                "remain latched."
            ),
            (
                "Alert episodes are based on contiguous active "
                "output and timestamp tolerance."
            ),
        ],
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
        )

    print("\n" + "=" * 72)
    print("STATE MACHINE COMPARISON")
    print("=" * 72)

    print(
        f"{'Policy':<18}"
        f"{'Detected':<13}"
        f"{'False':<10}"
        f"{'Episodes':<12}"
        f"{'Activations':<13}"
        f"{'Deactivations':<15}"
    )

    for policy_name, policy_result in (
        all_policy_results.items()
    ):

        metrics = policy_result["overall"]

        print(
            f"{policy_name:<18}"
            f"{metrics['detected_failure_runs']}/"
            f"{metrics['failure_runs']:<10}"
            f"{metrics['normal_false_alert_runs']:<10}"
            f"{metrics['total_alert_episodes']:<12}"
            f"{metrics['total_alert_activations']:<13}"
            f"{metrics['total_alert_deactivations']:<15}"
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
