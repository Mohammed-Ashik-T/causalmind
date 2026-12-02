
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from causalmind.evaluation import (
    AlertLifecycle,
    AlertLifecycleConfig,
    AlertState,
)


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data/processed/robustness_v1/unseen_test.csv"
)

MODEL_PATH = (
    ROOT
    / "artifacts/models/robustness_v1/"
    / "failure_prediction_model.joblib"
)

OUTPUT_PATH = (
    ROOT
    / "artifacts/experiments/robustness_v1/"
    / "alert_lifecycle_evaluation.json"
)

HORIZON_SECONDS = 300.0
EXPECTED_SAMPLE_INTERVAL = 1.0
TIMESTAMP_TOLERANCE = 1.5


def load_inputs() -> tuple[pd.DataFrame, dict[str, Any]]:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    dataframe = pd.read_csv(DATA_PATH)
    bundle = joblib.load(MODEL_PATH)

    required_columns = {
        "run_id",
        "time_seconds",
        "failure_mode",
        "shift_type",
        "label_failure_onset_seconds",
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    if not dataframe["run_id"].is_unique and dataframe.empty:
        raise ValueError("Dataset is empty.")

    feature_columns = bundle["feature_columns"]

    missing_features = [
        column
        for column in feature_columns
        if column not in dataframe.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    dataframe = dataframe.sort_values(
        ["run_id", "time_seconds"]
    ).reset_index(drop=True)

    return dataframe, bundle


def build_lifecycle() -> AlertLifecycle:
    config = AlertLifecycleConfig(
        activation_threshold=0.85,
        deactivation_threshold=0.85,
        activation_window=7,
        activation_required=5,
        recovery_required=5,
    )

    return AlertLifecycle(config)


def validate_run_timestamps(
    run_id: str,
    times: np.ndarray,
) -> None:
    if len(times) == 0:
        raise ValueError(f"Run {run_id} contains no observations.")

    if not np.all(np.isfinite(times)):
        raise ValueError(f"Run {run_id} has invalid timestamps.")

    if len(times) > 1:
        differences = np.diff(times)

        if np.any(differences <= 0):
            raise ValueError(
                f"Run {run_id} timestamps are not strictly increasing."
            )

        if np.any(
            differences
            > TIMESTAMP_TOLERANCE * EXPECTED_SAMPLE_INTERVAL
        ):
            raise ValueError(
                f"Run {run_id} contains telemetry gaps."
            )


def evaluate_run(
    run_id: str,
    group: pd.DataFrame,
) -> dict[str, Any]:
    ordered = group.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    times = ordered["time_seconds"].to_numpy(dtype=float)
    probabilities = ordered["_probability"].to_numpy(dtype=float)

    validate_run_timestamps(run_id, times)

    if not np.all(np.isfinite(probabilities)):
        raise ValueError(
            f"Run {run_id} contains invalid model scores."
        )

    lifecycle = build_lifecycle()

    states: list[str] = []
    active_flags: list[bool] = []

    for timestamp, probability in zip(times, probabilities):
        update = lifecycle.update(
            timestamp=float(timestamp),
            score=float(probability),
        )

        states.append(update.state.value)
        active_flags.append(update.alert_active)

    state_counts = Counter(states)

    alerts = np.asarray(active_flags, dtype=bool)

    failure_mode = str(ordered["failure_mode"].iloc[0])
    shift_type = str(ordered["shift_type"].iloc[0])

    if ordered["failure_mode"].nunique() != 1:
        raise ValueError(
            f"Run {run_id} contains multiple failure modes."
        )

    if ordered["shift_type"].nunique() != 1:
        raise ValueError(
            f"Run {run_id} contains multiple shift types."
        )

    failure_run = failure_mode != "normal"

    onset_values = (
        ordered["label_failure_onset_seconds"]
        .dropna()
        .unique()
    )

    if failure_run:
        if len(onset_values) != 1:
            raise ValueError(
                f"Run {run_id} has missing or inconsistent label onset."
            )

        onset = float(onset_values[0])

        valid_window = (
            (times >= onset - HORIZON_SECONDS)
            & (times < onset)
        )

        early_window = times < onset - HORIZON_SECONDS

        detected = bool(np.any(alerts & valid_window))
        early_warning = bool(np.any(alerts & early_window))

        valid_indices = np.flatnonzero(alerts & valid_window)

        lead_time = (
            float(onset - times[valid_indices[0]])
            if len(valid_indices)
            else None
        )

        first_alert_time = (
            float(times[np.flatnonzero(alerts)[0]])
            if np.any(alerts)
            else None
        )

        false_alert = False

    else:
        if len(onset_values) != 0:
            raise ValueError(
                f"Normal run {run_id} unexpectedly has a failure onset."
            )

        onset = None
        detected = False
        early_warning = False
        lead_time = None

        first_alert_time = (
            float(times[np.flatnonzero(alerts)[0]])
            if np.any(alerts)
            else None
        )

        false_alert = bool(np.any(alerts))

    transitions = []

    for transition in lifecycle.transitions:
        transitions.append(
            {
                "timestamp": float(transition.timestamp),
                "from_state": transition.from_state.value,
                "to_state": transition.to_state.value,
                "score": float(transition.score),
                "reason": transition.reason,
            }
        )

    activation_count = sum(
        item["reason"] == "activation_persistence_satisfied"
        for item in transitions
    )

    recovery_attempts = sum(
        item["reason"] == "recovery_check_started"
        for item in transitions
    )

    interrupted_recoveries = sum(
        item["reason"] == "recovery_interrupted"
        for item in transitions
    )

    completed_recoveries = sum(
        item["reason"] == "recovery_persistence_satisfied"
        for item in transitions
    )

    total_rows = len(ordered)

    state_durations = {
        state.value: {
            "observations": int(state_counts.get(state.value, 0)),
            "seconds": round(
                state_counts.get(state.value, 0)
                * EXPECTED_SAMPLE_INTERVAL,
                3,
            ),
            "percentage": round(
                state_counts.get(state.value, 0)
                / total_rows
                * 100,
                3,
            ),
        }
        for state in AlertState
    }

    return {
        "run_id": run_id,
        "failure_mode": failure_mode,
        "shift_type": shift_type,
        "failure_run": failure_run,
        "label_failure_onset_seconds": onset,
        "detected": detected,
        "false_alert": false_alert,
        "early_warning": early_warning,
        "first_alert_time_seconds": first_alert_time,
        "lead_time_seconds": (
            round(lead_time, 3)
            if lead_time is not None
            else None
        ),
        "observations": total_rows,
        "alert_observations": int(alerts.sum()),
        "alert_percentage": round(
            float(alerts.mean() * 100),
            3,
        ),
        "activation_count": activation_count,
        "recovery_attempts": recovery_attempts,
        "interrupted_recoveries": interrupted_recoveries,
        "completed_recoveries": completed_recoveries,
        "state_durations": state_durations,
        "final_state": lifecycle.state.value,
        "transitions": transitions,
    }


def summarize_runs(
    run_results: list[dict[str, Any]],
) -> dict[str, Any]:
    failures = [
        item for item in run_results if item["failure_run"]
    ]

    normal = [
        item for item in run_results if not item["failure_run"]
    ]

    detected = [
        item for item in failures if item["detected"]
    ]

    valid_leads = [
        item["lead_time_seconds"]
        for item in detected
        if item["lead_time_seconds"] is not None
    ]

    total_observations = sum(
        item["observations"] for item in run_results
    )

    total_alert_observations = sum(
        item["alert_observations"] for item in run_results
    )

    state_totals = {
        state.value: sum(
            item["state_durations"][state.value]["observations"]
            for item in run_results
        )
        for state in AlertState
    }

    return {
        "total_runs": len(run_results),
        "failure_runs": len(failures),
        "detected_failure_runs": len(detected),
        "missed_failure_runs": len(failures) - len(detected),
        "failure_detection_rate": round(
            len(detected) / len(failures), 4
        ) if failures else None,
        "normal_runs": len(normal),
        "normal_false_alert_runs": sum(
            item["false_alert"] for item in normal
        ),
        "early_warning_runs": sum(
            item["early_warning"] for item in failures
        ),
        "mean_valid_lead_time_seconds": (
            round(float(np.mean(valid_leads)), 3)
            if valid_leads else None
        ),
        "median_valid_lead_time_seconds": (
            round(float(np.median(valid_leads)), 3)
            if valid_leads else None
        ),
        "total_observations": total_observations,
        "total_alert_observations": total_alert_observations,
        "alert_observation_percentage": round(
            total_alert_observations / total_observations * 100,
            3,
        ) if total_observations else 0.0,
        "total_activations": sum(
            item["activation_count"] for item in run_results
        ),
        "total_recovery_attempts": sum(
            item["recovery_attempts"] for item in run_results
        ),
        "total_interrupted_recoveries": sum(
            item["interrupted_recoveries"] for item in run_results
        ),
        "total_completed_recoveries": sum(
            item["completed_recoveries"] for item in run_results
        ),
        "state_observations": state_totals,
        "runs_with_multiple_activations": sum(
            item["activation_count"] > 1
            for item in run_results
        ),
    }


def grouped_summary(
    run_results: list[dict[str, Any]],
    field: str,
) -> dict[str, Any]:
    groups: dict[str, list[dict[str, Any]]] = {}

    for item in run_results:
        groups.setdefault(item[field], []).append(item)

    return {
        name: summarize_runs(items)
        for name, items in sorted(groups.items())
    }


def main() -> None:
    print("=" * 72)
    print("CAUSALMIND - STATEFUL ALERT LIFECYCLE EVALUATION")
    print("=" * 72)

    dataframe, bundle = load_inputs()

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    print("Model:", bundle["model_name"])
    print("Model threshold:", bundle["threshold"])
    print("Rows:", len(dataframe))
    print("Runs:", dataframe["run_id"].nunique())
    print("Features:", len(feature_columns))

    print("\nGenerating model scores...")

    probabilities = model.predict_proba(
        dataframe[feature_columns]
    )[:, 1]

    if len(probabilities) != len(dataframe):
        raise ValueError("Prediction count does not match dataset rows.")

    dataframe["_probability"] = probabilities

    print("Evaluating lifecycle independently for each run...")

    run_results = []

    for run_id, group in dataframe.groupby("run_id", sort=True):
        result = evaluate_run(str(run_id), group)
        run_results.append(result)

    overall = summarize_runs(run_results)

    report = {
        "experiment": "robustness_v1_stateful_alert_lifecycle",
        "model_name": bundle["model_name"],
        "model_threshold": float(bundle["threshold"]),
        "dataset": {
            "name": "robustness_v1_unseen_test",
            "rows": len(dataframe),
            "runs": int(dataframe["run_id"].nunique()),
            "failure_modes": sorted(
                dataframe["failure_mode"].unique().tolist()
            ),
            "shift_types": sorted(
                dataframe["shift_type"].unique().tolist()
            ),
        },
        "lifecycle_configuration": {
            "activation_threshold": 0.85,
            "deactivation_threshold": 0.85,
            "activation_rule": "5_of_7",
            "recovery_rule": "5_consecutive_below_deactivation_threshold",
            "expected_sample_interval_seconds": EXPECTED_SAMPLE_INTERVAL,
        },
        "overall": overall,
        "by_failure_mode": grouped_summary(
            run_results,
            "failure_mode",
        ),
        "by_shift": grouped_summary(
            run_results,
            "shift_type",
        ),
        "per_run": run_results,
        "limitations": [
            "Evaluation uses synthetic robustness test data.",
            "The prepared failure-prediction dataset contains only pre-onset observations.",
            "Post-onset alert persistence and physical recovery are not evaluated.",
            "Recovery means the model score remained below the configured threshold; it does not establish physical machine recovery.",
            "Model scores are not established as calibrated probabilities of physical failure.",
            "The unseen test set has previously been used in alert-policy diagnostics; this report is not an untouched final holdout evaluation.",
            "Results do not establish real-world industrial performance.",
        ],
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\n" + "=" * 72)
    print("OVERALL LIFECYCLE RESULTS")
    print("=" * 72)

    for key, value in overall.items():
        print(f"{key}: {value}")

    print("\nBY FAILURE MODE")

    for name, metrics in report["by_failure_mode"].items():
        print(
            name,
            "| detection:",
            metrics["detected_failure_runs"],
            "/",
            metrics["failure_runs"],
            "| false alerts:",
            metrics["normal_false_alert_runs"],
            "| interruptions:",
            metrics["total_interrupted_recoveries"],
        )

    print("\nBY DISTRIBUTION SHIFT")

    for name, metrics in report["by_shift"].items():
        print(
            name,
            "| detection:",
            metrics["detected_failure_runs"],
            "/",
            metrics["failure_runs"],
            "| early warnings:",
            metrics["early_warning_runs"],
            "| interruptions:",
            metrics["total_interrupted_recoveries"],
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nLifecycle evaluation completed.")


if __name__ == "__main__":
    main()
