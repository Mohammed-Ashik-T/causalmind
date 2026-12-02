
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data/processed/robustness_v1/unseen_test.csv"
)

MODEL_PATH = (
    ROOT
    / "artifacts/models/robustness_v1/failure_prediction_model.joblib"
)

OUTPUT_PATH = (
    ROOT
    / "artifacts/experiments/robustness_v1/"
    "hysteresis_recovery_evaluation.json"
)

ACTIVATION_THRESHOLD = 0.85
ACTIVATION_REQUIRED = 5
ACTIVATION_WINDOW = 7

RECOVERY_REQUIRED = 5

DEACTIVATION_THRESHOLDS = [
    0.85,
    0.80,
    0.75,
    0.70,
    0.65,
]

TIMESTAMP_TOLERANCE = 1.5
HORIZON_SECONDS = 300.0


def apply_hysteresis(
    dataframe: pd.DataFrame,
    probabilities: np.ndarray,
    deactivation_threshold: float,
) -> dict:

    ordered = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    times = ordered["time_seconds"].to_numpy()

    if len(times) != len(probabilities):
        raise ValueError(
            "Probability count does not match run rows."
        )

    alert_output = np.zeros(
        len(ordered),
        dtype=int,
    )

    history = deque(
        maxlen=ACTIVATION_WINDOW
    )

    state = "NORMAL"

    negative_count = 0

    activations = 0
    deactivations = 0
    interrupted_recoveries = 0

    if len(times) > 1:
        differences = np.diff(times)
        valid = differences[differences > 0]

        sample_interval = (
            float(np.median(valid))
            if len(valid)
            else 1.0
        )
    else:
        sample_interval = 1.0

    for index, probability in enumerate(probabilities):

        # Reset consecutive evidence when telemetry has a gap.
        if index > 0:

            gap = times[index] - times[index - 1]

            if (
                gap
                > TIMESTAMP_TOLERANCE * sample_interval
            ):

                history.clear()

                if state == "RECOVERY_PENDING":
                    state = "ACTIVE"
                    negative_count = 0

        # NORMAL: activation uses the high threshold.
        if state == "NORMAL":

            prediction = int(
                probability >= ACTIVATION_THRESHOLD
            )

            history.append(prediction)

            if (
                len(history) == ACTIVATION_WINDOW
                and sum(history) >= ACTIVATION_REQUIRED
            ):

                state = "ACTIVE"
                activations += 1
                history.clear()

                alert_output[index] = 1

        # ACTIVE: recovery begins only below the lower threshold.
        elif state == "ACTIVE":

            if probability < deactivation_threshold:

                state = "RECOVERY_PENDING"
                negative_count = 1

            alert_output[index] = 1

        # RECOVERY_PENDING: lower threshold controls recovery.
        elif state == "RECOVERY_PENDING":

            if probability >= deactivation_threshold:

                state = "ACTIVE"
                negative_count = 0
                interrupted_recoveries += 1

                alert_output[index] = 1

            else:

                negative_count += 1

                if negative_count >= RECOVERY_REQUIRED:

                    state = "NORMAL"
                    negative_count = 0
                    deactivations += 1

                    alert_output[index] = 0

                else:
                    alert_output[index] = 1

    return {
        "alerts": alert_output,
        "activations": activations,
        "deactivations": deactivations,
        "interrupted_recoveries": interrupted_recoveries,
    }


def count_episodes(
    alerts: np.ndarray,
    times: np.ndarray,
    sample_interval: float,
) -> int:

    episodes = 0

    for index, active in enumerate(alerts):

        if active != 1:
            continue

        if index == 0:
            episodes += 1
            continue

        gap = times[index] - times[index - 1]

        if (
            alerts[index - 1] == 0
            or gap > TIMESTAMP_TOLERANCE * sample_interval
        ):
            episodes += 1

    return episodes


def evaluate_policy(
    dataframe: pd.DataFrame,
    probabilities: np.ndarray,
    deactivation_threshold: float,
) -> dict:

    run_results = []

    for run_id, group in dataframe.groupby(
        "run_id",
        sort=False,
    ):

        ordered = group.sort_values(
            "time_seconds"
        ).reset_index(drop=True)

        # Predictions are aligned using the original dataframe index.
        original_indices = group.sort_values(
            "time_seconds"
        ).index.to_numpy()

        run_probabilities = probabilities[
            original_indices
        ]

        result = apply_hysteresis(
            ordered,
            run_probabilities,
            deactivation_threshold,
        )

        alerts = result["alerts"]

        times = ordered["time_seconds"].to_numpy()

        targets = ordered[
            "failure_prediction_label"
        ].to_numpy().astype(int)

        failure_mode = str(
            ordered["failure_mode"].iloc[0]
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
                    f"Invalid label onset for run {run_id}"
                )

            label_onset = float(onset_values[0])

        else:
            label_onset = None

        if failure_run:

            valid_mask = (
                (times >= label_onset - HORIZON_SECONDS)
                & (times < label_onset)
            )

            early_mask = (
                times < label_onset - HORIZON_SECONDS
            )

            detected = bool(
                np.any((alerts == 1) & (targets == 1))
            )

            early_warning = bool(
                np.any((alerts == 1) & early_mask)
            )

            valid_alert_indices = np.flatnonzero(
                (alerts == 1) & valid_mask
            )

            if len(valid_alert_indices):

                first_valid_time = float(
                    times[valid_alert_indices[0]]
                )

                lead_time = (
                    label_onset - first_valid_time
                )

            else:
                lead_time = None

            false_alert = False

        else:

            detected = False
            early_warning = False
            lead_time = None

            false_alert = bool(
                np.any(alerts == 1)
            )

        if len(times) > 1:

            differences = np.diff(times)
            valid_differences = differences[
                differences > 0
            ]

            sample_interval = (
                float(np.median(valid_differences))
                if len(valid_differences)
                else 1.0
            )

        else:
            sample_interval = 1.0

        episodes = count_episodes(
            alerts,
            times,
            sample_interval,
        )

        run_results.append(
            {
                "run_id": str(run_id),
                "failure_mode": failure_mode,
                "shift_type": str(
                    ordered["shift_type"].iloc[0]
                ),
                "failure_run": failure_run,
                "detected": detected,
                "false_alert": false_alert,
                "early_warning": early_warning,
                "lead_time_seconds": (
                    round(lead_time, 3)
                    if lead_time is not None
                    else None
                ),
                "alert_rows": int(alerts.sum()),
                "alert_episodes": episodes,
                "activations": result["activations"],
                "deactivations": result["deactivations"],
                "interrupted_recoveries": (
                    result["interrupted_recoveries"]
                ),
                "active_percentage": round(
                    float(np.mean(alerts) * 100),
                    3,
                ),
            }
        )

    failure_runs = [
        item
        for item in run_results
        if item["failure_run"]
    ]

    normal_runs = [
        item
        for item in run_results
        if not item["failure_run"]
    ]

    detected_runs = [
        item
        for item in failure_runs
        if item["detected"]
    ]

    valid_leads = [
        item["lead_time_seconds"]
        for item in detected_runs
        if item["lead_time_seconds"] is not None
    ]

    overall = {
        "failure_runs": len(failure_runs),
        "detected_failure_runs": len(detected_runs),
        "missed_failure_runs": (
            len(failure_runs) - len(detected_runs)
        ),
        "detection_rate": round(
            len(detected_runs) / len(failure_runs),
            4,
        ) if failure_runs else 0.0,
        "normal_runs": len(normal_runs),
        "normal_false_alert_runs": sum(
            item["false_alert"]
            for item in normal_runs
        ),
        "early_warning_runs": sum(
            item["early_warning"]
            for item in failure_runs
        ),
        "mean_valid_lead_time_seconds": (
            round(float(np.mean(valid_leads)), 3)
            if valid_leads
            else None
        ),
        "median_valid_lead_time_seconds": (
            round(float(np.median(valid_leads)), 3)
            if valid_leads
            else None
        ),
        "total_alert_rows": sum(
            item["alert_rows"]
            for item in run_results
        ),
        "total_alert_episodes": sum(
            item["alert_episodes"]
            for item in run_results
        ),
        "total_activations": sum(
            item["activations"]
            for item in run_results
        ),
        "total_deactivations": sum(
            item["deactivations"]
            for item in run_results
        ),
        "total_interrupted_recoveries": sum(
            item["interrupted_recoveries"]
            for item in run_results
        ),
        "runs_with_multiple_episodes": sum(
            item["alert_episodes"] > 1
            for item in run_results
        ),
        "mean_active_percentage": round(
            float(
                np.mean(
                    [
                        item["active_percentage"]
                        for item in run_results
                    ]
                )
            ),
            3,
        ),
    }

    def grouped_metrics(field):

        groups = {}

        for item in run_results:

            name = item[field]

            groups.setdefault(
                name,
                [],
            ).append(item)

        output = {}

        for name, items in groups.items():

            failures = [
                item
                for item in items
                if item["failure_run"]
            ]

            output[name] = {
                "runs": len(items),
                "detected_failure_runs": sum(
                    item["detected"]
                    for item in failures
                ),
                "early_warning_runs": sum(
                    item["early_warning"]
                    for item in failures
                ),
                "normal_false_alert_runs": sum(
                    item["false_alert"]
                    for item in items
                    if not item["failure_run"]
                ),
                "alert_episodes": sum(
                    item["alert_episodes"]
                    for item in items
                ),
                "interrupted_recoveries": sum(
                    item["interrupted_recoveries"]
                    for item in items
                ),
            }

        return output

    return {
        "activation_threshold": ACTIVATION_THRESHOLD,
        "deactivation_threshold": deactivation_threshold,
        "activation_rule": "5_of_7",
        "recovery_required_negative_predictions": (
            RECOVERY_REQUIRED
        ),
        "overall": overall,
        "by_failure_mode": grouped_metrics(
            "failure_mode"
        ),
        "by_shift": grouped_metrics(
            "shift_type"
        ),
        "per_run": run_results,
    }


def main():

    print("=" * 72)
    print("CAUSALMIND - HYSTERESIS RECOVERY EVALUATION")
    print("=" * 72)

    dataframe = pd.read_csv(DATA_PATH)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    missing = [
        column
        for column in feature_columns
        if column not in dataframe.columns
    ]

    if missing:
        raise ValueError(
            f"Missing model features: {missing}"
        )

    dataframe = dataframe.reset_index(drop=True)

    print("Model:", bundle["model_name"])
    print("Rows:", len(dataframe))
    print("Runs:", dataframe["run_id"].nunique())

    print("\nGenerating probabilities...")

    probabilities = model.predict_proba(
        dataframe[feature_columns]
    )[:, 1]

    results = {}

    for threshold in DEACTIVATION_THRESHOLDS:

        policy_name = (
            f"deactivation_{threshold:.2f}"
        )

        print("\nEvaluating:", policy_name)

        result = evaluate_policy(
            dataframe,
            probabilities,
            threshold,
        )

        results[policy_name] = result

        metrics = result["overall"]

        print(
            "Detection:",
            metrics["detected_failure_runs"],
            "/",
            metrics["failure_runs"],
        )

        print(
            "Normal false-alert runs:",
            metrics["normal_false_alert_runs"],
            "/",
            metrics["normal_runs"],
        )

        print(
            "Early-warning runs:",
            metrics["early_warning_runs"],
        )

        print(
            "Mean valid lead:",
            metrics["mean_valid_lead_time_seconds"],
        )

        print(
            "Alert episodes:",
            metrics["total_alert_episodes"],
        )

        print(
            "Interrupted recoveries:",
            metrics["total_interrupted_recoveries"],
        )

        print(
            "Active percentage:",
            metrics["mean_active_percentage"],
        )

    report = {
        "experiment": (
            "robustness_v1_hysteresis_recovery"
        ),
        "model_name": bundle["model_name"],
        "model_threshold": float(bundle["threshold"]),
        "test_rows": len(dataframe),
        "test_runs": int(
            dataframe["run_id"].nunique()
        ),
        "policies": results,
        "limitations": [
            (
                "The experiment uses synthetic robustness test data."
            ),
            (
                "The deactivation threshold is applied to model "
                "scores, not physical machine recovery measurements."
            ),
            (
                "The experiment does not establish industrial "
                "reliability or calibrated failure probabilities."
            ),
            (
                "Alert episodes are contiguous active-output periods "
                "and may split across telemetry gaps."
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
    print("HYSTERESIS POLICY COMPARISON")
    print("=" * 72)

    print(
        f"{'Policy':<20}"
        f"{'Detected':<12}"
        f"{'False':<10}"
        f"{'Early':<10}"
        f"{'Episodes':<12}"
        f"{'Interruptions':<15}"
    )

    for name, result in results.items():

        metrics = result["overall"]

        print(
            f"{name:<20}"
            f"{metrics['detected_failure_runs']}/"
            f"{metrics['failure_runs']:<9}"
            f"{metrics['normal_false_alert_runs']:<10}"
            f"{metrics['early_warning_runs']:<10}"
            f"{metrics['total_alert_episodes']:<12}"
            f"{metrics['total_interrupted_recoveries']:<15}"
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
