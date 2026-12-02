
from __future__ import annotations

import json
from collections import deque
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data/processed/robustness_v1/unseen_test.csv"

MODEL_PATH = (
    ROOT
    / "artifacts/models/robustness_v1/failure_prediction_model.joblib"
)

OUTPUT_PATH = (
    ROOT
    / "artifacts/experiments/robustness_v1/"
    "bearing_hysteresis_threshold_comparison.json"
)

TARGET_RUNS = [
    "robustness_v1_unseen_test_load_shift_bearing_degradation_001",
    "robustness_v1_unseen_test_combined_shift_bearing_degradation_002",
    "robustness_v1_unseen_test_combined_shift_bearing_degradation_003",
]

THRESHOLDS = [0.85, 0.80, 0.75, 0.70, 0.65]

ACTIVATION_THRESHOLD = 0.85
ACTIVATION_REQUIRED = 5
ACTIVATION_WINDOW = 7
RECOVERY_REQUIRED = 5
TIMESTAMP_TOLERANCE = 1.5


def replay_run(
    dataframe: pd.DataFrame,
    probabilities: np.ndarray,
    deactivation_threshold: float,
) -> dict:

    ordered = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    times = ordered["time_seconds"].to_numpy(dtype=float)

    if len(times) != len(probabilities):
        raise ValueError("Probability count mismatch.")

    history = deque(maxlen=ACTIVATION_WINDOW)

    state = "NORMAL"
    negative_count = 0

    transitions = []
    alerts = np.zeros(len(ordered), dtype=int)

    activations = 0
    deactivations = 0
    interrupted_recoveries = 0

    recovery_start = None
    recovery_scores = []

    if len(times) > 1:
        differences = np.diff(times)
        valid = differences[differences > 0]
        sample_interval = (
            float(np.median(valid)) if len(valid) else 1.0
        )
    else:
        sample_interval = 1.0

    def record(
        event,
        index,
        probability,
        previous_state,
        current_state,
        **extra,
    ):
        item = {
            "event": event,
            "time_seconds": round(float(times[index]), 3),
            "probability": round(float(probability), 6),
            "previous_state": previous_state,
            "new_state": current_state,
        }
        item.update(extra)
        transitions.append(item)

    for index, probability in enumerate(probabilities):

        probability = float(probability)

        if index > 0:
            gap = times[index] - times[index - 1]

            if gap > TIMESTAMP_TOLERANCE * sample_interval:

                history.clear()

                if state == "RECOVERY_PENDING":
                    previous_state = state
                    state = "ACTIVE"

                    record(
                        "telemetry_gap_recovery_reset",
                        index,
                        probability,
                        previous_state,
                        state,
                        previous_recovery_observations=negative_count,
                    )

                    negative_count = 0
                    recovery_start = None
                    recovery_scores = []

        if state == "NORMAL":

            prediction = int(
                probability >= ACTIVATION_THRESHOLD
            )

            history.append(prediction)

            if (
                len(history) == ACTIVATION_WINDOW
                and sum(history) >= ACTIVATION_REQUIRED
            ):

                previous_state = state
                state = "ACTIVE"

                activations += 1
                history.clear()

                record(
                    "activation",
                    index,
                    probability,
                    previous_state,
                    state,
                )

                alerts[index] = 1

        elif state == "ACTIVE":

            if probability < deactivation_threshold:

                previous_state = state
                state = "RECOVERY_PENDING"

                negative_count = 1
                recovery_start = index
                recovery_scores = [probability]

                record(
                    "recovery_started",
                    index,
                    probability,
                    previous_state,
                    state,
                    recovery_count=negative_count,
                )

            alerts[index] = 1

        elif state == "RECOVERY_PENDING":

            if probability >= deactivation_threshold:

                previous_state = state
                state = "ACTIVE"

                interrupted_recoveries += 1

                duration = (
                    times[index] - times[recovery_start]
                    if recovery_start is not None
                    else None
                )

                record(
                    "recovery_interrupted",
                    index,
                    probability,
                    previous_state,
                    state,
                    recovery_observations=negative_count,
                    recovery_duration_seconds=(
                        round(float(duration), 3)
                        if duration is not None
                        else None
                    ),
                    recovery_min_score=round(
                        float(min(recovery_scores)), 6
                    ) if recovery_scores else None,
                    recovery_mean_score=round(
                        float(np.mean(recovery_scores)), 6
                    ) if recovery_scores else None,
                    threshold_margin=round(
                        probability - deactivation_threshold, 6
                    ),
                )

                negative_count = 0
                recovery_start = None
                recovery_scores = []

                alerts[index] = 1

            else:

                negative_count += 1
                recovery_scores.append(probability)

                if negative_count >= RECOVERY_REQUIRED:

                    previous_state = state
                    state = "NORMAL"

                    deactivations += 1

                    duration = (
                        times[index] - times[recovery_start]
                        if recovery_start is not None
                        else None
                    )

                    record(
                        "recovery_completed",
                        index,
                        probability,
                        previous_state,
                        state,
                        recovery_observations=negative_count,
                        recovery_duration_seconds=(
                            round(float(duration), 3)
                            if duration is not None
                            else None
                        ),
                        recovery_min_score=round(
                            float(min(recovery_scores)), 6
                        ),
                        recovery_mean_score=round(
                            float(np.mean(recovery_scores)), 6
                        ),
                    )

                    negative_count = 0
                    recovery_start = None
                    recovery_scores = []

                    alerts[index] = 0

                else:
                    alerts[index] = 1

    return {
        "deactivation_threshold": deactivation_threshold,
        "activations": activations,
        "deactivations": deactivations,
        "interrupted_recoveries": interrupted_recoveries,
        "alert_rows": int(alerts.sum()),
        "alert_percentage": round(
            float(np.mean(alerts) * 100), 3
        ),
        "final_state": state,
        "unfinished_recovery_observations": (
            negative_count if state == "RECOVERY_PENDING" else 0
        ),
        "transitions": transitions,
    }


def main():

    print("=" * 76)
    print("CAUSALMIND - BEARING HYSTERESIS TRANSITION DIAGNOSTICS")
    print("=" * 76)

    dataframe = pd.read_csv(DATA_PATH)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    feature_columns = bundle["feature_columns"]

    print("Dataset rows:", len(dataframe))
    print("Dataset runs:", dataframe["run_id"].nunique())

    print("\nGenerating model scores...")

    probabilities = model.predict_proba(
        dataframe[feature_columns]
    )[:, 1]

    dataframe = dataframe.copy()
    dataframe["_probability"] = probabilities

    output = {
        "experiment": "bearing_hysteresis_transition_diagnostics",
        "model_name": bundle["model_name"],
        "activation_threshold": ACTIVATION_THRESHOLD,
        "activation_rule": "5_of_7",
        "recovery_required": RECOVERY_REQUIRED,
        "target_runs": {},
        "notes": [
            "Transitions are replayed from the existing trained model.",
            "Recovery events describe model-score behavior, not physical recovery.",
            "The 0.85 and 0.70 policies use identical activation rules.",
            "Telemetry-gap handling matches the original hysteresis implementation.",
        ],
    }

    for run_id in TARGET_RUNS:

        group = dataframe[
            dataframe["run_id"] == run_id
        ].copy()

        if group.empty:
            raise ValueError(f"Target run not found: {run_id}")

        group = group.sort_values(
            "time_seconds"
        ).reset_index(drop=True)

        run_probabilities = group[
            "_probability"
        ].to_numpy(dtype=float)

        run_result = {
            "run_id": run_id,
            "failure_mode": str(group["failure_mode"].iloc[0]),
            "shift_type": str(group["shift_type"].iloc[0]),
            "rows": len(group),
            "policies": {},
        }

        print("\n" + "-" * 76)
        print(run_id)

        for threshold in THRESHOLDS:

            result = replay_run(
                group,
                run_probabilities,
                threshold,
            )

            run_result["policies"][f"{threshold:.2f}"] = result

            print(
                f"Threshold {threshold:.2f} | "
                f"Activations: {result['activations']} | "
                f"Deactivations: {result['deactivations']} | "
                f"Interruptions: {result['interrupted_recoveries']} | "
                f"Alert rows: {result['alert_rows']}"
            )

            for event in result["transitions"]:

                if event["event"] in {
                    "recovery_started",
                    "recovery_interrupted",
                    "recovery_completed",
                    "telemetry_gap_recovery_reset",
                }:

                    print(
                        f"  {event['event']:<34}"
                        f"time={event['time_seconds']:>7.1f}s "
                        f"score={event['probability']:.4f} "
                        f"state={event['previous_state']}"
                        f"->{event['new_state']}"
                    )

                    if event["event"] == "recovery_interrupted":
                        print(
                            "    Recovery observations:",
                            event["recovery_observations"],
                            "| Duration:",
                            event["recovery_duration_seconds"],
                            "| Threshold margin:",
                            event["threshold_margin"],
                        )

        output["target_runs"][run_id] = run_result

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    OUTPUT_PATH.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 76)
    print("DIAGNOSTICS COMPLETED")
    print("Report:", OUTPUT_PATH)
    print("=" * 76)


if __name__ == "__main__":
    main()
