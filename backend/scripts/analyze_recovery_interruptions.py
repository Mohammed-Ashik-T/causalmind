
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
    / "recovery_interruption_analysis.json"
)

ACTIVATION_REQUIRED = 5
ACTIVATION_WINDOW = 7

TIMESTAMP_TOLERANCE = 1.5

RECOVERY_POLICIES = {
    "recovery_5": 5,
    "recovery_10": 10,
}


def get_sample_interval(
    dataframe: pd.DataFrame,
) -> float:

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


def analyze_run_recovery_attempts(
    dataframe: pd.DataFrame,
    predictions: np.ndarray,
    recovery_required: int,
    sample_interval: float,
) -> dict[str, Any]:
    """
    Replay the existing latched alert state machine and
    record detailed recovery attempt outcomes.

    Outcomes:
        recovered:
            Required consecutive negative predictions reached.

        interrupted:
            A positive prediction arrived before recovery.

        gap_aborted:
            A telemetry gap interrupted the recovery streak.

    The existing alert remains latched across telemetry gaps.
    """

    ordered = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    predictions = np.asarray(
        predictions,
        dtype=int,
    )

    if len(ordered) != len(predictions):
        raise ValueError(
            "Prediction count does not match run rows."
        )

    timestamps = ordered["time_seconds"].to_numpy()

    activation_history = deque(
        maxlen=ACTIVATION_WINDOW
    )

    state = "NORMAL"

    negative_count = 0

    current_attempt = None

    attempts = []

    activations = 0
    deactivations = 0

    def close_attempt(
        outcome: str,
        end_index: int,
        interruption_prediction: int | None = None,
        gap_seconds: float | None = None,
    ) -> None:

        nonlocal current_attempt

        if current_attempt is None:
            return

        start_index = current_attempt["start_index"]

        start_time = float(
            timestamps[start_index]
        )

        end_time = float(
            timestamps[end_index]
        )

        attempts.append(
            {
                "outcome": outcome,
                "start_time_seconds": start_time,
                "end_time_seconds": end_time,
                "elapsed_seconds": round(
                    max(0.0, end_time - start_time),
                    3,
                ),
                "negative_predictions": int(
                    current_attempt["negative_predictions"]
                ),
                "required_negative_predictions": (
                    recovery_required
                ),
                "interruption_prediction": (
                    interruption_prediction
                ),
                "gap_seconds": (
                    round(gap_seconds, 3)
                    if gap_seconds is not None
                    else None
                ),
            }
        )

        current_attempt = None

    for index, prediction in enumerate(predictions):

        # Detect missing telemetry intervals.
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

                if state == "RECOVERY_PENDING":

                    close_attempt(
                        outcome="gap_aborted",
                        end_index=index,
                        gap_seconds=float(gap),
                    )

                    state = "ACTIVE"
                    negative_count = 0

        # NORMAL: activation requires 5 positives in 7 observations.
        if state == "NORMAL":

            activation_history.append(
                int(prediction)
            )

            if (
                len(activation_history)
                == ACTIVATION_WINDOW
                and sum(activation_history)
                >= ACTIVATION_REQUIRED
            ):

                state = "ACTIVE"

                activations += 1

                activation_history.clear()

        # ACTIVE: first negative starts a recovery attempt.
        elif state == "ACTIVE":

            if prediction == 0:

                state = "RECOVERY_PENDING"

                negative_count = 1

                current_attempt = {
                    "start_index": index,
                    "negative_predictions": 1,
                }

        # RECOVERY_PENDING: continue or interrupt recovery.
        elif state == "RECOVERY_PENDING":

            if prediction == 1:

                close_attempt(
                    outcome="interrupted",
                    end_index=index,
                    interruption_prediction=1,
                )

                state = "ACTIVE"

                negative_count = 0

            else:

                negative_count += 1

                if current_attempt is None:
                    raise RuntimeError(
                        "Recovery state has no active attempt."
                    )

                current_attempt[
                    "negative_predictions"
                ] = negative_count

                if negative_count >= recovery_required:

                    close_attempt(
                        outcome="recovered",
                        end_index=index,
                    )

                    state = "NORMAL"

                    deactivations += 1

                    negative_count = 0

                    activation_history.clear()

    # The run may end while a recovery attempt is pending.
    if state == "RECOVERY_PENDING":

        close_attempt(
            outcome="unfinished_at_run_end",
            end_index=len(predictions) - 1,
        )

    return {
        "recovery_required": recovery_required,
        "activations": activations,
        "deactivations": deactivations,
        "attempts": attempts,
    }


def summarize_attempts(
    attempts: list[dict[str, Any]],
) -> dict[str, Any]:

    outcomes = [
        "recovered",
        "interrupted",
        "gap_aborted",
        "unfinished_at_run_end",
    ]

    summary = {
        outcome: sum(
            attempt["outcome"] == outcome
            for attempt in attempts
        )
        for outcome in outcomes
    }

    completed = [
        attempt
        for attempt in attempts
        if attempt["outcome"] in {
            "recovered",
            "interrupted",
        }
    ]

    interrupted = [
        attempt
        for attempt in attempts
        if attempt["outcome"] == "interrupted"
    ]

    recovered = [
        attempt
        for attempt in attempts
        if attempt["outcome"] == "recovered"
    ]

    interrupted_durations = [
        attempt["elapsed_seconds"]
        for attempt in interrupted
    ]

    recovered_durations = [
        attempt["elapsed_seconds"]
        for attempt in recovered
    ]

    summary.update(
        {
            "total_attempts": len(attempts),
            "completed_attempts": len(completed),
            "interrupted_rate": round(
                len(interrupted) / len(completed),
                4,
            ) if completed else 0.0,
            "mean_interrupted_duration_seconds": (
                round(
                    float(np.mean(interrupted_durations)),
                    3,
                )
                if interrupted_durations
                else None
            ),
            "median_interrupted_duration_seconds": (
                round(
                    float(np.median(interrupted_durations)),
                    3,
                )
                if interrupted_durations
                else None
            ),
            "mean_recovered_duration_seconds": (
                round(
                    float(np.mean(recovered_durations)),
                    3,
                )
                if recovered_durations
                else None
            ),
            "median_recovered_duration_seconds": (
                round(
                    float(np.median(recovered_durations)),
                    3,
                )
                if recovered_durations
                else None
            ),
            "mean_negative_predictions_before_interruption": (
                round(
                    float(
                        np.mean(
                            [
                                attempt["negative_predictions"]
                                for attempt in interrupted
                            ]
                        )
                    ),
                    3,
                )
                if interrupted
                else None
            ),
        }
    )

    return summary


def build_run_results(
    dataframe: pd.DataFrame,
    raw_predictions: np.ndarray,
    recovery_required: int,
) -> list[dict[str, Any]]:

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

        sample_interval = get_sample_interval(ordered)

        result = analyze_run_recovery_attempts(
            ordered,
            run_predictions,
            recovery_required,
            sample_interval,
        )

        attempts = result["attempts"]

        run_results.append(
            {
                "run_id": str(run_id),
                "failure_mode": str(
                    ordered["failure_mode"].iloc[0]
                ),
                "shift_type": str(
                    ordered["shift_type"].iloc[0]
                ),
                "failure_run": (
                    str(ordered["failure_mode"].iloc[0])
                    != "normal"
                ),
                "normal_run": (
                    str(ordered["failure_mode"].iloc[0])
                    == "normal"
                ),
                "activations": result["activations"],
                "deactivations": result["deactivations"],
                "attempt_summary": summarize_attempts(
                    attempts
                ),
                "attempts": attempts,
            }
        )

    return run_results


def aggregate_group(
    run_results: list[dict[str, Any]],
    group_field: str,
) -> dict[str, Any]:

    grouped = {}

    for result in run_results:

        group_name = result[group_field]

        grouped.setdefault(
            group_name,
            [],
        ).extend(result["attempts"])

    return {
        group_name: summarize_attempts(attempts)
        for group_name, attempts in grouped.items()
    }


def aggregate_run_concentration(
    run_results: list[dict[str, Any]],
) -> dict[str, Any]:

    interruption_counts = [
        (
            result["run_id"],
            result["failure_mode"],
            result["shift_type"],
            result["attempt_summary"]["interrupted"],
        )
        for result in run_results
    ]

    affected_runs = [
        item
        for item in interruption_counts
        if item[3] > 0
    ]

    affected_runs.sort(
        key=lambda item: item[3],
        reverse=True,
    )

    return {
        "runs_with_interrupted_recoveries": len(
            affected_runs
        ),
        "runs_without_interrupted_recoveries": (
            len(run_results) - len(affected_runs)
        ),
        "maximum_interruptions_in_one_run": (
            max(
                (item[3] for item in interruption_counts),
                default=0,
            )
        ),
        "top_runs": [
            {
                "run_id": run_id,
                "failure_mode": failure_mode,
                "shift_type": shift_type,
                "interrupted_recoveries": count,
            }
            for (
                run_id,
                failure_mode,
                shift_type,
                count,
            ) in affected_runs[:15]
        ],
    }


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - RECOVERY INTERRUPTION ANALYSIS")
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

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    threshold = float(bundle["threshold"])
    model_name = bundle["model_name"]
    feature_columns = bundle["feature_columns"]

    required_columns = [
        "run_id",
        "time_seconds",
        "failure_mode",
        "shift_type",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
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

    dataframe = dataframe.reset_index(drop=True)

    print(f"\nModel: {model_name}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Test rows: {len(dataframe):,}")
    print(
        f"Test runs: {dataframe['run_id'].nunique()}"
    )

    print("\nGenerating predictions...")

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

        print(f"\nAnalyzing {policy_name}...")

        run_results = build_run_results(
            dataframe,
            raw_predictions,
            recovery_required,
        )

        all_attempts = [
            attempt
            for result in run_results
            for attempt in result["attempts"]
        ]

        overall = summarize_attempts(
            all_attempts
        )

        by_failure_mode = aggregate_group(
            run_results,
            "failure_mode",
        )

        by_shift = aggregate_group(
            run_results,
            "shift_type",
        )

        concentration = aggregate_run_concentration(
            run_results
        )

        all_policy_results[policy_name] = {
            "recovery_required": recovery_required,
            "overall": overall,
            "by_failure_mode": by_failure_mode,
            "by_shift": by_shift,
            "run_concentration": concentration,
            "per_run": run_results,
        }

        print(
            f"  Total attempts: "
            f"{overall['total_attempts']}"
        )

        print(
            f"  Recovered: "
            f"{overall['recovered']}"
        )

        print(
            f"  Interrupted: "
            f"{overall['interrupted']}"
        )

        print(
            f"  Gap aborted: "
            f"{overall['gap_aborted']}"
        )

        print(
            f"  Unfinished at run end: "
            f"{overall['unfinished_at_run_end']}"
        )

        print(
            f"  Interrupted recovery rate: "
            f"{overall['interrupted_rate']:.2%}"
        )

        print(
            f"  Mean interrupted duration: "
            f"{overall['mean_interrupted_duration_seconds']}"
        )

        print(
            f"  Runs with interruptions: "
            f"{concentration['runs_with_interrupted_recoveries']}"
        )

    report = {
        "experiment": (
            "robustness_v1_recovery_interruption_analysis"
        ),
        "model_name": model_name,
        "threshold": threshold,
        "test_rows": int(len(dataframe)),
        "test_runs": int(
            dataframe["run_id"].nunique()
        ),
        "activation_rule": {
            "positive_predictions_required": ACTIVATION_REQUIRED,
            "observation_window": ACTIVATION_WINDOW,
        },
        "timestamp_tolerance": TIMESTAMP_TOLERANCE,
        "recovery_policies": all_policy_results,
        "interpretation_notes": [
            (
                "An interrupted recovery occurs when a positive "
                "prediction arrives before the required negative "
                "prediction streak is completed."
            ),
            (
                "A gap-aborted recovery occurs when a timestamp "
                "gap resets a pending recovery streak."
            ),
            (
                "An unfinished recovery attempt occurs when the "
                "run ends while recovery is pending."
            ),
            (
                "Recovery duration measures elapsed time from "
                "the first negative prediction to its outcome."
            ),
            (
                "The analysis uses synthetic robustness test data "
                "and does not establish physical machine recovery."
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
    print("RECOVERY INTERRUPTION COMPARISON")
    print("=" * 72)

    print(
        f"{'Policy':<18}"
        f"{'Attempts':<12}"
        f"{'Recovered':<12}"
        f"{'Interrupted':<14}"
        f"{'Gap aborted':<13}"
    )

    for policy_name, policy_result in (
        all_policy_results.items()
    ):

        metrics = policy_result["overall"]

        print(
            f"{policy_name:<18}"
            f"{metrics['total_attempts']:<12}"
            f"{metrics['recovered']:<12}"
            f"{metrics['interrupted']:<14}"
            f"{metrics['gap_aborted']:<13}"
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
