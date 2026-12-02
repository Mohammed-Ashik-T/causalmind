
from __future__ import annotations

import json
import math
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
    / "alert_state_transition_diagnostics.json"
)

TARGET = "failure_prediction_label"
HORIZON_SECONDS = 300.0
TIMESTAMP_TOLERANCE = 1.5

REACTIVATION_GAPS_SECONDS = [5, 10, 30]


POLICIES = {
    "immediate": {
        "type": "consecutive",
        "required": 1,
        "window": 1,
    },
    "consecutive_5": {
        "type": "consecutive",
        "required": 5,
        "window": 5,
    },
    "gap_tolerant_5_of_7": {
        "type": "rolling",
        "required": 5,
        "window": 7,
    },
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


def apply_policy(
    dataframe: pd.DataFrame,
    raw_predictions: np.ndarray,
    policy: dict[str, Any],
    sample_interval: float,
) -> np.ndarray:
    """
    Apply an alert activation policy independently to one run.

    Consecutive policy:
        Activate after N consecutive positive predictions.

    Rolling policy:
        Activate when at least N of the latest W predictions
        are positive. A complete window is required.

    A timestamp gap resets the policy history.
    """

    ordered = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    predictions = np.asarray(raw_predictions, dtype=int)

    if len(ordered) != len(predictions):
        raise ValueError(
            "Prediction count does not match dataframe row count."
        )

    result = np.zeros(len(predictions), dtype=int)

    required = policy["required"]
    window = policy["window"]
    policy_type = policy["type"]

    timestamps = ordered["time_seconds"].to_numpy()

    history: list[int] = []

    for index, prediction in enumerate(predictions):

        if index > 0:
            gap = timestamps[index] - timestamps[index - 1]

            if gap > TIMESTAMP_TOLERANCE * sample_interval:
                history = []

        history.append(int(prediction))

        if policy_type == "consecutive":

            if prediction == 1:
                consecutive_count = 0

                for value in reversed(history):
                    if value != 1:
                        break

                    consecutive_count += 1

                if consecutive_count >= required:
                    result[index] = 1

        elif policy_type == "rolling":

            if len(history) > window:
                history = history[-window:]

            if (
                len(history) == window
                and sum(history) >= required
            ):
                result[index] = 1

        else:
            raise ValueError(
                f"Unsupported policy type: {policy_type}"
            )

    return result


def calculate_episodes(
    dataframe: pd.DataFrame,
    alerts: np.ndarray,
    sample_interval: float,
) -> list[dict[str, Any]]:
    """
    Identify contiguous active alert episodes.

    A timestamp gap greater than the tolerance ends an episode.
    """

    ordered = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    timestamps = ordered["time_seconds"].to_numpy()

    episodes: list[dict[str, Any]] = []

    active_start: float | None = None
    active_end: float | None = None
    active_samples = 0

    def close_episode() -> None:
        nonlocal active_start
        nonlocal active_end
        nonlocal active_samples

        if active_start is None or active_end is None:
            return

        duration = (
            active_end - active_start + sample_interval
        )

        episodes.append(
            {
                "start_seconds": float(active_start),
                "end_seconds": float(active_end),
                "duration_seconds": float(duration),
                "active_samples": int(active_samples),
            }
        )

        active_start = None
        active_end = None
        active_samples = 0

    for index, alert in enumerate(alerts):

        if index > 0:
            gap = timestamps[index] - timestamps[index - 1]

            if gap > TIMESTAMP_TOLERANCE * sample_interval:
                close_episode()

        if alert == 1:

            if active_start is None:
                active_start = float(timestamps[index])

            active_end = float(timestamps[index])
            active_samples += 1

        else:
            close_episode()

    close_episode()

    return episodes


def calculate_transition_metrics(
    episodes: list[dict[str, Any]],
    total_rows: int,
    sample_interval: float,
) -> dict[str, Any]:

    activation_count = len(episodes)

    total_active_samples = sum(
        episode["active_samples"]
        for episode in episodes
    )

    total_active_duration = sum(
        episode["duration_seconds"]
        for episode in episodes
    )

    durations = [
        episode["duration_seconds"]
        for episode in episodes
    ]

    inactive_gaps = []

    for previous, following in zip(
        episodes,
        episodes[1:],
    ):
        gap = (
            following["start_seconds"]
            - previous["end_seconds"]
            - sample_interval
        )

        inactive_gaps.append(max(0.0, float(gap)))

    reactivation_counts = {}

    for threshold in REACTIVATION_GAPS_SECONDS:

        reactivation_counts[str(threshold)] = sum(
            gap <= threshold
            for gap in inactive_gaps
        )

    return {
        "activation_count": activation_count,
        "deactivation_count": activation_count,
        "active_samples": int(total_active_samples),
        "active_duration_seconds": round(
            total_active_duration, 3
        ),
        "active_sample_percentage": round(
            100.0 * total_active_samples / total_rows,
            4,
        ) if total_rows else 0.0,
        "mean_episode_duration_seconds": round(
            float(np.mean(durations)), 3
        ) if durations else 0.0,
        "median_episode_duration_seconds": round(
            float(np.median(durations)), 3
        ) if durations else 0.0,
        "maximum_episode_duration_seconds": round(
            max(durations), 3
        ) if durations else 0.0,
        "inactive_gaps_between_episodes": len(inactive_gaps),
        "mean_inactive_gap_seconds": round(
            float(np.mean(inactive_gaps)), 3
        ) if inactive_gaps else 0.0,
        "rapid_reactivations": reactivation_counts,
    }


def evaluate_run(
    run_dataframe: pd.DataFrame,
    raw_predictions: np.ndarray,
    policy: dict[str, Any],
    sample_interval: float,
) -> dict[str, Any]:

    ordered = run_dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    policy_alerts = apply_policy(
        ordered,
        raw_predictions,
        policy,
        sample_interval,
    )

    episodes = calculate_episodes(
        ordered,
        policy_alerts,
        sample_interval,
    )

    metrics = calculate_transition_metrics(
        episodes,
        len(ordered),
        sample_interval,
    )

    return {
        "alerts": policy_alerts,
        "episodes": episodes,
        "metrics": metrics,
    }


def aggregate_metrics(
    run_results: list[dict[str, Any]],
) -> dict[str, Any]:

    all_episodes = []

    total_rows = 0
    total_active_samples = 0
    total_activations = 0
    total_deactivations = 0

    run_episode_counts = []
    runs_with_alerts = 0

    all_inactive_gaps = []

    for result in run_results:

        metrics = result["metrics"]

        total_rows += result["total_rows"]
        total_active_samples += metrics["active_samples"]

        total_activations += metrics["activation_count"]
        total_deactivations += metrics["deactivation_count"]

        run_episode_counts.append(
            metrics["activation_count"]
        )

        if metrics["activation_count"] > 0:
            runs_with_alerts += 1

        all_episodes.extend(result["episodes"])

        all_inactive_gaps.extend(
            result["inactive_gaps"]
        )

    durations = [
        episode["duration_seconds"]
        for episode in all_episodes
    ]

    rapid_reactivations = {}

    for threshold in REACTIVATION_GAPS_SECONDS:
        rapid_reactivations[str(threshold)] = sum(
            gap <= threshold
            for gap in all_inactive_gaps
        )

    return {
        "total_runs": len(run_results),
        "runs_with_alerts": runs_with_alerts,
        "runs_without_alerts": (
            len(run_results) - runs_with_alerts
        ),
        "total_alert_activations": total_activations,
        "total_alert_deactivations": total_deactivations,
        "total_alert_episodes": len(all_episodes),
        "mean_episodes_per_run": round(
            float(np.mean(run_episode_counts)), 3
        ) if run_episode_counts else 0.0,
        "runs_with_multiple_episodes": sum(
            count > 1 for count in run_episode_counts
        ),
        "active_samples": total_active_samples,
        "active_sample_percentage": round(
            100.0 * total_active_samples / total_rows,
            4,
        ) if total_rows else 0.0,
        "mean_episode_duration_seconds": round(
            float(np.mean(durations)), 3
        ) if durations else 0.0,
        "median_episode_duration_seconds": round(
            float(np.median(durations)), 3
        ) if durations else 0.0,
        "maximum_episode_duration_seconds": round(
            max(durations), 3
        ) if durations else 0.0,
        "rapid_reactivations": rapid_reactivations,
    }


def evaluate_group(
    dataframe: pd.DataFrame,
    predictions: np.ndarray,
    policy: dict[str, Any],
    group_column: str,
) -> dict[str, Any]:

    results = {}

    for group_value, group_dataframe in dataframe.groupby(
        group_column
    ):

        group_results = []

        for run_id, run_dataframe in group_dataframe.groupby(
            "run_id"
        ):

            ordered = run_dataframe.sort_values(
                "time_seconds"
            ).reset_index(drop=True)

            sample_interval = get_sample_interval(ordered)

            original_indices = run_dataframe.index
            ordered_indices = run_dataframe.sort_values(
                "time_seconds"
            ).index

            run_predictions = predictions[
                dataframe.index.get_indexer(ordered_indices)
            ]

            run_result = evaluate_run(
                ordered,
                run_predictions,
                policy,
                sample_interval,
            )

            episodes = run_result["episodes"]

            gaps = []

            for previous, following in zip(
                episodes,
                episodes[1:],
            ):
                gaps.append(
                    max(
                        0.0,
                        following["start_seconds"]
                        - previous["end_seconds"]
                        - sample_interval,
                    )
                )

            group_results.append(
                {
                    "metrics": run_result["metrics"],
                    "episodes": episodes,
                    "inactive_gaps": gaps,
                    "total_rows": len(ordered),
                }
            )

        results[str(group_value)] = aggregate_metrics(
            group_results
        )

    return results


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - ALERT STATE TRANSITION DIAGNOSTICS")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {DATA_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    dataframe = pd.read_csv(DATA_PATH)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    threshold = float(bundle["threshold"])
    feature_columns = bundle["feature_columns"]
    model_name = bundle["model_name"]

    print(f"\nModel: {model_name}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Test rows: {len(dataframe):,}")
    print(f"Test runs: {dataframe['run_id'].nunique()}")

    missing_features = [
        column
        for column in feature_columns
        if column not in dataframe.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing model features: {missing_features}"
        )

    X_test = dataframe[feature_columns]

    print("\nGenerating model predictions...")

    probabilities = model.predict_proba(X_test)[:, 1]

    raw_predictions = (
        probabilities >= threshold
    ).astype(int)

    dataframe = dataframe.reset_index(drop=True)

    overall_results = {}
    shift_results = {}
    failure_mode_results = {}

    for policy_name, policy in POLICIES.items():

        print(f"\nEvaluating {policy_name}...")

        run_results = []
        per_run_details = []

        for run_id, run_dataframe in dataframe.groupby(
            "run_id",
            sort=False,
        ):

            ordered = run_dataframe.sort_values(
                "time_seconds"
            ).reset_index(drop=True)

            ordered_indices = run_dataframe.sort_values(
                "time_seconds"
            ).index.to_numpy()

            run_predictions = raw_predictions[
                ordered_indices
            ]

            sample_interval = get_sample_interval(ordered)

            result = evaluate_run(
                ordered,
                run_predictions,
                policy,
                sample_interval,
            )

            episodes = result["episodes"]

            inactive_gaps = []

            for previous, following in zip(
                episodes,
                episodes[1:],
            ):
                inactive_gaps.append(
                    max(
                        0.0,
                        following["start_seconds"]
                        - previous["end_seconds"]
                        - sample_interval,
                    )
                )

            run_results.append(
                {
                    "metrics": result["metrics"],
                    "episodes": episodes,
                    "inactive_gaps": inactive_gaps,
                    "total_rows": len(ordered),
                }
            )

            run_details = {
                "run_id": str(run_id),
                "failure_mode": str(
                    ordered["failure_mode"].iloc[0]
                ),
                "shift_type": str(
                    ordered["shift_type"].iloc[0]
                ),
                "failure_active": bool(
                    ordered["failure_active"].max()
                ),
                **result["metrics"],
                "episodes": episodes,
            }

            per_run_details.append(run_details)

        overall = aggregate_metrics(run_results)

        overall_results[policy_name] = {
            **overall,
            "per_run": per_run_details,
        }

        print(
            f"  Alert episodes: "
            f"{overall['total_alert_episodes']}"
        )

        print(
            f"  Activations: "
            f"{overall['total_alert_activations']}"
        )

        print(
            f"  Runs with multiple episodes: "
            f"{overall['runs_with_multiple_episodes']}"
        )

        print(
            f"  Mean episode duration: "
            f"{overall['mean_episode_duration_seconds']:.2f}s"
        )

        shift_results[policy_name] = evaluate_group(
            dataframe,
            raw_predictions,
            policy,
            "shift_type",
        )

        failure_mode_results[policy_name] = evaluate_group(
            dataframe,
            raw_predictions,
            policy,
            "failure_mode",
        )

    report = {
        "experiment": "robustness_v1_alert_state_transitions",
        "diagnostic": (
            "Alert activation, deactivation, episode duration, "
            "and reactivation analysis"
        ),
        "model_name": model_name,
        "threshold": threshold,
        "test_rows": int(len(dataframe)),
        "test_runs": int(dataframe["run_id"].nunique()),
        "reactivation_gap_thresholds_seconds": (
            REACTIVATION_GAPS_SECONDS
        ),
        "policy_definitions": POLICIES,
        "interpretation_notes": [
            (
                "An alert episode is a contiguous period of "
                "positive policy output."
            ),
            (
                "Activation and deactivation counts represent "
                "episode starts and ends."
            ),
            (
                "A timestamp gap greater than the configured "
                "tolerance ends the current episode."
            ),
            (
                "Rapid reactivation counts measure the number "
                "of consecutive episode pairs separated by "
                "an inactive gap no longer than the specified "
                "threshold."
            ),
            (
                "The rolling 5-of-7 policy is not a latched "
                "state machine. It can deactivate when its "
                "rolling positive count falls below five."
            ),
            (
                "All results are from synthetic robustness "
                "test data and do not establish industrial "
                "performance."
            ),
        ],
        "overall": overall_results,
        "by_shift": shift_results,
        "by_failure_mode": failure_mode_results,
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
    print("ALERT STATE TRANSITION COMPARISON")
    print("=" * 72)

    print(
        f"{'Policy':<25}"
        f"{'Episodes':<12}"
        f"{'Multi-run':<12}"
        f"{'Mean duration':<16}"
        f"{'Reactivation <=30s':<20}"
    )

    for policy_name, result in overall_results.items():

        rapid = result["rapid_reactivations"]["30"]

        print(
            f"{policy_name:<25}"
            f"{result['total_alert_episodes']:<12}"
            f"{result['runs_with_multiple_episodes']:<12}"
            f"{result['mean_episode_duration_seconds']:<16.2f}"
            f"{rapid:<20}"
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
