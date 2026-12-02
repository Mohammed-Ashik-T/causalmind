
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


_REQUIRED_COLUMNS = {
    "run_id",
    "failure_mode",
    "time_seconds",
    "failure_active",
}


def _validate_inputs(
    dataframe: pd.DataFrame,
    predictions: np.ndarray,
    *,
    expected_sample_interval: float | None,
) -> np.ndarray:
    """Validate the run-level alert evaluation inputs."""

    if not isinstance(dataframe, pd.DataFrame):
        raise TypeError("dataframe must be a pandas DataFrame")

    if dataframe.empty:
        raise ValueError("dataframe must not be empty")

    missing_columns = _REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    predictions = np.asarray(predictions)

    if predictions.ndim != 1:
        raise ValueError("predictions must be a 1D array")

    if len(predictions) != len(dataframe):
        raise ValueError(
            "predictions length must match dataframe length"
        )

    if not np.isin(predictions, [0, 1]).all():
        raise ValueError("predictions must contain only 0 and 1")

    if dataframe["run_id"].isna().any():
        raise ValueError("run_id must not contain missing values")

    if dataframe["failure_mode"].isna().any():
        raise ValueError("failure_mode must not contain missing values")

    if dataframe["time_seconds"].isna().any():
        raise ValueError("time_seconds must not contain missing values")

    times = pd.to_numeric(
        dataframe["time_seconds"],
        errors="raise",
    ).to_numpy(dtype=float)

    if not np.isfinite(times).all():
        raise ValueError("time_seconds must contain finite values")

    if expected_sample_interval is not None:
        if (
            not np.isfinite(expected_sample_interval)
            or expected_sample_interval <= 0
        ):
            raise ValueError(
                "expected_sample_interval must be positive"
            )

    failure_active = dataframe["failure_active"]

    if failure_active.isna().any():
        raise ValueError(
            "failure_active must not contain missing values"
        )

    if not failure_active.isin([True, False, 0, 1]).all():
        raise ValueError(
            "failure_active must contain only boolean or 0/1 values"
        )

    for run_id, run in dataframe.groupby(
        "run_id",
        sort=False,
    ):
        run_times = pd.to_numeric(
            run["time_seconds"],
            errors="raise",
        ).to_numpy(dtype=float)

        if len(run_times) > 1:
            differences = np.diff(run_times)

            if (differences <= 0).any():
                raise ValueError(
                    f"Run {run_id!r} has duplicate or "
                    "non-increasing timestamps"
                )

            if expected_sample_interval is not None:
                if not np.allclose(
                    differences,
                    expected_sample_interval,
                    rtol=0,
                    atol=1e-6,
                ):
                    raise ValueError(
                        f"Run {run_id!r} does not use the expected "
                        "sample interval "
                        f"{expected_sample_interval}"
                    )

        if run["failure_mode"].nunique() != 1:
            raise ValueError(
                f"Run {run_id!r} has multiple failure modes"
            )

    return predictions.astype(np.int8)


def _extract_alert_episodes(
    times: np.ndarray,
    predictions: np.ndarray,
    *,
    consecutive_anomalies: int,
    episode_gap_seconds: float,
) -> list[dict[str, Any]]:
    """
    Group anomaly predictions into episodes.

    An episode is confirmed only if it contains at least
    consecutive_anomalies consecutive positive predictions.

    Short zero-prediction gaps may join two alert segments into
    one episode, but they do not count toward the consecutive
    prediction requirement.
    """

    positive_indices = np.flatnonzero(predictions == 1)

    if len(positive_indices) == 0:
        return []

    segments: list[dict[str, Any]] = []

    segment_start = int(positive_indices[0])
    segment_end = int(positive_indices[0])

    for index in positive_indices[1:]:
        index = int(index)

        gap_seconds = (
            times[index] - times[segment_end]
        )

        if gap_seconds <= episode_gap_seconds + 1e-9:
            segment_end = index
        else:
            segments.append(
                {
                    "start_index": segment_start,
                    "end_index": segment_end,
                }
            )

            segment_start = index
            segment_end = index

    segments.append(
        {
            "start_index": segment_start,
            "end_index": segment_end,
        }
    )

    episodes: list[dict[str, Any]] = []

    for segment in segments:
        start_index = segment["start_index"]
        end_index = segment["end_index"]

        episode_predictions = predictions[
            start_index : end_index + 1
        ]

        episode_times = times[
            start_index : end_index + 1
        ]

        streak = 0
        confirmation_time = None

        for prediction, timestamp in zip(
            episode_predictions,
            episode_times,
        ):
            if prediction == 1:
                streak += 1

                if (
                    streak == consecutive_anomalies
                    and confirmation_time is None
                ):
                    confirmation_time = float(timestamp)
            else:
                streak = 0

        confirmed = confirmation_time is not None

        episodes.append(
            {
                "start_time": float(times[start_index]),
                "end_time": float(times[end_index]),
                "confirmation_time": confirmation_time,
                "confirmed": confirmed,
                "anomalous_samples": int(
                    episode_predictions.sum()
                ),
            }
        )

    return episodes


def evaluate_persistent_alerts(
    dataframe: pd.DataFrame,
    predictions: np.ndarray,
    *,
    consecutive_anomalies: int = 5,
    episode_gap_seconds: float = 5.0,
    expected_sample_interval: float | None = 1.0,
) -> dict[str, Any]:
    """
    Evaluate persistent alerts and early-warning behavior.

    A persistent alert requires a configurable number of
    consecutive anomaly predictions.

    A confirmed alert is an early warning when it is confirmed
    before the simulator's failure onset.

    A failure run is persistently detected when a confirmed
    alert episode is active at or after failure onset.

    This evaluator is intended for time-series data with
    simulator-provided failure ground truth.
    """

    if (
        not isinstance(consecutive_anomalies, int)
        or consecutive_anomalies < 1
    ):
        raise ValueError(
            "consecutive_anomalies must be an integer >= 1"
        )

    if (
        not np.isfinite(episode_gap_seconds)
        or episode_gap_seconds < 0
    ):
        raise ValueError(
            "episode_gap_seconds must be finite and >= 0"
        )

    predictions = _validate_inputs(
        dataframe,
        predictions,
        expected_sample_interval=expected_sample_interval,
    )

    working = dataframe.copy()
    working["_prediction"] = predictions

    per_run: list[dict[str, Any]] = []

    failure_run_count = 0
    detected_failure_run_count = 0
    missed_failure_run_count = 0

    persistent_delays: list[float] = []
    early_warning_leads: list[float] = []

    normal_run_count = 0
    false_alert_run_count = 0
    false_alert_episode_count = 0

    confirmed_episode_count = 0

    for run_id, run in working.groupby(
        "run_id",
        sort=False,
    ):
        run = run.reset_index(drop=True)

        times = run["time_seconds"].to_numpy(dtype=float)

        run_predictions = run[
            "_prediction"
        ].to_numpy(dtype=np.int8)

        failure_mode = str(
            run["failure_mode"].iloc[0]
        )

        failure_active = run[
            "failure_active"
        ].astype(bool).to_numpy()

        is_failure_run = failure_mode != "normal"

        if is_failure_run and not failure_active.any():
            raise ValueError(
                f"Failure run {run_id!r} has no failure onset"
            )

        if not is_failure_run and failure_active.any():
            raise ValueError(
                f"Normal run {run_id!r} contains active failure labels"
            )

        episodes = _extract_alert_episodes(
            times,
            run_predictions,
            consecutive_anomalies=consecutive_anomalies,
            episode_gap_seconds=episode_gap_seconds,
        )

        confirmed_episodes = [
            episode
            for episode in episodes
            if episode["confirmed"]
        ]

        confirmed_episode_count += len(
            confirmed_episodes
        )

        first_confirmed_alert = (
            confirmed_episodes[0]["confirmation_time"]
            if confirmed_episodes
            else None
        )

        run_result: dict[str, Any] = {
            "run_id": str(run_id),
            "failure_mode": failure_mode,
            "is_failure_run": is_failure_run,
            "raw_anomaly_samples": int(
                run_predictions.sum()
            ),
            "alert_episode_count": len(episodes),
            "confirmed_alert_episode_count": len(
                confirmed_episodes
            ),
            "first_confirmed_alert_time": (
                first_confirmed_alert
            ),
            "failure_onset_time": None,
            "early_warning": False,
            "early_warning_lead_seconds": None,
            "persistent_failure_detected": False,
            "persistent_detection_delay_seconds": None,
            "false_alert_episode_count": 0,
        }

        if not is_failure_run:
            normal_run_count += 1

            false_alerts = len(
                confirmed_episodes
            )

            run_result[
                "false_alert_episode_count"
            ] = false_alerts

            false_alert_episode_count += false_alerts

            if false_alerts > 0:
                false_alert_run_count += 1

        else:
            failure_run_count += 1

            failure_onset = float(
                times[np.flatnonzero(failure_active)[0]]
            )

            run_result[
                "failure_onset_time"
            ] = failure_onset

            pre_failure_alerts = [
                episode
                for episode in confirmed_episodes
                if episode["confirmation_time"] < failure_onset
            ]

            if pre_failure_alerts:
                earliest_warning = min(
                    pre_failure_alerts,
                    key=lambda episode: episode[
                        "confirmation_time"
                    ],
                )

                lead_seconds = (
                    failure_onset
                    - earliest_warning["confirmation_time"]
                )

                run_result["early_warning"] = True

                run_result[
                    "early_warning_lead_seconds"
                ] = float(lead_seconds)

                early_warning_leads.append(
                    float(lead_seconds)
                )

            active_at_failure = [
                episode
                for episode in confirmed_episodes
                if (
                    episode["start_time"] <= failure_onset
                    and episode["end_time"] >= failure_onset
                )
            ]

            alerts_after_onset = [
                episode
                for episode in confirmed_episodes
                if episode["confirmation_time"] >= failure_onset
            ]

            eligible_alerts = (
                active_at_failure
                + alerts_after_onset
            )

            if eligible_alerts:
                detected_failure_run_count += 1

                earliest_detection = min(
                    eligible_alerts,
                    key=lambda episode: max(
                        0.0,
                        episode["confirmation_time"]
                        - failure_onset,
                    ),
                )

                detection_delay = max(
                    0.0,
                    earliest_detection["confirmation_time"]
                    - failure_onset,
                )

                run_result[
                    "persistent_failure_detected"
                ] = True

                run_result[
                    "persistent_detection_delay_seconds"
                ] = float(detection_delay)

                persistent_delays.append(
                    float(detection_delay)
                )

            else:
                missed_failure_run_count += 1

        per_run.append(run_result)

    event_detection_rate = (
        detected_failure_run_count / failure_run_count
        if failure_run_count
        else None
    )

    normal_false_alert_run_rate = (
        false_alert_run_count / normal_run_count
        if normal_run_count
        else None
    )

    return {
        "configuration": {
            "consecutive_anomalies": consecutive_anomalies,
            "episode_gap_seconds": episode_gap_seconds,
            "expected_sample_interval": (
                expected_sample_interval
            ),
        },
        "failure_runs": failure_run_count,
        "detected_failure_runs": (
            detected_failure_run_count
        ),
        "missed_failure_runs": (
            missed_failure_run_count
        ),
        "persistent_event_detection_rate": (
            event_detection_rate
        ),
        "mean_persistent_detection_delay_seconds": (
            float(np.mean(persistent_delays))
            if persistent_delays
            else None
        ),
        "median_persistent_detection_delay_seconds": (
            float(np.median(persistent_delays))
            if persistent_delays
            else None
        ),
        "early_warning_runs": len(
            early_warning_leads
        ),
        "mean_early_warning_lead_seconds": (
            float(np.mean(early_warning_leads))
            if early_warning_leads
            else None
        ),
        "median_early_warning_lead_seconds": (
            float(np.median(early_warning_leads))
            if early_warning_leads
            else None
        ),
        "normal_runs": normal_run_count,
        "false_alert_runs": false_alert_run_count,
        "normal_false_alert_run_rate": (
            normal_false_alert_run_rate
        ),
        "false_alert_episode_count": (
            false_alert_episode_count
        ),
        "confirmed_alert_episode_count": (
            confirmed_episode_count
        ),
        "per_run": per_run,
    }
