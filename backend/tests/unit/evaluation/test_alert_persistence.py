
import numpy as np
import pandas as pd
import pytest

from causalmind.evaluation.alert_persistence import (
    evaluate_persistent_alerts,
)


def make_run(
    *,
    run_id="run_001",
    failure_mode="bearing_degradation",
    failure_onset=10,
    duration=20,
):
    times = np.arange(duration, dtype=float)

    failure_active = (
        times >= failure_onset
        if failure_mode != "normal"
        else np.zeros(duration, dtype=bool)
    )

    return pd.DataFrame(
        {
            "run_id": run_id,
            "failure_mode": failure_mode,
            "time_seconds": times,
            "failure_active": failure_active,
        }
    )


def test_requires_consecutive_anomalies_to_confirm_alert():
    dataframe = make_run(
        failure_onset=10,
        duration=20,
    )

    predictions = np.zeros(20, dtype=np.int8)

    # Four consecutive anomalies are not enough.
    predictions[2:6] = 1

    result = evaluate_persistent_alerts(
        dataframe,
        predictions,
        consecutive_anomalies=5,
    )

    run_result = result["per_run"][0]

    assert run_result["confirmed_alert_episode_count"] == 0
    assert run_result["persistent_failure_detected"] is False


def test_detects_persistent_alert_active_at_failure_onset():
    dataframe = make_run(
        failure_onset=8,
        duration=20,
    )

    predictions = np.zeros(20, dtype=np.int8)

    # Alert becomes confirmed at t=10 and remains active
    # across the failure onset at t=8.
    predictions[6:11] = 1

    result = evaluate_persistent_alerts(
        dataframe,
        predictions,
        consecutive_anomalies=5,
    )

    run_result = result["per_run"][0]

    assert run_result["persistent_failure_detected"] is True
    assert run_result["persistent_detection_delay_seconds"] == 2.0
    assert result["persistent_event_detection_rate"] == 1.0


def test_calculates_early_warning_lead_time():
    dataframe = make_run(
        failure_onset=10,
        duration=20,
    )

    predictions = np.zeros(20, dtype=np.int8)

    # Alert confirmed at t=6, four seconds before failure.
    predictions[2:7] = 1

    result = evaluate_persistent_alerts(
        dataframe,
        predictions,
        consecutive_anomalies=5,
        episode_gap_seconds=2.0,
    )

    run_result = result["per_run"][0]

    assert run_result["early_warning"] is True
    assert run_result["early_warning_lead_seconds"] == 4.0

    # The alert ended before failure onset, so it is an early
    # warning but not a persistent detection at failure.
    assert run_result["persistent_failure_detected"] is False


def test_counts_false_alert_episodes_on_normal_run():
    dataframe = make_run(
        run_id="normal_001",
        failure_mode="normal",
        duration=30,
    )

    predictions = np.zeros(30, dtype=np.int8)

    predictions[1:6] = 1
    predictions[15:20] = 1

    result = evaluate_persistent_alerts(
        dataframe,
        predictions,
        consecutive_anomalies=5,
        episode_gap_seconds=2.0,
    )

    run_result = result["per_run"][0]

    assert result["normal_runs"] == 1
    assert result["false_alert_runs"] == 1
    assert result["false_alert_episode_count"] == 2
    assert run_result["false_alert_episode_count"] == 2
    assert result["normal_false_alert_run_rate"] == 1.0


def test_counts_missed_failure_when_no_persistent_alert():
    dataframe = make_run(
        failure_onset=10,
        duration=20,
    )

    predictions = np.zeros(20, dtype=np.int8)

    result = evaluate_persistent_alerts(
        dataframe,
        predictions,
    )

    assert result["failure_runs"] == 1
    assert result["detected_failure_runs"] == 0
    assert result["missed_failure_runs"] == 1
    assert result["persistent_event_detection_rate"] == 0.0


def test_rejects_prediction_length_mismatch():
    dataframe = make_run(duration=20)

    predictions = np.zeros(19, dtype=np.int8)

    with pytest.raises(
        ValueError,
        match="predictions length",
    ):
        evaluate_persistent_alerts(
            dataframe,
            predictions,
        )


def test_rejects_invalid_consecutive_anomaly_count():
    dataframe = make_run(duration=20)

    predictions = np.zeros(20, dtype=np.int8)

    with pytest.raises(
        ValueError,
        match="consecutive_anomalies",
    ):
        evaluate_persistent_alerts(
            dataframe,
            predictions,
            consecutive_anomalies=0,
        )
