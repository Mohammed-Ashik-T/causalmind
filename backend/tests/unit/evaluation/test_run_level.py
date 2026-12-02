
import numpy as np
import pandas as pd
import pytest

from causalmind.evaluation import evaluate_run_level


@pytest.fixture
def sample_data():
    rows = []

    # Failed run: onset at 5 seconds, alarm at 7 seconds.
    for second in range(10):
        rows.append(
            {
                "run_id": "failure_001",
                "failure_mode": "bearing_degradation",
                "time_seconds": second,
                "failure_active": second >= 5,
            }
        )

    # Healthy run: no alarms.
    for second in range(10):
        rows.append(
            {
                "run_id": "normal_001",
                "failure_mode": "normal",
                "time_seconds": second,
                "failure_active": False,
            }
        )

    return pd.DataFrame(rows)


def test_detects_failure_and_calculates_delay(sample_data):
    predictions = np.zeros(len(sample_data), dtype=int)
    predictions[7] = 1

    result = evaluate_run_level(sample_data, predictions)

    assert result["failure_runs"] == 1
    assert result["detected_failure_runs"] == 1
    assert result["missed_failure_runs"] == 0
    assert result["event_detection_rate"] == 1.0
    assert result["mean_detection_delay_seconds"] == 2.0


def test_identifies_missed_failure(sample_data):
    predictions = np.zeros(len(sample_data), dtype=int)

    result = evaluate_run_level(sample_data, predictions)

    assert result["missed_failure_runs"] == 1
    assert result["detected_failure_runs"] == 0
    assert result["event_detection_rate"] == 0.0
    assert result["mean_detection_delay_seconds"] is None


def test_identifies_pre_failure_alarm(sample_data):
    predictions = np.zeros(len(sample_data), dtype=int)
    predictions[2] = 1

    result = evaluate_run_level(sample_data, predictions)

    assert result["pre_failure_alarm_runs"] == 1
    assert result["missed_failure_runs"] == 1


def test_identifies_normal_run_false_alarm(sample_data):
    predictions = np.zeros(len(sample_data), dtype=int)
    predictions[15] = 1

    result = evaluate_run_level(sample_data, predictions)

    assert result["normal_runs"] == 1
    assert result["false_alarm_runs"] == 1
    assert result["normal_run_false_alarm_rate"] == 1.0


def test_rejects_prediction_length_mismatch(sample_data):
    with pytest.raises(ValueError):
        evaluate_run_level(sample_data, np.array([0, 1]))


def test_rejects_invalid_predictions(sample_data):
    predictions = np.zeros(len(sample_data), dtype=int)
    predictions[0] = 2

    with pytest.raises(ValueError):
        evaluate_run_level(sample_data, predictions)
