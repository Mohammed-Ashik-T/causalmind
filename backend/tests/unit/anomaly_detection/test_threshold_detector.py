
import numpy as np
import pandas as pd
import pytest

from causalmind.anomaly_detection import (
    ThresholdDetector,
    ThresholdRule,
)


@pytest.fixture
def rules():
    return [
        ThresholdRule(
            column="temperature_c",
            upper=75.0,
        ),
        ThresholdRule(
            column="vibration_mm_s",
            upper=4.5,
        ),
        ThresholdRule(
            column="lubrication_quality",
            lower=0.4,
        ),
    ]


@pytest.fixture
def detector(rules):
    return ThresholdDetector(rules)


def test_detects_normal_and_abnormal_rows(detector):
    training_data = pd.DataFrame({
        "temperature_c": [55.0, 58.0],
        "vibration_mm_s": [1.5, 1.8],
        "lubrication_quality": [0.9, 0.85],
    })

    detector.fit(training_data)

    test_data = pd.DataFrame({
        "temperature_c": [60.0, 80.0, 60.0],
        "vibration_mm_s": [2.0, 2.0, 5.0],
        "lubrication_quality": [0.8, 0.8, 0.8],
    })

    result = detector.predict(test_data)

    assert result.detector_name == "threshold"
    np.testing.assert_array_equal(
        result.predictions,
        [0, 1, 1],
    )
    np.testing.assert_array_equal(
        result.anomaly_scores,
        [0.0, 1.0, 1.0],
    )


def test_detects_multiple_violations(detector):
    training_data = pd.DataFrame({
        "temperature_c": [55.0],
        "vibration_mm_s": [1.5],
        "lubrication_quality": [0.9],
    })

    detector.fit(training_data)

    test_data = pd.DataFrame({
        "temperature_c": [90.0],
        "vibration_mm_s": [6.0],
        "lubrication_quality": [0.2],
    })

    result = detector.predict(test_data)

    assert result.predictions[0] == 1
    assert result.anomaly_scores[0] == 3.0


def test_requires_fit_before_prediction(detector):
    dataframe = pd.DataFrame({
        "temperature_c": [55.0],
        "vibration_mm_s": [1.5],
        "lubrication_quality": [0.9],
    })

    with pytest.raises(RuntimeError):
        detector.predict(dataframe)


def test_rejects_missing_columns(detector):
    dataframe = pd.DataFrame({
        "temperature_c": [55.0],
        "vibration_mm_s": [1.5],
    })

    with pytest.raises(ValueError, match="Missing required"):
        detector.fit(dataframe)


def test_rejects_non_numeric_values(detector):
    dataframe = pd.DataFrame({
        "temperature_c": ["normal"],
        "vibration_mm_s": [1.5],
        "lubrication_quality": [0.9],
    })

    with pytest.raises(TypeError, match="must be numeric"):
        detector.fit(dataframe)


def test_rejects_non_finite_values(detector):
    dataframe = pd.DataFrame({
        "temperature_c": [np.nan],
        "vibration_mm_s": [1.5],
        "lubrication_quality": [0.9],
    })

    with pytest.raises(ValueError, match="non-finite"):
        detector.fit(dataframe)


def test_threshold_rule_requires_at_least_one_limit():
    with pytest.raises(ValueError):
        ThresholdRule(column="temperature_c")


def test_threshold_rule_rejects_invalid_bounds():
    with pytest.raises(ValueError):
        ThresholdRule(
            column="temperature_c",
            lower=80.0,
            upper=70.0,
        )


def test_detector_rejects_duplicate_sensor_rules():
    with pytest.raises(ValueError, match="only one threshold rule"):
        ThresholdDetector([
            ThresholdRule("temperature_c", upper=75.0),
            ThresholdRule("temperature_c", upper=80.0),
        ])
