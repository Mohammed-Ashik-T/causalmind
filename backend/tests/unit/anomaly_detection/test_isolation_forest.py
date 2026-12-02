
import numpy as np
import pandas as pd
import pytest

from causalmind.anomaly_detection import (
    IsolationForestConfig,
    IsolationForestDetector,
)


FEATURES = ["temperature_mean_10", "vibration_mean_10"]


@pytest.fixture
def training_data():
    rng = np.random.default_rng(42)

    return pd.DataFrame({
        "temperature_mean_10": rng.normal(50, 2, 300),
        "vibration_mean_10": rng.normal(1.5, 0.15, 300),
    })


@pytest.fixture
def detector():
    return IsolationForestDetector(
        feature_columns=FEATURES,
        config=IsolationForestConfig(
            n_estimators=50,
            random_state=42,
        ),
    )


def test_fit_and_score(detector, training_data):
    detector.fit(training_data)

    scores = detector.score_samples(training_data)

    assert len(scores) == len(training_data)
    assert np.isfinite(scores).all()


def test_fit_requires_numeric_features(detector):
    dataframe = pd.DataFrame({
        "temperature_mean_10": ["bad", "data"],
        "vibration_mean_10": [1.0, 2.0],
    })

    with pytest.raises(ValueError, match="numeric"):
        detector.fit(dataframe)


def test_fit_rejects_missing_columns(detector):
    dataframe = pd.DataFrame({
        "temperature_mean_10": [50.0, 51.0],
    })

    with pytest.raises(ValueError, match="Missing feature columns"):
        detector.fit(dataframe)


def test_fit_rejects_non_finite_values(detector):
    dataframe = pd.DataFrame({
        "temperature_mean_10": [50.0, np.nan],
        "vibration_mean_10": [1.0, 2.0],
    })

    with pytest.raises(ValueError, match="NaN or infinite"):
        detector.fit(dataframe)


def test_scoring_requires_fit(detector, training_data):
    with pytest.raises(RuntimeError, match="fitted"):
        detector.score_samples(training_data)


def test_predict_requires_calibration(detector, training_data):
    detector.fit(training_data)

    with pytest.raises(RuntimeError, match="not calibrated"):
        detector.predict(training_data)


def test_calibration_and_prediction(detector, training_data):
    detector.fit(training_data)

    validation = pd.DataFrame({
        "temperature_mean_10": [
            *np.linspace(48, 52, 40),
            *np.linspace(70, 90, 10),
        ],
        "vibration_mean_10": [
            *np.linspace(1.2, 1.8, 40),
            *np.linspace(5, 9, 10),
        ],
    })

    labels = np.array([0] * 40 + [1] * 10)

    threshold = detector.calibrate_threshold(validation, labels)

    assert np.isfinite(threshold)

    result = detector.predict(validation)

    assert result.detector_name == "isolation_forest"
    assert len(result.predictions) == len(validation)
    assert set(np.unique(result.predictions)).issubset({0, 1})
    assert np.isfinite(result.anomaly_scores).all()


def test_calibration_rejects_mismatched_labels(detector, training_data):
    detector.fit(training_data)

    with pytest.raises(ValueError, match="equal length"):
        detector.calibrate_threshold(
            training_data,
            np.array([0, 1]),
        )


def test_calibration_rejects_labels_without_anomalies(
    detector,
    training_data,
):
    detector.fit(training_data)

    with pytest.raises(ValueError, match="at least one anomaly"):
        detector.calibrate_threshold(
            training_data,
            np.zeros(len(training_data), dtype=int),
        )


def test_calibration_rejects_invalid_labels(detector, training_data):
    detector.fit(training_data)

    labels = np.zeros(len(training_data), dtype=int)
    labels[0] = 2

    with pytest.raises(ValueError, match="only 0 and 1"):
        detector.calibrate_threshold(training_data, labels)


def test_recalibration_required_after_refit(detector, training_data):
    detector.fit(training_data)

    labels = np.array([0] * 250 + [1] * 50)
    detector.calibrate_threshold(training_data, labels)

    detector.fit(training_data)

    with pytest.raises(RuntimeError, match="not calibrated"):
        detector.predict(training_data)
