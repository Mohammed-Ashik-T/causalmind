
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causalmind.anomaly_detection.base import (
    AnomalyDetectionResult,
    AnomalyDetector,
)
from causalmind.evaluation.alert_lifecycle import (
    AlertLifecycle,
    AlertState,
)
from causalmind.inference import MachineInferenceEngine


class FakeModel:
    def __init__(self, score: float = 0.90):
        self.score = score
        self.last_input = None

    def predict_proba(self, dataframe):
        self.last_input = dataframe.copy()

        return np.array(
            [[1.0 - self.score, self.score]],
            dtype=float,
        )


class FakeAnomalyDetector(AnomalyDetector):
    def __init__(self, prediction: int = 1, score: float = 0.75):
        self.prediction = prediction
        self.score = score
        self.last_input = None

    def fit(self, dataframe):
        return self

    def predict(self, dataframe):
        self.last_input = dataframe.copy()

        return AnomalyDetectionResult(
            detector_name="fake_detector",
            predictions=np.array([self.prediction]),
            anomaly_scores=np.array([self.score]),
        )


def make_observations(
    *,
    start_time: float = 0.0,
    count: int = 60,
) -> pd.DataFrame:
    time = np.arange(count, dtype=float) + start_time

    return pd.DataFrame(
        {
            "time_seconds": time,
            "temperature_c": 55.0 + 0.1 * time,
            "vibration_mm_s": 1.5 + 0.02 * time,
            "motor_current_a": np.full(count, 12.0),
            "operating_load": np.full(count, 0.65),
            "lubrication_quality": np.ones(count),
            "cooling_effectiveness": np.ones(count),
            "bearing_health": 1.0 - 0.002 * time,
            "feature_x": time / 100.0,
        }
    )


def make_engine(
    *,
    model_score: float = 0.90,
    anomaly_prediction: int = 1,
    anomaly_score: float = 0.75,
):
    model = FakeModel(score=model_score)
    detector = FakeAnomalyDetector(
        prediction=anomaly_prediction,
        score=anomaly_score,
    )
    lifecycle = AlertLifecycle()

    engine = MachineInferenceEngine(
        machine_id="MOTOR-001",
        run_id="RUN-001",
        model_bundle={
            "model": model,
            "feature_columns": ["feature_x"],
        },
        anomaly_detector=detector,
        alert_lifecycle=lifecycle,
    )

    return engine, model, detector, lifecycle


def test_process_returns_structured_inference_result():
    engine, model, detector, lifecycle = make_engine()

    result = engine.process(make_observations())

    assert result.report.machine_id == "MOTOR-001"
    assert result.report.run_id == "RUN-001"
    assert result.report.failure_risk_score == pytest.approx(0.90)

    assert result.anomaly_detected is True
    assert result.anomaly_score == pytest.approx(0.75)
    assert result.detector_name == "fake_detector"

    assert model.last_input is not None
    assert len(model.last_input) == 1
    assert detector.last_input is not None
    assert len(detector.last_input) == 1

    assert lifecycle.state == AlertState.NORMAL


def test_process_uses_latest_observation_for_prediction():
    engine, model, detector, _ = make_engine()

    observations = make_observations()

    engine.process(observations)

    expected_value = observations["feature_x"].iloc[-1]

    assert model.last_input["feature_x"].iloc[0] == pytest.approx(
        expected_value
    )
    assert detector.last_input["time_seconds"].iloc[0] == pytest.approx(
        observations["time_seconds"].iloc[-1]
    )


def test_alert_lifecycle_activates_after_persistent_scores():
    engine, _, _, lifecycle = make_engine(model_score=0.90)

    result = None

    # Each call represents a new sequential observation.
    for offset in range(7):
        result = engine.process(
            make_observations(start_time=float(offset))
        )

    assert result is not None
    assert lifecycle.state == AlertState.ACTIVE
    assert result.report.alert_active is True
    assert result.report.alert_state == AlertState.ACTIVE


def test_anomaly_prediction_false_is_preserved():
    engine, _, _, _ = make_engine(
        anomaly_prediction=0,
        anomaly_score=0.10,
    )

    result = engine.process(make_observations())

    assert result.anomaly_detected is False
    assert result.anomaly_score == pytest.approx(0.10)
    assert result.report.anomaly_detected is False


def test_investigation_receives_observation_window():
    engine, model, detector, _ = make_engine()

    observations = make_observations(count=60)

    result = engine.process(observations)

    assert len(model.last_input) == 1
    assert len(detector.last_input) == 1
    assert result.report.timestamp == pytest.approx(59.0)


def test_missing_required_feature_is_rejected():
    engine, _, _, _ = make_engine()

    observations = make_observations().drop(
        columns=["feature_x"]
    )

    with pytest.raises(ValueError, match="missing columns"):
        engine.process(observations)


def test_empty_observations_are_rejected():
    engine, _, _, _ = make_engine()

    with pytest.raises(ValueError, match="cannot be empty"):
        engine.process(make_observations().iloc[0:0])


def test_non_increasing_timestamps_are_rejected():
    engine, _, _, _ = make_engine()

    observations = make_observations()
    observations.loc[10, "time_seconds"] = observations.loc[
        9, "time_seconds"
    ]

    with pytest.raises(ValueError, match="strictly increasing"):
        engine.process(observations)


def test_invalid_model_probability_is_rejected():
    engine, _, _, _ = make_engine(model_score=float("nan"))

    with pytest.raises(ValueError, match="invalid risk score"):
        engine.process(make_observations())


def test_invalid_anomaly_detector_output_length_is_rejected():
    class InvalidDetector(FakeAnomalyDetector):
        def predict(self, dataframe):
            return AnomalyDetectionResult(
                detector_name="invalid_detector",
                predictions=np.array([0, 1]),
                anomaly_scores=np.array([0.1, 0.2]),
            )

    model = FakeModel()
    lifecycle = AlertLifecycle()

    engine = MachineInferenceEngine(
        machine_id="MOTOR-002",
        run_id="RUN-002",
        model_bundle={
            "model": model,
            "feature_columns": ["feature_x"],
        },
        anomaly_detector=InvalidDetector(),
        alert_lifecycle=lifecycle,
    )

    with pytest.raises(ValueError, match="exactly one prediction"):
        engine.process(make_observations())


def test_reset_clears_alert_lifecycle():
    engine, _, _, lifecycle = make_engine(model_score=0.90)

    for offset in range(7):
        engine.process(make_observations(start_time=float(offset)))

    assert lifecycle.state == AlertState.ACTIVE

    engine.reset()

    assert lifecycle.state == AlertState.NORMAL
    assert lifecycle.transitions == ()
