
import numpy as np
import pandas as pd
import pytest

from causalmind.causal.hypotheses import (
    EvidenceDirection,
    FailureHypothesis,
    FailureHypothesisEngine,
    HypothesisConfig,
)


def make_observations(
    rows: int = 60,
    *,
    temperature_change: float = 0.0,
    vibration_change: float = 0.0,
    current_change: float = 0.0,
    load_change: float = 0.0,
    bearing_health_change: float = 0.0,
    lubrication_change: float = 0.0,
    cooling_change: float = 0.0,
) -> pd.DataFrame:
    progress = np.linspace(0.0, 1.0, rows)

    return pd.DataFrame(
        {
            "time_seconds": np.arange(rows, dtype=float),
            "temperature_c": 55 + temperature_change * progress,
            "vibration_mm_s": 1.5 + vibration_change * progress,
            "motor_current_a": 12 + current_change * progress,
            "operating_load": 0.65 + load_change * progress,
            "bearing_health": 1 + bearing_health_change * progress,
            "lubrication_quality": 1 + lubrication_change * progress,
            "cooling_effectiveness": 1 + cooling_change * progress,
        }
    )


def test_engine_returns_all_four_hypotheses():
    engine = FailureHypothesisEngine()

    result = engine.analyze(make_observations())

    assert len(result.hypotheses) == 4

    assert {
        item.failure_mode for item in result.hypotheses
    } == set(FailureHypothesis)


def test_bearing_signature_ranks_bearing_first():
    engine = FailureHypothesisEngine()

    observations = make_observations(
        vibration_change=1.2,
        bearing_health_change=-0.15,
        temperature_change=3.0,
    )

    result = engine.analyze(observations)

    assert (
        result.hypotheses[0].failure_mode
        == FailureHypothesis.BEARING_DEGRADATION
    )


def test_lubrication_signature_ranks_lubrication_first():
    engine = FailureHypothesisEngine()

    observations = make_observations(
        lubrication_change=-0.20,
        vibration_change=1.0,
        temperature_change=3.0,
        bearing_health_change=-0.10,
    )

    result = engine.analyze(observations)

    assert (
        result.hypotheses[0].failure_mode
        == FailureHypothesis.LUBRICATION_FAILURE
    )


def test_cooling_signature_ranks_cooling_first():
    engine = FailureHypothesisEngine()

    observations = make_observations(
        cooling_change=-0.20,
        temperature_change=6.0,
    )

    result = engine.analyze(observations)

    assert (
        result.hypotheses[0].failure_mode
        == FailureHypothesis.COOLING_FAILURE
    )


def test_overload_signature_ranks_overload_first():
    engine = FailureHypothesisEngine()

    observations = make_observations(
        load_change=0.15,
        current_change=3.0,
        temperature_change=5.0,
    )

    result = engine.analyze(observations)

    assert (
        result.hypotheses[0].failure_mode
        == FailureHypothesis.OVERLOAD
    )



def test_conflicting_evidence_is_reported():
    engine = FailureHypothesisEngine()

    observations = make_observations(
        vibration_change=-1.0,
        bearing_health_change=0.0,
    )

    # Start from a healthy state below the upper bound so
    # the positive trend remains valid.
    observations["bearing_health"] = np.linspace(
        0.80,
        0.90,
        len(observations),
    )

    result = engine.analyze(observations)

    bearing = next(
        item
        for item in result.hypotheses
        if item.failure_mode == FailureHypothesis.BEARING_DEGRADATION
    )

    assert len(bearing.conflicting_evidence) == 2

    assert all(
        item.direction == EvidenceDirection.CONFLICTING
        for item in bearing.conflicting_evidence
    )



def test_evidence_score_is_bounded():
    engine = FailureHypothesisEngine()

    result = engine.analyze(
        make_observations(
            vibration_change=2.0,
            bearing_health_change=-0.20,
            temperature_change=5.0,
        )
    )

    for hypothesis in result.hypotheses:
        assert 0.0 <= hypothesis.evidence_score <= 1.0


def test_failure_risk_score_is_preserved():
    engine = FailureHypothesisEngine()

    result = engine.analyze(
        make_observations(),
        failure_risk_score=0.91,
    )

    assert result.failure_risk_score == pytest.approx(0.91)


def test_anomaly_status_is_preserved():
    engine = FailureHypothesisEngine()

    result = engine.analyze(
        make_observations(),
        anomaly_detected=True,
    )

    assert result.anomaly_detected is True


def test_insufficient_observations_are_rejected():
    engine = FailureHypothesisEngine()

    with pytest.raises(ValueError, match="Insufficient observations"):
        engine.analyze(make_observations(rows=5))


def test_missing_columns_are_rejected():
    engine = FailureHypothesisEngine()

    observations = make_observations().drop(
        columns=["bearing_health"]
    )

    with pytest.raises(ValueError, match="Missing observation columns"):
        engine.analyze(observations)


def test_non_finite_sensor_values_are_rejected():
    engine = FailureHypothesisEngine()

    observations = make_observations()
    observations.loc[10, "temperature_c"] = np.nan

    with pytest.raises(ValueError, match="non-finite"):
        engine.analyze(observations)


def test_non_chronological_timestamps_are_rejected():
    engine = FailureHypothesisEngine()

    observations = make_observations()
    observations.loc[20, "time_seconds"] = 10

    with pytest.raises(ValueError, match="strictly increasing"):
        engine.analyze(observations)


def test_invalid_failure_risk_score_is_rejected():
    engine = FailureHypothesisEngine()

    with pytest.raises(ValueError, match="failure_risk_score"):
        engine.analyze(
            make_observations(),
            failure_risk_score=1.5,
        )


def test_hypotheses_include_relationship_references():
    engine = FailureHypothesisEngine()

    result = engine.analyze(make_observations())

    for hypothesis in result.hypotheses:
        assert hypothesis.relevant_relationship_ids


def test_result_documents_limitations():
    engine = FailureHypothesisEngine()

    result = engine.analyze(make_observations())

    assert result.limitations
    assert any(
        "probabilities" in limitation
        for limitation in result.limitations
    )
