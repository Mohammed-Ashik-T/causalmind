
import pytest

from causalmind.simulation.config import SimulatorConfig


def test_default_precursor_duration_is_300_seconds():
    config = SimulatorConfig()

    assert config.precursor_duration_seconds == 300.0


def test_custom_precursor_duration_is_accepted():
    config = SimulatorConfig(
        failure_start_seconds=1500,
        precursor_duration_seconds=180.0,
    )

    assert config.precursor_duration_seconds == 180.0


def test_precursor_duration_must_be_positive():
    with pytest.raises(ValueError):
        SimulatorConfig(
            precursor_duration_seconds=0.0,
        )


def test_precursor_duration_can_exceed_failure_start():
    config = SimulatorConfig(
        failure_start_seconds=20,
        precursor_duration_seconds=300.0,
    )

    assert config.precursor_duration_seconds == 300.0


def test_immediate_failure_start_is_allowed():
    config = SimulatorConfig(
        failure_start_seconds=0,
        precursor_duration_seconds=300.0,
    )

    assert config.failure_start_seconds == 0
