
import pandas as pd
import pytest

from causalmind.simulation import (
    FailureMode,
    MotorBearingSimulator,
    SimulatorConfig,
)


def test_simulator_generates_expected_number_of_rows() -> None:
    config = SimulatorConfig(duration_seconds=100)
    simulator = MotorBearingSimulator(config)

    data = simulator.run(FailureMode.NORMAL)

    assert len(data) == 100


def test_simulator_contains_required_sensor_columns() -> None:
    simulator = MotorBearingSimulator(
        SimulatorConfig(duration_seconds=10)
    )

    data = simulator.run(FailureMode.NORMAL)

    expected_columns = {
        "time_seconds",
        "temperature_c",
        "vibration_mm_s",
        "motor_current_a",
        "operating_load",
        "lubrication_quality",
        "cooling_effectiveness",
        "bearing_health",
        "failure_mode",
        "failure_severity",
        "failure_active",
        "anomaly_label",
    }

    assert expected_columns.issubset(data.columns)


def test_normal_machine_has_no_failure_labels() -> None:
    simulator = MotorBearingSimulator(
        SimulatorConfig(duration_seconds=100)
    )

    data = simulator.run(FailureMode.NORMAL)

    assert data["failure_severity"].max() == 0.0
    assert data["anomaly_label"].sum() == 0


def test_failure_severity_increases_over_time() -> None:
    config = SimulatorConfig(
        duration_seconds=100,
        failure_start_seconds=20,
        failure_ramp_seconds=40,
    )
    simulator = MotorBearingSimulator(config)

    data = simulator.run(FailureMode.BEARING_DEGRADATION)

    assert data.loc[0, "failure_severity"] == 0.0
    assert data.loc[40, "failure_severity"] == pytest.approx(0.5)
    assert data.loc[60, "failure_severity"] == pytest.approx(1.0)


def test_bearing_failure_reduces_bearing_health() -> None:
    config = SimulatorConfig(
        duration_seconds=100,
        failure_start_seconds=0,
        failure_ramp_seconds=50,
    )
    simulator = MotorBearingSimulator(config)

    data = simulator.run(
        FailureMode.BEARING_DEGRADATION,
        seed=10,
    )

    assert data.iloc[-1]["bearing_health"] < 1.0
    assert data.iloc[-1]["vibration_mm_s"] > data.iloc[0]["vibration_mm_s"]


def test_simulation_is_reproducible_with_same_seed() -> None:
    simulator = MotorBearingSimulator(
        SimulatorConfig(duration_seconds=100)
    )

    first = simulator.run(FailureMode.LUBRICATION_FAILURE, seed=123)
    second = simulator.run(FailureMode.LUBRICATION_FAILURE, seed=123)

    pd.testing.assert_frame_equal(first, second)


def test_invalid_failure_mode_raises_error() -> None:
    simulator = MotorBearingSimulator(
        SimulatorConfig(duration_seconds=10)
    )

    with pytest.raises(ValueError, match="Unsupported failure_mode"):
        simulator.run("invalid_failure")


def test_failure_severity_stays_between_zero_and_one() -> None:
    simulator = MotorBearingSimulator(
        SimulatorConfig(duration_seconds=100)
    )

    data = simulator.run(FailureMode.COOLING_FAILURE)

    assert data["failure_severity"].between(0.0, 1.0).all()
