
from __future__ import annotations

import pandas as pd

from causalmind.data_engineering import (
    validate_sensor_dataframe,
)
from causalmind.simulation import (
    FailureMode,
    MotorBearingSimulator,
    SimulatorConfig,
)


def create_valid_dataframe() -> pd.DataFrame:
    config = SimulatorConfig(
        duration_seconds=10,
        sample_interval_seconds=1.0,
        failure_start_seconds=2,
        failure_ramp_seconds=4,
    )

    simulator = MotorBearingSimulator(config)

    return simulator.run(
        failure_mode=FailureMode.BEARING_DEGRADATION,
        seed=42,
    )


def test_valid_simulator_dataset_passes_validation():
    dataframe = create_valid_dataframe()

    report = validate_sensor_dataframe(
        dataframe,
        dataset_name="valid_dataset",
    )

    assert report.valid is True
    assert report.error_count == 0


def test_empty_dataset_fails_validation():
    dataframe = pd.DataFrame()

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is False
    assert any(
        issue.code == "EMPTY_DATASET"
        for issue in report.issues
    )


def test_missing_required_column_fails_validation():
    dataframe = create_valid_dataframe()

    dataframe = dataframe.drop(
        columns=["temperature_c"]
    )

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is False
    assert any(
        issue.code == "MISSING_COLUMNS"
        for issue in report.issues
    )


def test_temperature_below_minimum_fails_validation():
    dataframe = create_valid_dataframe()

    dataframe.loc[0, "temperature_c"] = -10.0

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is False
    assert any(
        issue.code == "VALUE_BELOW_MINIMUM"
        for issue in report.issues
    )


def test_missing_sensor_value_fails_validation():
    dataframe = create_valid_dataframe()

    dataframe.loc[0, "vibration_mm_s"] = float("nan")

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is False
    assert any(
        issue.code == "MISSING_NUMERIC_VALUE"
        for issue in report.issues
    )


def test_duplicate_timestamp_fails_validation():
    dataframe = create_valid_dataframe()

    dataframe.loc[1, "time_seconds"] = 0.0

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is False
    assert any(
        issue.code == "DUPLICATE_TIMESTAMP"
        for issue in report.issues
    )


def test_irregular_sampling_generates_warning():
    dataframe = create_valid_dataframe()

    dataframe.loc[5, "time_seconds"] = 5.5

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is True
    assert report.warning_count > 0
    assert any(
        issue.code == "IRREGULAR_SAMPLING"
        for issue in report.issues
    )


def test_unknown_failure_mode_fails_validation():
    dataframe = create_valid_dataframe()

    dataframe.loc[0, "failure_mode"] = "unknown_failure"

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is False
    assert any(
        issue.code == "UNKNOWN_CATEGORY"
        for issue in report.issues
    )


def test_inconsistent_anomaly_label_fails_validation():
    dataframe = create_valid_dataframe()

    dataframe.loc[5, "anomaly_label"] = 0

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is False
    assert any(
        issue.code == "ANOMALY_LABEL_MISMATCH"
        for issue in report.issues
    )


def test_inconsistent_failure_active_flag_fails_validation():
    dataframe = create_valid_dataframe()

    dataframe.loc[5, "failure_active"] = False

    report = validate_sensor_dataframe(dataframe)

    assert report.valid is False
    assert any(
        issue.code == "FAILURE_ACTIVE_MISMATCH"
        for issue in report.issues
    )
