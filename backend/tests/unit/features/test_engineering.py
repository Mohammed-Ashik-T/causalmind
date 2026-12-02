
from __future__ import annotations

import pandas as pd
import pytest

from causalmind.data_engineering import (
    chronological_split,
)
from causalmind.features import (
    FeatureConfig,
    create_features,
    get_feature_columns,
)
from causalmind.simulation import (
    FailureMode,
    MotorBearingSimulator,
    SimulatorConfig,
)


def create_sample_dataframe() -> pd.DataFrame:
    """
    Create a deterministic simulator dataset for tests.
    """

    config = SimulatorConfig(
        duration_seconds=120,
        sample_interval_seconds=1.0,
        failure_start_seconds=20,
        failure_ramp_seconds=40,
    )

    simulator = MotorBearingSimulator(config)

    return simulator.run(
        failure_mode=FailureMode.BEARING_DEGRADATION,
        seed=42,
    )


def test_feature_engineering_creates_expected_features():
    dataframe = create_sample_dataframe()

    config = FeatureConfig(
        rolling_windows=(10, 30),
    )

    result = create_features(
        dataframe,
        config,
    )

    feature_columns = get_feature_columns(
        config,
    )

    assert set(feature_columns).issubset(
        result.columns
    )

    # 7 sensors * (2 rolling windows * 4 statistics
    # + 1 change feature) = 63 features.
    assert len(feature_columns) == 63


def test_feature_engineering_does_not_modify_input():
    dataframe = create_sample_dataframe()

    original = dataframe.copy(deep=True)

    create_features(dataframe)

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )


def test_rolling_features_require_complete_window():
    dataframe = create_sample_dataframe()

    config = FeatureConfig(
        rolling_windows=(10,),
    )

    result = create_features(
        dataframe,
        config,
    )

    feature_name = (
        "temperature_c_rolling_mean_10s"
    )

    # First 9 rows do not have 10 observations.
    assert result[
        feature_name
    ].iloc[:9].isna().all()

    # The 10th row has a complete window.
    assert pd.notna(
        result[feature_name].iloc[9]
    )


def test_feature_engineering_uses_past_and_current_data_only():
    dataframe = create_sample_dataframe()

    config = FeatureConfig(
        rolling_windows=(10,),
    )

    original_features = create_features(
        dataframe,
        config,
    )

    modified = dataframe.copy()

    # Change a future sensor reading.
    modified.loc[100, "temperature_c"] = 200.0

    modified_features = create_features(
        modified,
        config,
    )

    feature_name = (
        "temperature_c_rolling_mean_10s"
    )

    # Future data must not change earlier features.
    pd.testing.assert_series_equal(
        original_features.loc[:99, feature_name],
        modified_features.loc[:99, feature_name],
    )


def test_feature_engineering_rejects_missing_sensor_column():
    dataframe = create_sample_dataframe()

    dataframe = dataframe.drop(
        columns=["vibration_mm_s"]
    )

    with pytest.raises(ValueError):
        create_features(dataframe)


def test_feature_engineering_rejects_duplicate_timestamps():
    dataframe = create_sample_dataframe()

    dataframe.loc[1, "time_seconds"] = 0.0

    with pytest.raises(ValueError):
        create_features(dataframe)


def test_feature_engineering_rejects_out_of_order_timestamps():
    dataframe = create_sample_dataframe()

    dataframe.loc[10, "time_seconds"] = 5.0

    with pytest.raises(ValueError):
        create_features(dataframe)


def test_change_feature_calculates_difference():
    dataframe = create_sample_dataframe()

    config = FeatureConfig(
        rolling_windows=(10,),
    )

    result = create_features(
        dataframe,
        config,
    )

    expected_change = (
        dataframe["temperature_c"].iloc[1]
        - dataframe["temperature_c"].iloc[0]
    )

    actual_change = result[
        "temperature_c_change_1s"
    ].iloc[1]

    assert actual_change == pytest.approx(
        expected_change
    )


def test_feature_configuration_rejects_invalid_window():
    with pytest.raises(ValueError):
        FeatureConfig(
            rolling_windows=(10, 0, 30),
        )


def test_chronological_split_preserves_order():
    dataframe = pd.DataFrame({
        "time_seconds": range(100),
        "value": range(100),
    })

    partitions = chronological_split(
        dataframe
    )

    assert len(partitions["train"]) == 70
    assert len(partitions["validation"]) == 15
    assert len(partitions["test"]) == 15

    assert (
        partitions["train"]["time_seconds"].max()
        <
        partitions["validation"]["time_seconds"].min()
    )

    assert (
        partitions["validation"]["time_seconds"].max()
        <
        partitions["test"]["time_seconds"].min()
    )


def test_chronological_split_rejects_empty_dataframe():
    dataframe = pd.DataFrame()

    with pytest.raises(ValueError):
        chronological_split(dataframe)


def test_chronological_split_rejects_invalid_fractions():
    dataframe = pd.DataFrame({
        "value": range(100),
    })

    with pytest.raises(ValueError):
        chronological_split(
            dataframe,
            train_fraction=0.8,
            validation_fraction=0.3,
        )
