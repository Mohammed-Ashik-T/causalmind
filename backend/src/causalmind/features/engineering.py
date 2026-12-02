
from __future__ import annotations

import pandas as pd

from causalmind.features.config import FeatureConfig


SENSOR_COLUMNS = (
    "temperature_c",
    "vibration_mm_s",
    "motor_current_a",
    "operating_load",
    "lubrication_quality",
    "cooling_effectiveness",
    "bearing_health",
)

ROLLING_STATISTICS = (
    "mean",
    "std",
    "min",
    "max",
)


def get_feature_columns(
    config: FeatureConfig | None = None,
) -> list[str]:
    """
    Return the exact model input feature names.
    """

    config = config or FeatureConfig()

    columns: list[str] = []

    for sensor in SENSOR_COLUMNS:
        for window in config.rolling_windows:
            for statistic in ROLLING_STATISTICS:
                columns.append(
                    f"{sensor}_rolling_{statistic}_{window}s"
                )

        columns.append(
            f"{sensor}_change_1s"
        )

    return columns


def create_features(
    dataframe: pd.DataFrame,
    config: FeatureConfig | None = None,
) -> pd.DataFrame:
    """
    Generate rolling statistical and change features.

    The input dataframe is not modified.

    Rolling features are calculated using the current and
    previous observations only. No future observations are
    used to calculate a feature.
    """

    config = config or FeatureConfig()

    if dataframe.empty:
        raise ValueError(
            "Cannot create features from an empty dataset."
        )

    missing_columns = sorted(
        set(SENSOR_COLUMNS) - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            "Missing sensor columns: "
            + ", ".join(missing_columns)
        )

    if "time_seconds" not in dataframe.columns:
        raise ValueError(
            "Missing required column: time_seconds"
        )

    if not dataframe["time_seconds"].is_monotonic_increasing:
        raise ValueError(
            "Timestamps must be monotonically increasing."
        )

    if dataframe["time_seconds"].duplicated().any():
        raise ValueError(
            "Duplicate timestamps are not allowed."
        )

    result = dataframe.copy()

    feature_data: dict[str, pd.Series] = {}

    for sensor in SENSOR_COLUMNS:
        values = pd.to_numeric(
            result[sensor],
            errors="raise",
        )

        if values.isna().any():
            raise ValueError(
                f"Sensor '{sensor}' contains missing values."
            )

        for window in config.rolling_windows:
            rolling = values.rolling(
                window=window,
                min_periods=window,
            )

            feature_data[
                f"{sensor}_rolling_mean_{window}s"
            ] = rolling.mean()

            feature_data[
                f"{sensor}_rolling_std_{window}s"
            ] = rolling.std(ddof=0)

            feature_data[
                f"{sensor}_rolling_min_{window}s"
            ] = rolling.min()

            feature_data[
                f"{sensor}_rolling_max_{window}s"
            ] = rolling.max()

        feature_data[
            f"{sensor}_change_1s"
        ] = values.diff()

    features = pd.DataFrame(
        feature_data,
        index=result.index,
    )

    result = pd.concat(
        [result, features],
        axis=1,
    )

    return result
