
from __future__ import annotations

import pandas as pd


def chronological_split(
    dataframe: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
) -> dict[str, pd.DataFrame]:
    """
    Split a dataframe chronologically without shuffling.

    The remaining fraction is assigned to the test partition.

    Returns:
        Dictionary containing train, validation, and test
        dataframes in chronological order.
    """

    if dataframe.empty:
        raise ValueError(
            "Cannot split an empty dataframe."
        )

    if not 0 < train_fraction < 1:
        raise ValueError(
            "train_fraction must be between 0 and 1."
        )

    if not 0 < validation_fraction < 1:
        raise ValueError(
            "validation_fraction must be between 0 and 1."
        )

    if train_fraction + validation_fraction >= 1:
        raise ValueError(
            "Train and validation fractions must sum to less than 1."
        )

    row_count = len(dataframe)

    train_end = int(
        row_count * train_fraction
    )

    validation_end = int(
        row_count
        * (train_fraction + validation_fraction)
    )

    if train_end == 0:
        raise ValueError(
            "Training partition would be empty."
        )

    if validation_end <= train_end:
        raise ValueError(
            "Validation partition would be empty."
        )

    if validation_end >= row_count:
        raise ValueError(
            "Test partition would be empty."
        )

    return {
        "train": dataframe.iloc[
            :train_end
        ].copy(),

        "validation": dataframe.iloc[
            train_end:validation_end
        ].copy(),

        "test": dataframe.iloc[
            validation_end:
        ].copy(),
    }
