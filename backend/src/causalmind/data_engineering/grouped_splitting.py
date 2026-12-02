
from __future__ import annotations

from collections.abc import Hashable

import numpy as np
import pandas as pd


def grouped_run_split(
    dataframe: pd.DataFrame,
    train_fraction: float = 0.70,
    validation_fraction: float = 0.15,
    seed: int = 42,
) -> dict[str, set[Hashable]]:
    """
    Split complete machine runs into train, validation, and test groups.

    Every run must belong to exactly one failure_mode.
    Runs are shuffled independently within each failure scenario.

    Returns:
        Dictionary containing sets of run IDs for each split.
    """
    required_columns = {"run_id", "failure_mode"}

    missing_columns = required_columns - set(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if dataframe.empty:
        raise ValueError("Cannot split an empty dataframe.")

    if dataframe["run_id"].isna().any():
        raise ValueError("run_id cannot contain missing values.")

    if dataframe["failure_mode"].isna().any():
        raise ValueError("failure_mode cannot contain missing values.")

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between 0 and 1.")

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")

    if train_fraction + validation_fraction >= 1:
        raise ValueError(
            "Train and validation fractions must sum to less than 1."
        )

    # A run must never contain multiple failure scenarios.
    modes_per_run = dataframe.groupby("run_id")["failure_mode"].nunique()

    invalid_runs = modes_per_run[modes_per_run != 1]
    if not invalid_runs.empty:
        raise ValueError(
            "Each run_id must map to exactly one failure_mode. "
            f"Invalid run IDs: {invalid_runs.index.tolist()[:10]}"
        )

    run_metadata = (
        dataframe[["run_id", "failure_mode"]]
        .drop_duplicates()
        .sort_values(["failure_mode", "run_id"])
    )

    rng = np.random.default_rng(seed)

    splits: dict[str, set[Hashable]] = {
        "train": set(),
        "validation": set(),
        "test": set(),
    }

    for failure_mode, scenario_runs in run_metadata.groupby(
        "failure_mode",
        sort=True,
    ):
        run_ids = scenario_runs["run_id"].tolist()

        run_count = len(run_ids)

        train_count = int(run_count * train_fraction)
        validation_count = int(
            run_count * validation_fraction
        )
        test_count = run_count - train_count - validation_count

        if min(train_count, validation_count, test_count) < 1:
            raise ValueError(
                f"Scenario '{failure_mode}' has {run_count} runs, "
                "which is insufficient for the requested split."
            )

        shuffled_ids = rng.permutation(run_ids).tolist()

        train_ids = shuffled_ids[:train_count]
        validation_ids = shuffled_ids[
            train_count:train_count + validation_count
        ]
        test_ids = shuffled_ids[
            train_count + validation_count:
        ]

        splits["train"].update(train_ids)
        splits["validation"].update(validation_ids)
        splits["test"].update(test_ids)

    # Verify that no run appears in more than one partition.
    train_ids = splits["train"]
    validation_ids = splits["validation"]
    test_ids = splits["test"]

    if train_ids & validation_ids:
        raise RuntimeError("Run leakage between train and validation.")

    if train_ids & test_ids:
        raise RuntimeError("Run leakage between train and test.")

    if validation_ids & test_ids:
        raise RuntimeError("Run leakage between validation and test.")

    all_run_ids = set(run_metadata["run_id"])

    assigned_run_ids = train_ids | validation_ids | test_ids

    if assigned_run_ids != all_run_ids:
        raise RuntimeError(
            "Some run IDs were not assigned to a split."
        )

    return splits
