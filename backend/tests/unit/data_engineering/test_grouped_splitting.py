
import pandas as pd
import pytest

from causalmind.data_engineering.grouped_splitting import (
    grouped_run_split,
)


def create_run_dataframe(
    runs_per_scenario: int = 20,
) -> pd.DataFrame:
    rows = []

    scenarios = [
        "normal",
        "bearing_degradation",
        "lubrication_failure",
        "cooling_failure",
        "overload",
    ]

    for scenario in scenarios:
        for run_number in range(1, runs_per_scenario + 1):
            run_id = f"{scenario}_run_{run_number:03d}"

            # Each run has multiple rows.
            for time_seconds in range(5):
                rows.append(
                    {
                        "run_id": run_id,
                        "failure_mode": scenario,
                        "time_seconds": time_seconds,
                    }
                )

    return pd.DataFrame(rows)


def test_grouped_split_assigns_expected_run_counts():
    dataframe = create_run_dataframe()

    splits = grouped_run_split(dataframe, seed=123)

    assert len(splits["train"]) == 70
    assert len(splits["validation"]) == 15
    assert len(splits["test"]) == 15


def test_grouped_split_has_no_run_leakage():
    dataframe = create_run_dataframe()

    splits = grouped_run_split(dataframe, seed=123)

    assert not splits["train"] & splits["validation"]
    assert not splits["train"] & splits["test"]
    assert not splits["validation"] & splits["test"]


def test_grouped_split_preserves_all_run_ids():
    dataframe = create_run_dataframe()

    splits = grouped_run_split(dataframe, seed=123)

    assigned_ids = (
        splits["train"]
        | splits["validation"]
        | splits["test"]
    )

    assert assigned_ids == set(dataframe["run_id"].unique())


def test_each_split_contains_all_scenarios():
    dataframe = create_run_dataframe()

    splits = grouped_run_split(dataframe, seed=123)

    for split_name, run_ids in splits.items():
        split_modes = (
            dataframe[dataframe["run_id"].isin(run_ids)]
            ["failure_mode"]
            .unique()
        )

        assert len(split_modes) == 5, split_name


def test_grouped_split_is_reproducible():
    dataframe = create_run_dataframe()

    first = grouped_run_split(dataframe, seed=123)
    second = grouped_run_split(dataframe, seed=123)

    assert first == second


def test_grouped_split_rejects_missing_run_id():
    dataframe = create_run_dataframe()
    dataframe.loc[0, "run_id"] = None

    with pytest.raises(ValueError, match="run_id"):
        grouped_run_split(dataframe)


def test_grouped_split_rejects_run_with_multiple_scenarios():
    dataframe = create_run_dataframe()

    run_id = dataframe.loc[0, "run_id"]
    dataframe.loc[0, "failure_mode"] = "overload"

    with pytest.raises(
        ValueError,
        match="exactly one failure_mode",
    ):
        grouped_run_split(dataframe)


def test_grouped_split_rejects_insufficient_runs():
    dataframe = create_run_dataframe(runs_per_scenario=2)

    with pytest.raises(ValueError, match="insufficient"):
        grouped_run_split(dataframe)
