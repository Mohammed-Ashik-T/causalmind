
import pandas as pd
import pytest

from causalmind.failure_prediction.labeling import (
    create_future_failure_labels,
)


def make_run(
    run_id: str,
    failure_mode: str,
    times: list[int],
    failure_onset: int | None,
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "run_id": run_id,
            "time_seconds": times,
            "failure_mode": failure_mode,
            "failure_active": [
                int(
                    failure_onset is not None
                    and time >= failure_onset
                )
                for time in times
            ],
            "temperature_c": [55.0] * len(times),
        }
    )


def test_labels_failure_within_future_horizon():
    dataframe = make_run(
        "run_1",
        "bearing_degradation",
        list(range(0, 1301, 100)),
        1200,
    )

    result = create_future_failure_labels(
        dataframe,
        horizon_seconds=300,
    )

    labels = result.set_index(
        "time_seconds"
    )["failure_prediction_label"]

    assert labels.loc[800] == 0
    assert labels.loc[900] == 1
    assert labels.loc[1100] == 1

    # Failure onset and post-failure rows are excluded.
    assert 1200 not in labels.index


def test_normal_run_has_only_negative_labels():
    dataframe = make_run(
        "normal_1",
        "normal",
        list(range(0, 1000, 100)),
        None,
    )

    result = create_future_failure_labels(dataframe)

    assert result["failure_prediction_label"].eq(0).all()


def test_failure_run_excludes_post_onset_rows():
    dataframe = make_run(
        "run_2",
        "overload",
        list(range(0, 1500, 100)),
        1000,
    )

    result = create_future_failure_labels(dataframe)

    assert result["time_seconds"].max() < 1000


def test_input_dataframe_is_not_modified():
    dataframe = make_run(
        "run_3",
        "cooling_failure",
        list(range(0, 1300, 100)),
        1200,
    )

    original = dataframe.copy(deep=True)

    create_future_failure_labels(dataframe)

    pd.testing.assert_frame_equal(
        dataframe,
        original,
    )


def test_rejects_invalid_horizon():
    dataframe = make_run(
        "normal_2",
        "normal",
        [0, 1, 2],
        None,
    )

    with pytest.raises(ValueError):
        create_future_failure_labels(
            dataframe,
            horizon_seconds=0,
        )


def test_rejects_failure_run_without_failure_onset():
    dataframe = make_run(
        "run_4",
        "lubrication_failure",
        [0, 1, 2],
        None,
    )

    with pytest.raises(ValueError):
        create_future_failure_labels(dataframe)


def test_rejects_duplicate_timestamps():
    dataframe = make_run(
        "run_5",
        "normal",
        [0, 1, 1, 2],
        None,
    )

    with pytest.raises(ValueError):
        create_future_failure_labels(dataframe)
