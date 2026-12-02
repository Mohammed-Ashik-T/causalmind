
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = {
    "run_id",
    "time_seconds",
    "failure_mode",
    "failure_active",
}


def create_future_failure_labels(
    dataframe: pd.DataFrame,
    *,
    horizon_seconds: float = 300.0,
) -> pd.DataFrame:
    """
    Create a future-failure classification target.

    A row is positive when a failure begins within the next
    horizon_seconds, while the machine is still before failure onset.

    Rows at or after failure onset are excluded from the output.

    Normal runs receive negative labels for all eligible rows.

    The function does not modify the input dataframe.
    """

    if dataframe.empty:
        raise ValueError("Input dataframe must not be empty.")

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if not np.isfinite(horizon_seconds) or horizon_seconds <= 0:
        raise ValueError(
            "horizon_seconds must be a positive finite number."
        )

    data = dataframe.copy()

    if data["run_id"].isna().any():
        raise ValueError("run_id must not contain missing values.")

    if data["failure_mode"].isna().any():
        raise ValueError("failure_mode must not contain missing values.")

    data["time_seconds"] = pd.to_numeric(
        data["time_seconds"],
        errors="raise",
    )

    if not np.isfinite(data["time_seconds"]).all():
        raise ValueError("time_seconds must contain finite values.")

    active_values = pd.to_numeric(
        data["failure_active"],
        errors="raise",
    )

    if not active_values.isin([0, 1]).all():
        raise ValueError(
            "failure_active must contain only 0 or 1."
        )

    data["failure_active"] = active_values.astype(np.int8)

    if data.duplicated(["run_id", "time_seconds"]).any():
        raise ValueError(
            "Duplicate timestamps found within a run."
        )

    labeled_runs: list[pd.DataFrame] = []

    for run_id, run in data.groupby(
        "run_id",
        sort=False,
    ):
        run = run.sort_values(
            "time_seconds"
        ).copy()

        if run["failure_mode"].nunique() != 1:
            raise ValueError(
                f"Run {run_id} contains multiple failure modes."
            )

        failure_mode = str(
            run["failure_mode"].iloc[0]
        )

        failure_times = run.loc[
            run["failure_active"] == 1,
            "time_seconds",
        ]

        if failure_mode == "normal":
            if not failure_times.empty:
                raise ValueError(
                    f"Normal run {run_id} has active failure labels."
                )

            run["failure_prediction_label"] = np.int8(0)

            labeled_runs.append(run)
            continue

        if failure_times.empty:
            raise ValueError(
                f"Failure run {run_id} has no failure onset."
            )

        failure_onset = float(
            failure_times.min()
        )

        # Only predict while the machine is still pre-failure.
        eligible = run.loc[
            run["time_seconds"] < failure_onset
        ].copy()

        time_to_failure = (
            failure_onset - eligible["time_seconds"]
        )

        eligible["failure_prediction_label"] = (
            (time_to_failure > 0)
            & (time_to_failure <= horizon_seconds)
        ).astype(np.int8)

        labeled_runs.append(eligible)

    if not labeled_runs:
        raise ValueError(
            "No eligible rows were produced."
        )

    result = pd.concat(
        labeled_runs,
        ignore_index=True,
    )

    if result.empty:
        raise ValueError(
            "No eligible rows remain after labeling."
        )

    result["failure_prediction_label"] = (
        result["failure_prediction_label"].astype(np.int8)
    )

    return result
