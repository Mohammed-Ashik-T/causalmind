
from __future__ import annotations

from pathlib import Path

import pandas as pd

from causalmind.data_engineering import (
    grouped_run_split,
    validate_sensor_dataframe,
)
from causalmind.features import (
    FeatureConfig,
    SENSOR_COLUMNS,
    create_features,
    get_feature_columns,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_RUNS_DIR = PROJECT_ROOT / "data" / "synthetic" / "runs"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "run_based"
)

TARGET_COLUMN = "anomaly_label"

METADATA_COLUMNS = [
    "run_id",
    "time_seconds",
    "failure_mode",
    "failure_severity",
    "failure_active",
]

EXPECTED_SAMPLING_INTERVAL = 1.0

SPLIT_SEED = 42


def load_and_validate_runs() -> pd.DataFrame:
    """
    Load all generated run files and validate each run independently.
    """
    if not RAW_RUNS_DIR.exists():
        raise FileNotFoundError(
            f"Run directory does not exist: {RAW_RUNS_DIR}"
        )

    csv_files = sorted(RAW_RUNS_DIR.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV run files found in {RAW_RUNS_DIR}"
        )

    run_dataframes: list[pd.DataFrame] = []
    seen_run_ids: set[str] = set()

    print("=" * 60)
    print("CAUSALMIND - RUN-BASED DATASET PREPARATION")
    print("=" * 60)
    print(f"Run files found: {len(csv_files)}")
    print()

    for file_path in csv_files:
        dataframe = pd.read_csv(file_path)

        if "run_id" not in dataframe.columns:
            raise ValueError(
                f"Missing run_id column in {file_path.name}"
            )

        unique_run_ids = dataframe["run_id"].dropna().unique()

        if len(unique_run_ids) != 1:
            raise ValueError(
                f"{file_path.name} must contain exactly one run_id."
            )

        run_id = str(unique_run_ids[0])

        if run_id in seen_run_ids:
            raise ValueError(
                f"Duplicate run_id found: {run_id}"
            )

        seen_run_ids.add(run_id)

        report = validate_sensor_dataframe(
            dataframe,
            expected_sample_interval=EXPECTED_SAMPLING_INTERVAL,
        )

        # Determine validity from the actual validation issues.
        issues = report.issues

        error_messages = [
            issue.message
            for issue in issues
            if str(issue.severity).lower().endswith("error")
        ]

        warning_count = sum(
            1
            for issue in issues
            if str(issue.severity).lower().endswith("warning")
        )

        if error_messages:
            raise ValueError(
                f"Dataset validation failed for {run_id}:\n"
                + "\n".join(error_messages)
            )

        if warning_count:
            print(
                f"  Warnings for {run_id}: {warning_count}"
            )

        run_dataframes.append(dataframe)

        print(
            f"Validated: {run_id} "
            f"| rows={len(dataframe)}"
        )

    combined_dataframe = pd.concat(
        run_dataframes,
        ignore_index=True,
    )

    print()
    print(f"Validated runs: {len(seen_run_ids)}")
    print(f"Combined raw rows: {len(combined_dataframe)}")

    return combined_dataframe


def create_run_split(
    dataframe: pd.DataFrame,
) -> dict[str, set[str]]:
    """
    Assign complete run IDs to train, validation, and test.
    """
    splits = grouped_run_split(
        dataframe,
        train_fraction=0.70,
        validation_fraction=0.15,
        seed=SPLIT_SEED,
    )

    print()
    print("Run-level split summary:")

    for split_name, run_ids in splits.items():
        split_dataframe = dataframe[
            dataframe["run_id"].isin(run_ids)
        ]

        scenario_counts = (
            split_dataframe[["run_id", "failure_mode"]]
            .drop_duplicates()
            ["failure_mode"]
            .value_counts()
            .sort_index()
        )

        print(
            f"\n{split_name.upper()}: "
            f"{len(run_ids)} runs, "
            f"{len(split_dataframe)} raw rows"
        )

        print(scenario_counts.to_string())

    return splits


def prepare_single_run(
    dataframe: pd.DataFrame,
    split_name: str,
    feature_config: FeatureConfig,
) -> pd.DataFrame:
    """
    Engineer features within one run only.
    """
    run_id = str(dataframe["run_id"].iloc[0])

    dataframe = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    featured_dataframe = create_features(
        dataframe,
        config=feature_config,
    )

    feature_columns = get_feature_columns(
        feature_config
    )

    required_columns = (
        feature_columns
        + [TARGET_COLUMN]
        + METADATA_COLUMNS
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in featured_dataframe.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing output columns for {run_id}: "
            f"{missing_columns}"
        )

    featured_dataframe = featured_dataframe.dropna(
        subset=feature_columns
    ).copy()

    featured_dataframe["split"] = split_name

    output_columns = (
        list(SENSOR_COLUMNS)
        +feature_columns
        + [TARGET_COLUMN]
        + METADATA_COLUMNS
        + ["split"]
    )

    featured_dataframe = featured_dataframe[
        output_columns
    ].reset_index(drop=True)

    if featured_dataframe.empty:
        raise ValueError(
            f"No prepared rows remain for run {run_id}"
        )

    return featured_dataframe


def prepare_partition(
    dataframe: pd.DataFrame,
    run_ids: set[str],
    split_name: str,
    feature_config: FeatureConfig,
) -> pd.DataFrame:
    """
    Prepare all runs assigned to one partition.
    """
    partition_runs = dataframe[
        dataframe["run_id"].isin(run_ids)
    ]

    prepared_runs: list[pd.DataFrame] = []

    for run_id, run_dataframe in partition_runs.groupby(
        "run_id",
        sort=True,
    ):
        prepared_run = prepare_single_run(
            dataframe=run_dataframe,
            split_name=split_name,
            feature_config=feature_config,
        )

        prepared_runs.append(prepared_run)

        print(
            f"  {split_name}: {run_id} "
            f"{len(run_dataframe)} raw rows -> "
            f"{len(prepared_run)} prepared rows"
        )

    if not prepared_runs:
        raise ValueError(
            f"No runs assigned to {split_name}"
        )

    return pd.concat(
        prepared_runs,
        ignore_index=True,
    )


def verify_no_run_leakage(
    datasets: dict[str, pd.DataFrame],
) -> None:
    """
    Confirm that no run appears in multiple output partitions.
    """
    run_sets = {
        split_name: set(dataframe["run_id"].unique())
        for split_name, dataframe in datasets.items()
    }

    if run_sets["train"] & run_sets["validation"]:
        raise RuntimeError(
            "Run leakage between train and validation."
        )

    if run_sets["train"] & run_sets["test"]:
        raise RuntimeError(
            "Run leakage between train and test."
        )

    if run_sets["validation"] & run_sets["test"]:
        raise RuntimeError(
            "Run leakage between validation and test."
        )

    print()
    print("Run leakage check: PASSED")


def save_datasets(
    datasets: dict[str, pd.DataFrame],
) -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    for split_name, dataframe in datasets.items():
        output_path = OUTPUT_DIR / f"{split_name}.csv"

        dataframe.to_csv(
            output_path,
            index=False,
        )

        print()
        print(f"Saved {split_name} dataset:")
        print(f"  Path: {output_path}")
        print(f"  Rows: {len(dataframe)}")
        print(
            "  Runs: "
            f"{dataframe['run_id'].nunique()}"
        )

        print("  Class distribution:")
        print(
            dataframe[TARGET_COLUMN]
            .value_counts()
            .sort_index()
            .to_string()
        )


def main() -> None:
    raw_dataframe = load_and_validate_runs()

    splits = create_run_split(raw_dataframe)

    feature_config = FeatureConfig()

    datasets: dict[str, pd.DataFrame] = {}

    for split_name, run_ids in splits.items():
        datasets[split_name] = prepare_partition(
            dataframe=raw_dataframe,
            run_ids=run_ids,
            split_name=split_name,
            feature_config=feature_config,
        )

    verify_no_run_leakage(datasets)

    save_datasets(datasets)

    print()
    print("=" * 60)
    print("RUN-BASED DATASET PREPARATION COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()

