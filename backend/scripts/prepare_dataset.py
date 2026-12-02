
from __future__ import annotations

from pathlib import Path

import pandas as pd

from causalmind.data_engineering import (
    chronological_split,
    validate_sensor_dataframe,
)
from causalmind.features import (
    FeatureConfig,
    create_features,
    get_feature_columns,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "synthetic"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TARGET_COLUMN = "anomaly_label"

METADATA_COLUMNS = [
    "run_id",
    "time_seconds",
    "failure_mode",
    "failure_severity",
    "failure_active",
]


def prepare_partition(
    dataframe: pd.DataFrame,
    *,
    run_id: str,
    split_name: str,
    feature_config: FeatureConfig,
) -> pd.DataFrame:
    """
    Engineer features for one chronological partition.

    Rolling windows are calculated independently within each
    partition. Rows without complete rolling windows are removed.

    The source dataframe is not modified.
    """

    if dataframe.empty:
        raise ValueError(
            f"Cannot prepare an empty partition: {split_name}"
        )

    engineered = create_features(
        dataframe,
        config=feature_config,
    )

    feature_columns = get_feature_columns(
        feature_config
    )

    # Remove rows that do not have complete rolling features.
    engineered = engineered.dropna(
        subset=feature_columns
    ).copy()

    if engineered.empty:
        raise ValueError(
            f"Partition '{split_name}' contains no rows "
            "after rolling-feature preparation."
        )

    engineered["run_id"] = run_id
    engineered["split"] = split_name

    output_columns = [
        *feature_columns,
        TARGET_COLUMN,
        *METADATA_COLUMNS,
        "split",
    ]

    missing_output_columns = sorted(
        set(output_columns) - set(engineered.columns)
    )

    if missing_output_columns:
        raise ValueError(
            "Missing output columns: "
            + ", ".join(missing_output_columns)
        )

    return engineered[output_columns].copy()


def prepare_dataset_file(
    dataset_path: Path,
    *,
    feature_config: FeatureConfig,
) -> dict[str, pd.DataFrame]:
    """
    Validate and prepare one raw simulator dataset.

    Returns:
        Prepared train, validation, and test partitions.
    """

    dataframe = pd.read_csv(dataset_path)

    validation_report = validate_sensor_dataframe(
        dataframe,
        dataset_name=dataset_path.name,
        expected_sample_interval=1.0,
    )

    if not validation_report.valid:
        raise ValueError(
            f"Dataset failed validation: "
            f"{dataset_path.name}\n"
            f"Issues: {validation_report.issues}"
        )

    partitions = chronological_split(
        dataframe,
        train_fraction=0.70,
        validation_fraction=0.15,
    )

    run_id = dataset_path.stem

    prepared_partitions: dict[
        str,
        pd.DataFrame
    ] = {}

    print(
        f"\nPreparing dataset: {run_id}"
    )

    for split_name, partition in partitions.items():
        prepared = prepare_partition(
            partition,
            run_id=run_id,
            split_name=split_name,
            feature_config=feature_config,
        )

        prepared_partitions[split_name] = prepared

        print(
            f"  {split_name}: "
            f"{len(partition)} raw rows -> "
            f"{len(prepared)} prepared rows"
        )

    return prepared_partitions


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset_paths = sorted(
        RAW_DIR.glob("*.csv")
    )

    if not dataset_paths:
        raise FileNotFoundError(
            f"No CSV datasets found in {RAW_DIR}"
        )

    feature_config = FeatureConfig()

    prepared_partitions: dict[
        str,
        list[pd.DataFrame]
    ] = {
        "train": [],
        "validation": [],
        "test": [],
    }

    for dataset_path in dataset_paths:
        prepared = prepare_dataset_file(
            dataset_path,
            feature_config=feature_config,
        )

        for split_name, dataframe in prepared.items():
            prepared_partitions[
                split_name
            ].append(dataframe)

    for split_name, frames in prepared_partitions.items():
        if not frames:
            raise ValueError(
                f"No prepared datasets for split '{split_name}'."
            )

        combined = pd.concat(
            frames,
            ignore_index=True,
        )

        output_path = (
            OUTPUT_DIR / f"{split_name}.csv"
        )

        combined.to_csv(
            output_path,
            index=False,
        )

        print(
            f"\nSaved {split_name} dataset:"
        )
        print(f"  Path: {output_path}")
        print(f"  Rows: {len(combined)}")
        print("  Class distribution:")

        print(
            combined[TARGET_COLUMN].value_counts(
                dropna=False
            )
        )

    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()
