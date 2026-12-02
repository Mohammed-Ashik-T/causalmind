
from __future__ import annotations

from pathlib import Path

import pandas as pd

from causalmind.data_engineering import (
    validate_sensor_dataframe,
)
from causalmind.features import (
    FeatureConfig,
    SENSOR_COLUMNS,
    create_features,
    get_feature_columns,
)
from causalmind.failure_prediction.labeling import (
    create_future_failure_labels,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "robustness_v1"
)

MANIFEST_PATH = RAW_DIR / "manifest.csv"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "robustness_v1"
)

HORIZON_SECONDS = 300.0
EXPECTED_SAMPLING_INTERVAL = 1.0

SPLITS = (
    "train",
    "validation",
    "unseen_test",
)

TARGET_COLUMN = "failure_prediction_label"

RUN_METADATA_COLUMNS = [
    "run_id",
    "time_seconds",
    "failure_mode",
    "failure_severity",
    "failure_active",
    "anomaly_label",
]

EXPERIMENT_METADATA_COLUMNS = [
    "split",
    "shift_type",
    "seed",
    "physical_failure_start_seconds",
    "label_failure_onset_seconds",
    "duration_seconds",
    "sample_interval_seconds",
    "failure_ramp_seconds",
    "precursor_duration_seconds",
    "ambient_temperature_c",
    "base_temperature_c",
    "base_vibration_mm_s",
    "base_current_a",
    "base_load",
    "sensor_noise_temperature",
    "sensor_noise_vibration",
    "sensor_noise_current",
]


def load_manifest() -> pd.DataFrame:
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST_PATH}"
        )

    manifest = pd.read_csv(MANIFEST_PATH)

    required_columns = {
        "run_id",
        "split",
        "shift_type",
        "failure_mode",
        "file_path",
        *EXPERIMENT_METADATA_COLUMNS,
    }

    missing = required_columns - set(manifest.columns)

    if missing:
        raise ValueError(
            f"Manifest is missing columns: {sorted(missing)}"
        )

    if manifest["run_id"].duplicated().any():
        raise ValueError(
            "Duplicate run IDs found in manifest."
        )

    invalid_splits = (
        set(manifest["split"].dropna().unique())
        - set(SPLITS)
    )

    if invalid_splits:
        raise ValueError(
            f"Unexpected splits found: {invalid_splits}"
        )

    return manifest


def load_and_validate_run(
    record: pd.Series,
) -> pd.DataFrame:

    run_id = str(record["run_id"])

    file_path = PROJECT_ROOT / str(
        record["file_path"]
    )

    if not file_path.exists():
        raise FileNotFoundError(
            f"Raw run file not found: {file_path}"
        )

    dataframe = pd.read_csv(file_path)

    if "run_id" not in dataframe.columns:
        raise ValueError(
            f"Missing run_id in {file_path.name}"
        )

    observed_ids = dataframe["run_id"].dropna().unique()

    if len(observed_ids) != 1:
        raise ValueError(
            f"{file_path.name} must contain exactly one run_id."
        )

    if str(observed_ids[0]) != run_id:
        raise ValueError(
            f"Manifest/file run ID mismatch: {run_id}"
        )

    if str(dataframe["failure_mode"].iloc[0]) != str(
        record["failure_mode"]
    ):
        raise ValueError(
            f"Failure mode mismatch for {run_id}"
        )

    report = validate_sensor_dataframe(
        dataframe,
        expected_sample_interval=EXPECTED_SAMPLING_INTERVAL,
    )

    errors = [
        issue.message
        for issue in report.issues
        if str(issue.severity).lower().endswith("error")
    ]

    if errors:
        raise ValueError(
            f"Validation failed for {run_id}:\n"
            + "\n".join(errors)
        )

    return dataframe


def prepare_single_run(
    dataframe: pd.DataFrame,
    record: pd.Series,
    feature_config: FeatureConfig,
) -> pd.DataFrame:

    run_id = str(record["run_id"])

    dataframe = dataframe.sort_values(
        "time_seconds"
    ).reset_index(drop=True)

    featured = create_features(
        dataframe,
        config=feature_config,
    )

    feature_columns = get_feature_columns(
        feature_config
    )

    missing_features = (
        set(feature_columns)
        - set(featured.columns)
    )

    if missing_features:
        raise ValueError(
            f"Feature generation failed for {run_id}: "
            f"{sorted(missing_features)}"
        )

    featured = featured.dropna(
        subset=feature_columns
    ).copy()

    if featured.empty:
        raise ValueError(
            f"No rows remain after feature engineering: {run_id}"
        )

    # Attach run-level experiment metadata.
    # These columns are for analysis, not model input.
    for column in EXPERIMENT_METADATA_COLUMNS:
        if column == "split":
            continue

        featured[column] = record[column]

    featured["split"] = record["split"]

    # Apply the same 300-second prediction target
    # used by the baseline experiment.
    labeled = create_future_failure_labels(
        featured,
        horizon_seconds=HORIZON_SECONDS,
    )

    output_columns = (
        list(SENSOR_COLUMNS)
        + feature_columns
        + [TARGET_COLUMN]
        + RUN_METADATA_COLUMNS
        + EXPERIMENT_METADATA_COLUMNS
    )

    output_columns = list(
        dict.fromkeys(output_columns)
    )

    missing_output_columns = (
        set(output_columns)
        - set(labeled.columns)
    )

    if missing_output_columns:
        raise ValueError(
            f"Missing output columns for {run_id}: "
            f"{sorted(missing_output_columns)}"
        )

    result = labeled[output_columns].copy()

    if result.empty:
        raise ValueError(
            f"No eligible prediction rows for {run_id}"
        )

    return result.reset_index(drop=True)


def verify_run_isolation(
    datasets: dict[str, pd.DataFrame],
) -> None:

    run_sets = {
        name: set(dataframe["run_id"].unique())
        for name, dataframe in datasets.items()
    }

    for first, second in (
        ("train", "validation"),
        ("train", "unseen_test"),
        ("validation", "unseen_test"),
    ):
        overlap = run_sets[first] & run_sets[second]

        if overlap:
            raise RuntimeError(
                f"Run leakage between {first} and {second}: "
                f"{sorted(overlap)}"
            )

    print("\nRun isolation check: PASSED")


def verify_manifest_coverage(
    manifest: pd.DataFrame,
    datasets: dict[str, pd.DataFrame],
) -> None:

    for split in SPLITS:

        expected = set(
            manifest.loc[
                manifest["split"] == split,
                "run_id",
            ].astype(str)
        )

        observed = set(
            datasets[split]["run_id"].astype(str).unique()
        )

        if expected != observed:
            raise RuntimeError(
                f"Manifest coverage mismatch for {split}. "
                f"Missing: {expected - observed}; "
                f"Unexpected: {observed - expected}"
            )

    print("Manifest coverage check: PASSED")


def print_dataset_summary(
    split_name: str,
    dataframe: pd.DataFrame,
) -> None:

    print("\n" + "=" * 64)
    print(f"{split_name.upper()} DATASET")
    print("=" * 64)

    print(f"Rows: {len(dataframe):,}")
    print(f"Runs: {dataframe['run_id'].nunique()}")

    print("\nFailure prediction labels:")

    print(
        dataframe[TARGET_COLUMN]
        .value_counts()
        .sort_index()
        .to_string()
    )

    print("\nFailure scenarios:")

    print(
        dataframe["failure_mode"]
        .value_counts()
        .sort_index()
        .to_string()
    )

    if split_name == "unseen_test":

        print("\nDistribution shifts:")

        print(
            dataframe.groupby(
                "shift_type"
            ).agg(
                runs=("run_id", "nunique"),
                rows=(TARGET_COLUMN, "size"),
                positive_labels=(TARGET_COLUMN, "sum"),
            ).to_string()
        )


def prepare_partition(
    manifest: pd.DataFrame,
    split_name: str,
    feature_config: FeatureConfig,
) -> pd.DataFrame:

    records = manifest.loc[
        manifest["split"] == split_name
    ].copy()

    if records.empty:
        raise ValueError(
            f"No manifest records found for {split_name}"
        )

    prepared_runs: list[pd.DataFrame] = []

    print(f"\nPreparing {split_name}: {len(records)} runs")

    for index, (_, record) in enumerate(
        records.iterrows(),
        start=1,
    ):

        raw = load_and_validate_run(record)

        prepared = prepare_single_run(
            dataframe=raw,
            record=record,
            feature_config=feature_config,
        )

        prepared_runs.append(prepared)

        print(
            f"  [{index:03d}/{len(records):03d}] "
            f"{record['run_id']} | "
            f"{len(raw):,} raw -> "
            f"{len(prepared):,} prepared"
        )

    result = pd.concat(
        prepared_runs,
        ignore_index=True,
    )

    if result["run_id"].nunique() != len(records):
        raise RuntimeError(
            f"Unexpected run count after preparing {split_name}"
        )

    return result


def save_partition(
    split_name: str,
    dataframe: pd.DataFrame,
) -> None:

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / f"{split_name}.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False,
    )

    print(f"\nSaved: {output_path}")


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - ROBUSTNESS DATASET PREPARATION")
    print("=" * 72)

    manifest = load_manifest()

    print(f"Manifest runs: {len(manifest)}")

    feature_config = FeatureConfig()

    datasets: dict[str, pd.DataFrame] = {}

    for split_name in SPLITS:

        prepared = prepare_partition(
            manifest=manifest,
            split_name=split_name,
            feature_config=feature_config,
        )

        datasets[split_name] = prepared

        print_dataset_summary(
            split_name,
            prepared,
        )

        save_partition(
            split_name,
            prepared,
        )

    verify_run_isolation(datasets)

    verify_manifest_coverage(
        manifest,
        datasets,
    )

    print("\n" + "=" * 72)
    print("ROBUSTNESS DATASET PREPARATION COMPLETED")
    print("=" * 72)

    for split_name, dataframe in datasets.items():

        print(
            f"{split_name:12s} | "
            f"{len(dataframe):,} rows | "
            f"{dataframe['run_id'].nunique()} runs"
        )


if __name__ == "__main__":
    main()
