
from pathlib import Path

import pandas as pd

from causalmind.failure_prediction.labeling import (
    create_future_failure_labels,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "run_based"
)

OUTPUT_DIRECTORY = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "failure_prediction"
)

HORIZON_SECONDS = 300.0

SPLITS = (
    "train",
    "validation",
    "test",
)


def prepare_split(
    split_name: str,
) -> pd.DataFrame:
    input_path = (
        INPUT_DIRECTORY
        / f"{split_name}.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    dataframe = pd.read_csv(input_path)

    print(
        f"\nPreparing {split_name}: "
        f"{len(dataframe):,} input rows"
    )

    labeled = create_future_failure_labels(
        dataframe,
        horizon_seconds=HORIZON_SECONDS,
    )

    output_path = (
        OUTPUT_DIRECTORY
        / f"{split_name}.csv"
    )

    labeled.to_csv(
        output_path,
        index=False,
    )

    print(
        f"Eligible rows: {len(labeled):,}"
    )

    print(
        "Runs:",
        labeled["run_id"].nunique(),
    )

    print(
        "Failure prediction labels:"
    )

    print(
        labeled[
            "failure_prediction_label"
        ].value_counts().sort_index()
    )

    print(
        f"Saved: {output_path}"
    )

    return labeled


def main() -> None:
    print("=" * 64)
    print(
        "CAUSALMIND - FAILURE PREDICTION DATASET PREPARATION"
    )
    print("=" * 64)

    OUTPUT_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    prepared_splits = {}

    for split_name in SPLITS:
        prepared_splits[split_name] = prepare_split(
            split_name
        )

    # Confirm that machine runs remain isolated
    # across train, validation, and test.
    run_sets = {
        split_name: set(
            dataframe["run_id"].unique()
        )
        for split_name, dataframe
        in prepared_splits.items()
    }

    if run_sets["train"] & run_sets["validation"]:
        raise RuntimeError(
            "Run leakage detected between train and validation."
        )

    if run_sets["train"] & run_sets["test"]:
        raise RuntimeError(
            "Run leakage detected between train and test."
        )

    if run_sets["validation"] & run_sets["test"]:
        raise RuntimeError(
            "Run leakage detected between validation and test."
        )

    print("\nRun leakage check: PASSED")

    print("\nDataset preparation completed.")


if __name__ == "__main__":
    main()
