
from __future__ import annotations

from pathlib import Path

import pandas as pd

from causalmind.data_engineering import (
    validate_sensor_dataframe,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "data" / "synthetic"


def main() -> None:
    dataset_paths = sorted(
        DATASET_DIR.glob("*.csv")
    )

    if not dataset_paths:
        raise FileNotFoundError(
            f"No CSV datasets found in {DATASET_DIR}"
        )

    overall_valid = True

    print("=" * 70)
    print("CAUSALMIND - DATASET VALIDATION")
    print("=" * 70)

    for dataset_path in dataset_paths:
        dataframe = pd.read_csv(dataset_path)

        report = validate_sensor_dataframe(
            dataframe=dataframe,
            dataset_name=dataset_path.name,
            expected_sample_interval=1.0,
        )

        status = "VALID" if report.valid else "INVALID"
        overall_valid &= report.valid

        print(f"\nDataset: {report.dataset_name}")
        print(f"Rows: {report.total_rows}")
        print(f"Status: {status}")
        print(f"Errors: {report.error_count}")
        print(f"Warnings: {report.warning_count}")

        for issue in report.issues:
            print(
                f"  [{issue.severity.upper()}] "
                f"{issue.code}: {issue.message} "
                f"(rows={issue.row_count})"
            )

    print("\n" + "=" * 70)

    if overall_valid:
        print("ALL DATASETS PASSED VALIDATION")
    else:
        print("ONE OR MORE DATASETS FAILED VALIDATION")

    print("=" * 70)

    if not overall_valid:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
