
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from causalmind.data_engineering.schema import (
    ANOMALY_THRESHOLD,
    BOOLEAN_COLUMNS,
    CATEGORICAL_COLUMNS,
    INTEGER_COLUMNS,
    NUMERIC_COLUMNS,
    REQUIRED_COLUMNS,
    VALID_FAILURE_MODES,
)


Severity = Literal["error", "warning"]


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    code: str
    message: str
    severity: Severity
    row_count: int = 0


@dataclass(slots=True)
class ValidationReport:
    dataset_name: str
    total_rows: int
    valid: bool
    issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def error_count(self) -> int:
        return sum(
            issue.severity == "error"
            for issue in self.issues
        )

    @property
    def warning_count(self) -> int:
        return sum(
            issue.severity == "warning"
            for issue in self.issues
        )

    def add_issue(
        self,
        *,
        code: str,
        message: str,
        severity: Severity,
        row_count: int = 0,
    ) -> None:
        self.issues.append(
            ValidationIssue(
                code=code,
                message=message,
                severity=severity,
                row_count=row_count,
            )
        )

        if severity == "error":
            self.valid = False


def validate_sensor_dataframe(
    dataframe: pd.DataFrame,
    dataset_name: str = "unnamed_dataset",
    expected_sample_interval: float | None = 1.0,
    anomaly_threshold: float = ANOMALY_THRESHOLD,
) -> ValidationReport:
    """
    Validate a CausalMind sensor dataset.

    The function does not modify the input dataframe.
    It returns a report containing errors and warnings.
    """

    report = ValidationReport(
        dataset_name=dataset_name,
        total_rows=len(dataframe),
        valid=True,
    )

    if dataframe.empty:
        report.add_issue(
            code="EMPTY_DATASET",
            message="Dataset contains no rows.",
            severity="error",
        )
        return report

    missing_columns = sorted(
        set(REQUIRED_COLUMNS) - set(dataframe.columns)
    )

    if missing_columns:
        report.add_issue(
            code="MISSING_COLUMNS",
            message=(
                "Missing required columns: "
                + ", ".join(missing_columns)
            ),
            severity="error",
        )

        # We cannot validate fields that do not exist.
        return report

    _validate_numeric_columns(dataframe, report)
    _validate_boolean_columns(dataframe, report)
    _validate_integer_columns(dataframe, report)
    _validate_categorical_columns(dataframe, report)

    # Time-series checks require numeric timestamps.
    if pd.api.types.is_numeric_dtype(dataframe["time_seconds"]):
        _validate_time_series(
            dataframe,
            report,
            expected_sample_interval,
        )

    # Cross-column checks are only meaningful when the
    # corresponding columns contain usable values.
    _validate_label_consistency(
        dataframe,
        report,
        anomaly_threshold,
    )

    return report


def _validate_numeric_columns(
    dataframe: pd.DataFrame,
    report: ValidationReport,
) -> None:
    for column, spec in NUMERIC_COLUMNS.items():
        series = dataframe[column]

        converted = pd.to_numeric(
            series,
            errors="coerce",
        )

        invalid_type_mask = (
            series.notna()
            & converted.isna()
        )

        if invalid_type_mask.any():
            report.add_issue(
                code="NON_NUMERIC_VALUE",
                message=f"Column '{column}' contains non-numeric values.",
                severity="error",
                row_count=int(invalid_type_mask.sum()),
            )

        missing_mask = converted.isna()

        if missing_mask.any():
            report.add_issue(
                code="MISSING_NUMERIC_VALUE",
                message=f"Column '{column}' contains missing values.",
                severity="error",
                row_count=int(missing_mask.sum()),
            )

        values = converted.to_numpy(dtype=float)

        non_finite_mask = (
            converted.notna()
            & ~np.isfinite(values)
        )

        if non_finite_mask.any():
            report.add_issue(
                code="NON_FINITE_VALUE",
                message=f"Column '{column}' contains infinite values.",
                severity="error",
                row_count=int(non_finite_mask.sum()),
            )

        if spec.minimum is not None:
            below_minimum = (
                converted.notna()
                & (converted < spec.minimum)
            )

            if below_minimum.any():
                report.add_issue(
                    code="VALUE_BELOW_MINIMUM",
                    message=(
                        f"Column '{column}' contains values "
                        f"below {spec.minimum}."
                    ),
                    severity="error",
                    row_count=int(below_minimum.sum()),
                )

        if spec.maximum is not None:
            above_maximum = (
                converted.notna()
                & (converted > spec.maximum)
            )

            if above_maximum.any():
                report.add_issue(
                    code="VALUE_ABOVE_MAXIMUM",
                    message=(
                        f"Column '{column}' contains values "
                        f"above {spec.maximum}."
                    ),
                    severity="error",
                    row_count=int(above_maximum.sum()),
                )


def _validate_boolean_columns(
    dataframe: pd.DataFrame,
    report: ValidationReport,
) -> None:
    for column in BOOLEAN_COLUMNS:
        series = dataframe[column]

        valid_values = series.isin([True, False, 0, 1])

        invalid_mask = (
            series.notna()
            & ~valid_values
        )

        missing_mask = series.isna()

        if invalid_mask.any():
            report.add_issue(
                code="INVALID_BOOLEAN",
                message=(
                    f"Column '{column}' contains values "
                    "that are not boolean."
                ),
                severity="error",
                row_count=int(invalid_mask.sum()),
            )

        if missing_mask.any():
            report.add_issue(
                code="MISSING_BOOLEAN",
                message=f"Column '{column}' contains missing values.",
                severity="error",
                row_count=int(missing_mask.sum()),
            )


def _validate_integer_columns(
    dataframe: pd.DataFrame,
    report: ValidationReport,
) -> None:
    for column in INTEGER_COLUMNS:
        series = pd.to_numeric(
            dataframe[column],
            errors="coerce",
        )

        invalid_mask = (
            series.isna()
            | (series % 1 != 0)
            | ~series.isin([0, 1])
        )

        if invalid_mask.any():
            report.add_issue(
                code="INVALID_INTEGER_LABEL",
                message=(
                    f"Column '{column}' must contain "
                    "only integer values 0 or 1."
                ),
                severity="error",
                row_count=int(invalid_mask.sum()),
            )


def _validate_categorical_columns(
    dataframe: pd.DataFrame,
    report: ValidationReport,
) -> None:
    for column in CATEGORICAL_COLUMNS:
        series = dataframe[column]

        missing_mask = series.isna()

        if missing_mask.any():
            report.add_issue(
                code="MISSING_CATEGORY",
                message=f"Column '{column}' contains missing values.",
                severity="error",
                row_count=int(missing_mask.sum()),
            )

        invalid_mask = (
            series.notna()
            & ~series.isin(VALID_FAILURE_MODES)
        )

        if invalid_mask.any():
            report.add_issue(
                code="UNKNOWN_CATEGORY",
                message=(
                    f"Column '{column}' contains "
                    "unsupported failure modes."
                ),
                severity="error",
                row_count=int(invalid_mask.sum()),
            )


def _validate_time_series(
    dataframe: pd.DataFrame,
    report: ValidationReport,
    expected_sample_interval: float | None,
) -> None:
    timestamps = pd.to_numeric(
        dataframe["time_seconds"],
        errors="coerce",
    ).dropna()

    if len(timestamps) < 2:
        report.add_issue(
            code="INSUFFICIENT_TIMESTAMPS",
            message="At least two valid timestamps are required.",
            severity="warning",
        )
        return

    differences = timestamps.diff().dropna()

    duplicate_count = int(
        (differences == 0).sum()
    )

    if duplicate_count:
        report.add_issue(
            code="DUPLICATE_TIMESTAMP",
            message="Dataset contains duplicate timestamps.",
            severity="error",
            row_count=duplicate_count,
        )

    out_of_order_count = int(
        (differences < 0).sum()
    )

    if out_of_order_count:
        report.add_issue(
            code="OUT_OF_ORDER_TIMESTAMP",
            message="Timestamps are not monotonically increasing.",
            severity="error",
            row_count=out_of_order_count,
        )

    if expected_sample_interval is not None:
        irregular_mask = ~np.isclose(
            differences.to_numpy(),
            expected_sample_interval,
            rtol=0.0,
            atol=1e-6,
        )

        irregular_count = int(irregular_mask.sum())

        if irregular_count:
            report.add_issue(
                code="IRREGULAR_SAMPLING",
                message=(
                    "Observed timestamp intervals differ "
                    f"from expected interval "
                    f"{expected_sample_interval} seconds."
                ),
                severity="warning",
                row_count=irregular_count,
            )


def _validate_label_consistency(
    dataframe: pd.DataFrame,
    report: ValidationReport,
    anomaly_threshold: float,
) -> None:
    severity = pd.to_numeric(
        dataframe["failure_severity"],
        errors="coerce",
    )

    expected_label = (
        severity >= anomaly_threshold
    ).astype("Int64")

    actual_label = pd.to_numeric(
        dataframe["anomaly_label"],
        errors="coerce",
    ).astype("Int64")

    mismatch_mask = (
        expected_label.notna()
        & actual_label.notna()
        & (expected_label != actual_label)
    )

    if mismatch_mask.any():
        report.add_issue(
            code="ANOMALY_LABEL_MISMATCH",
            message=(
                "Anomaly labels do not match "
                "failure severity threshold."
            ),
            severity="error",
            row_count=int(mismatch_mask.sum()),
        )

    expected_active = (
        severity >= anomaly_threshold
    )

    actual_active = dataframe[
        "failure_active"
    ].astype("boolean")

    active_mismatch = (
        expected_active.notna()
        & actual_active.notna()
        & (expected_active != actual_active)
    )

    if active_mismatch.any():
        report.add_issue(
            code="FAILURE_ACTIVE_MISMATCH",
            message=(
                "'failure_active' does not match "
                "the failure severity threshold."
            ),
            severity="error",
            row_count=int(active_mismatch.sum()),
        )
