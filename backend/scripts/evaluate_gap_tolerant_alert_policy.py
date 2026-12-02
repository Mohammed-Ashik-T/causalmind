
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "robustness_v1"
    / "unseen_test.csv"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "models"
    / "robustness_v1"
    / "failure_prediction_model.joblib"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "experiments"
    / "robustness_v1"
    / "gap_tolerant_alert_evaluation.json"
)

TARGET = "failure_prediction_label"
HORIZON_SECONDS = 300.0

POLICIES = {
    "immediate": {
        "type": "consecutive",
        "required": 1,
        "window": 1,
    },
    "consecutive_5": {
        "type": "consecutive",
        "required": 5,
        "window": 5,
    },
    "gap_tolerant_5_of_7": {
        "type": "rolling",
        "required": 5,
        "window": 7,
    },
}


def get_sample_interval(group: pd.DataFrame) -> float:
    timestamps = np.sort(
        group["time_seconds"].dropna().unique()
    )

    differences = np.diff(timestamps)
    differences = differences[differences > 0]

    if len(differences) == 0:
        raise ValueError(
            f"Cannot infer sample interval for {group['run_id'].iloc[0]}"
        )

    return float(np.median(differences))


def apply_policy(
    group: pd.DataFrame,
    policy: dict[str, Any],
    sample_interval: float,
) -> pd.DataFrame:

    group = group.sort_values(
        "time_seconds"
    ).copy()

    predictions = group["prediction"].to_numpy(dtype=int)
    timestamps = group["time_seconds"].to_numpy(dtype=float)

    output = np.zeros(len(group), dtype=int)

    required = int(policy["required"])
    window = int(policy["window"])
    policy_type = policy["type"]

    if required < 1 or window < required:
        raise ValueError("Invalid policy configuration")

    for index in range(len(group)):

        # Do not count observations across a missing-data gap.
        start = index

        while start > 0:
            gap = timestamps[start] - timestamps[start - 1]

            if gap > sample_interval * 1.5:
                break

            start -= 1

        if policy_type == "consecutive":

            consecutive = 0

            for position in range(index, start - 1, -1):
                if predictions[position] != 1:
                    break

                consecutive += 1

            output[index] = int(consecutive >= required)

        elif policy_type == "rolling":

            window_start = max(
                start,
                index - window + 1,
            )

            recent = predictions[window_start:index + 1]

            output[index] = int(
                len(recent) == window
                and int(recent.sum()) >= required
            )

        else:
            raise ValueError(f"Unknown policy type: {policy_type}")

    group["policy_prediction"] = output

    return group


def calculate_episode_count(
    group: pd.DataFrame,
    sample_interval: float,
) -> int:

    alerts = group[
        group["policy_prediction"].eq(1)
    ].sort_values("time_seconds")

    if alerts.empty:
        return 0

    timestamps = alerts["time_seconds"].to_numpy(dtype=float)

    gaps = np.diff(timestamps)

    return int(
        1 + np.sum(gaps > sample_interval * 1.5)
    )


def evaluate_policy(
    dataframe: pd.DataFrame,
    policy_name: str,
    policy: dict[str, Any],
    group_name: str,
) -> dict[str, Any]:

    total_runs = 0
    failure_runs = 0
    normal_runs = 0

    detected_runs = 0
    missed_runs = 0
    false_normal_runs = 0

    early_warning_runs = 0

    lead_times = []
    detection_delays = []

    total_raw_rows = 0
    total_policy_rows = 0
    total_episodes = 0

    by_run = []

    for run_id, original in dataframe.groupby("run_id"):

        total_runs += 1

        group = original.sort_values(
            "time_seconds"
        ).copy()

        modes = group["failure_mode"].dropna().unique()

        if len(modes) != 1:
            raise ValueError(f"Inconsistent failure mode: {run_id}")

        mode = str(modes[0])

        interval = get_sample_interval(group)

        raw_alerts = group[
            group["prediction"].eq(1)
        ]

        total_raw_rows += len(raw_alerts)

        group = apply_policy(
            group,
            policy,
            interval,
        )

        alerts = group[
            group["policy_prediction"].eq(1)
        ]

        total_policy_rows += len(alerts)

        episodes = calculate_episode_count(
            group,
            interval,
        )

        total_episodes += episodes

        detail = {
            "run_id": str(run_id),
            "failure_mode": mode,
            "raw_alert_rows": int(len(raw_alerts)),
            "policy_alert_rows": int(len(alerts)),
            "episode_count": episodes,
        }

        if mode == "normal":

            normal_runs += 1

            false_alert = not alerts.empty

            if false_alert:
                false_normal_runs += 1

            detail["false_alert"] = bool(false_alert)

            by_run.append(detail)
            continue

        failure_runs += 1

        onset_values = (
            group["label_failure_onset_seconds"]
            .dropna()
            .unique()
        )

        if len(onset_values) != 1:
            raise ValueError(f"Invalid onset for {run_id}")

        onset = float(onset_values[0])
        window_start = onset - HORIZON_SECONDS

        raw_valid = group[
            group["prediction"].eq(1)
            & group[TARGET].eq(1)
        ]

        valid = alerts[
            alerts[TARGET].eq(1)
        ]

        early = alerts[
            alerts["time_seconds"] < window_start - 1e-6
        ]

        detected = not valid.empty

        if detected:

            detected_runs += 1

            first_valid = float(
                valid["time_seconds"].min()
            )

            lead = onset - first_valid

            if not (-1e-6 <= lead <= HORIZON_SECONDS + 1e-6):
                raise ValueError(
                    f"Invalid prediction lead in {run_id}: {lead}"
                )

            lead_times.append(lead)

            if not raw_valid.empty:

                raw_first = float(
                    raw_valid["time_seconds"].min()
                )

                detection_delays.append(
                    first_valid - raw_first
                )

        else:
            missed_runs += 1
            lead = None

        early_detected = not early.empty

        if early_detected:
            early_warning_runs += 1

        detail.update({
            "label_onset_seconds": onset,
            "positive_window_start_seconds": window_start,
            "detected": bool(detected),
            "early_warning": bool(early_detected),
            "valid_lead_seconds": lead,
            "first_valid_alert_seconds": (
                float(valid["time_seconds"].min())
                if detected else None
            ),
        })

        by_run.append(detail)

    return {
        "group": group_name,
        "policy": policy_name,
        "total_runs": total_runs,
        "failure_runs": failure_runs,
        "normal_runs": normal_runs,
        "detected_failure_runs": detected_runs,
        "missed_failure_runs": missed_runs,
        "failure_detection_rate": (
            detected_runs / failure_runs
            if failure_runs else None
        ),
        "normal_false_alert_runs": false_normal_runs,
        "normal_false_alert_rate": (
            false_normal_runs / normal_runs
            if normal_runs else None
        ),
        "early_warning_runs": early_warning_runs,
        "early_warning_rate": (
            early_warning_runs / failure_runs
            if failure_runs else None
        ),
        "mean_valid_lead_seconds": (
            float(np.mean(lead_times))
            if lead_times else None
        ),
        "median_valid_lead_seconds": (
            float(np.median(lead_times))
            if lead_times else None
        ),
        "mean_detection_delay_seconds": (
            float(np.mean(detection_delays))
            if detection_delays else None
        ),
        "raw_alert_rows": total_raw_rows,
        "policy_alert_rows": total_policy_rows,
        "episode_count": total_episodes,
        "run_details": by_run,
    }


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - GAP-TOLERANT ALERT EVALUATION")
    print("=" * 72)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    bundle = joblib.load(MODEL_PATH)
    dataframe = pd.read_csv(DATA_PATH)

    feature_columns = bundle["feature_columns"]

    required_columns = {
        "run_id",
        "time_seconds",
        "failure_mode",
        "shift_type",
        "label_failure_onset_seconds",
        TARGET,
        *feature_columns,
    }

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    X_test = dataframe[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    threshold = float(bundle["threshold"])

    print(f"\nModel: {bundle['model_name']}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Test rows: {len(dataframe):,}")
    print(f"Test runs: {dataframe['run_id'].nunique()}")

    print("\nGenerating model predictions...")

    probabilities = bundle["model"].predict_proba(
        X_test
    )[:, 1]

    dataframe["prediction"] = (
        probabilities >= threshold
    ).astype(int)

    results = {}

    for name, policy in POLICIES.items():

        print(f"\nEvaluating {name}...")

        overall = evaluate_policy(
            dataframe,
            name,
            policy,
            "overall",
        )

        by_shift = {}

        for shift, group in dataframe.groupby("shift_type"):

            by_shift[str(shift)] = evaluate_policy(
                group,
                name,
                policy,
                str(shift),
            )

        by_mode = {}

        for mode, group in dataframe.groupby("failure_mode"):

            by_mode[str(mode)] = evaluate_policy(
                group,
                name,
                policy,
                str(mode),
            )

        results[name] = {
            "configuration": policy,
            "overall": overall,
            "by_shift": by_shift,
            "by_failure_mode": by_mode,
        }

        print(
            f"  Failure detection: "
            f"{overall['detected_failure_runs']}/"
            f"{overall['failure_runs']}"
        )

        print(
            f"  Normal false alerts: "
            f"{overall['normal_false_alert_runs']}/"
            f"{overall['normal_runs']}"
        )

        print(
            f"  Early warnings: "
            f"{overall['early_warning_runs']}/"
            f"{overall['failure_runs']}"
        )

        print(
            f"  Mean lead: "
            f"{overall['mean_valid_lead_seconds']}"
        )

        print(
            f"  Detection delay: "
            f"{overall['mean_detection_delay_seconds']}"
        )

        print(
            f"  Alert episodes: "
            f"{overall['episode_count']}"
        )

    report = {
        "experiment": "robustness_v1",
        "diagnostic": "gap_tolerant_alert_comparison",
        "model_name": str(bundle["model_name"]),
        "threshold": threshold,
        "prediction_horizon_seconds": HORIZON_SECONDS,
        "policies": POLICIES,
        "results": results,
    }

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with OUTPUT_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=2,
            allow_nan=False,
        )

    print("\n" + "=" * 72)
    print("GAP-TOLERANT POLICY COMPARISON")
    print("=" * 72)

    print(
        f"{'Policy':<25}"
        f"{'Detected':<14}"
        f"{'False':<10}"
        f"{'Early':<10}"
        f"{'Episodes':<12}"
    )

    for name, result in results.items():

        metrics = result["overall"]

        print(
            f"{name:<25}"
            f"{metrics['detected_failure_runs']}/"
            f"{metrics['failure_runs']:<11}"
            f"{metrics['normal_false_alert_runs']:<10}"
            f"{metrics['early_warning_runs']:<10}"
            f"{metrics['episode_count']:<12}"
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
