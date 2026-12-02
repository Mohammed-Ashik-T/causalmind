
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
    / "alert_persistence_evaluation.json"
)

TARGET = "failure_prediction_label"
HORIZON_SECONDS = 300.0
TIMESTAMP_TOLERANCE = 1.5


def get_sample_interval(group: pd.DataFrame) -> float:
    """Infer the actual sampling interval for one run."""

    timestamps = np.sort(
        group["time_seconds"].dropna().unique()
    )

    differences = np.diff(timestamps)
    differences = differences[differences > 0]

    if len(differences) == 0:
        raise ValueError(
            f"Cannot infer sample interval for run "
            f"{group['run_id'].iloc[0]}"
        )

    interval = float(np.median(differences))

    if not np.isfinite(interval) or interval <= 0:
        raise ValueError(
            f"Invalid sample interval for run "
            f"{group['run_id'].iloc[0]}"
        )

    return interval


def classify_alert_phase(
    row: pd.Series,
    failure_mode: str,
    onset: float | None,
) -> str:

    if failure_mode == "normal":
        return "normal"

    if int(row[TARGET]) == 1:
        return "valid"

    timestamp = float(row["time_seconds"])

    if onset is None:
        raise ValueError("Failure run is missing label onset")

    if timestamp < onset - HORIZON_SECONDS - 1e-6:
        return "early"

    if timestamp >= onset - 1e-6:
        return "late"

    return "boundary"


def build_alert_episodes(
    group: pd.DataFrame,
    sample_interval: float,
    failure_mode: str,
    onset: float | None,
) -> list[dict[str, Any]]:
    """Convert positive predictions into consecutive alert episodes."""

    alerts = group[
        group["prediction"].eq(1)
    ].sort_values("time_seconds").copy()

    if alerts.empty:
        return []

    timestamps = alerts["time_seconds"].to_numpy(dtype=float)

    # A new episode begins when the time gap is larger than
    # the expected sampling interval.
    time_gaps = np.diff(timestamps)

    new_episode = (
        time_gaps
        > sample_interval * TIMESTAMP_TOLERANCE
    )

    episode_ids = np.concatenate([
        np.array([0], dtype=int),
        np.cumsum(new_episode).astype(int),
    ])

    alerts["episode_id"] = episode_ids

    episodes = []

    for episode_id, episode in alerts.groupby("episode_id"):

        episode = episode.sort_values("time_seconds")

        start_time = float(
            episode["time_seconds"].iloc[0]
        )

        end_time = float(
            episode["time_seconds"].iloc[-1]
        )

        row_count = len(episode)

        # Include one sample interval so a single alert row
        # has a duration equal to one sampling interval.
        duration = (
            end_time - start_time + sample_interval
        )

        phases = [
            classify_alert_phase(
                row,
                failure_mode,
                onset,
            )
            for _, row in episode.iterrows()
        ]

        unique_phases = sorted(set(phases))

        if failure_mode == "normal":
            episode_type = "normal"
        elif "early" in unique_phases and "valid" in unique_phases:
            episode_type = "early_to_valid"
        elif "early" in unique_phases:
            episode_type = "early"
        elif "valid" in unique_phases:
            episode_type = "valid"
        elif "late" in unique_phases:
            episode_type = "late"
        else:
            episode_type = "boundary"

        episodes.append({
            "episode_id": int(episode_id),
            "start_seconds": start_time,
            "end_seconds": end_time,
            "duration_seconds": float(duration),
            "alert_rows": int(row_count),
            "episode_type": episode_type,
            "phases": unique_phases,
        })

    return episodes


def summarize_group(
    dataframe: pd.DataFrame,
    group_name: str,
) -> dict[str, Any]:

    total_runs = 0
    failure_runs = 0
    normal_runs = 0

    runs_with_alerts = 0
    runs_with_multiple_episodes = 0

    total_episodes = 0
    total_alert_rows = 0
    total_alert_duration = 0.0

    early_episodes = 0
    valid_episodes = 0
    late_episodes = 0
    normal_episodes = 0
    boundary_episodes = 0
    mixed_early_valid_episodes = 0

    longest_episode_durations = []
    all_episode_durations = []
    episodes_per_run = []

    early_warning_runs = 0
    valid_prediction_runs = 0
    early_to_valid_runs = 0

    early_to_valid_intervals = []
    early_episode_counts = []
    valid_episode_counts = []
    interruptions_before_valid = []

    run_details = []

    for run_id, original_group in dataframe.groupby("run_id"):

        total_runs += 1

        group = original_group.sort_values(
            "time_seconds"
        ).copy()

        modes = group["failure_mode"].dropna().unique()

        if len(modes) != 1:
            raise ValueError(
                f"Inconsistent failure mode in run {run_id}"
            )

        failure_mode = str(modes[0])

        sample_interval = get_sample_interval(group)

        onset = None

        if failure_mode == "normal":
            normal_runs += 1
        else:
            failure_runs += 1

            onset_values = (
                group["label_failure_onset_seconds"]
                .dropna()
                .unique()
            )

            if len(onset_values) != 1:
                raise ValueError(
                    f"Invalid onset for run {run_id}"
                )

            onset = float(onset_values[0])

        episodes = build_alert_episodes(
            group,
            sample_interval,
            failure_mode,
            onset,
        )

        episode_count = len(episodes)
        episode_durations = [
            episode["duration_seconds"]
            for episode in episodes
        ]

        alert_rows = sum(
            episode["alert_rows"]
            for episode in episodes
        )

        total_episodes += episode_count
        total_alert_rows += alert_rows
        total_alert_duration += sum(episode_durations)

        episodes_per_run.append(episode_count)

        if episode_count:
            runs_with_alerts += 1

        if episode_count > 1:
            runs_with_multiple_episodes += 1

        if episode_durations:
            longest_episode_durations.append(
                max(episode_durations)
            )

            all_episode_durations.extend(
                episode_durations
            )

        early_run_episodes = [
            episode for episode in episodes
            if episode["episode_type"] in (
                "early",
                "early_to_valid",
            )
        ]

        valid_run_episodes = [
            episode for episode in episodes
            if episode["episode_type"] in (
                "valid",
                "early_to_valid",
            )
        ]

        early_episode_count = sum(
            "early" in episode["phases"]
            for episode in episodes
        )

        valid_episode_count = sum(
            "valid" in episode["phases"]
            for episode in episodes
        )

        early_episodes += sum(
            episode["episode_type"] == "early"
            for episode in episodes
        )

        valid_episodes += sum(
            episode["episode_type"] == "valid"
            for episode in episodes
        )

        late_episodes += sum(
            episode["episode_type"] == "late"
            for episode in episodes
        )

        normal_episodes += sum(
            episode["episode_type"] == "normal"
            for episode in episodes
        )

        boundary_episodes += sum(
            episode["episode_type"] == "boundary"
            for episode in episodes
        )

        mixed_early_valid_episodes += sum(
            episode["episode_type"] == "early_to_valid"
            for episode in episodes
        )

        first_early_time = None
        first_valid_time = None
        transition_seconds = None
        interruptions = None

        if failure_mode != "normal":

            early_alert_rows = group[
                group["prediction"].eq(1)
                & group[TARGET].eq(0)
                & (
                    group["time_seconds"]
                    < onset - HORIZON_SECONDS - 1e-6
                )
            ]

            valid_alert_rows = group[
                group["prediction"].eq(1)
                & group[TARGET].eq(1)
            ]

            if not early_alert_rows.empty:
                early_warning_runs += 1
                first_early_time = float(
                    early_alert_rows["time_seconds"].min()
                )

            if not valid_alert_rows.empty:
                valid_prediction_runs += 1
                first_valid_time = float(
                    valid_alert_rows["time_seconds"].min()
                )

            if (
                first_early_time is not None
                and first_valid_time is not None
                and first_early_time <= first_valid_time
            ):
                early_to_valid_runs += 1

                transition_seconds = (
                    first_valid_time - first_early_time
                )

                early_to_valid_intervals.append(
                    transition_seconds
                )

                # Count separate alert episodes that begin
                # after the first early warning and before
                # the first valid prediction.
                interruptions = sum(
                    episode["start_seconds"] > first_early_time
                    and episode["start_seconds"] < first_valid_time
                    for episode in episodes
                )

                interruptions_before_valid.append(
                    int(interruptions)
                )

            early_episode_counts.append(
                int(early_episode_count)
            )

            valid_episode_counts.append(
                int(valid_episode_count)
            )

        run_details.append({
            "run_id": str(run_id),
            "failure_mode": failure_mode,
            "sample_interval_seconds": sample_interval,
            "episode_count": episode_count,
            "alert_rows": alert_rows,
            "total_alert_duration_seconds": float(
                sum(episode_durations)
            ),
            "longest_episode_seconds": (
                float(max(episode_durations))
                if episode_durations else 0.0
            ),
            "early_episode_count": int(early_episode_count),
            "valid_episode_count": int(valid_episode_count),
            "first_early_alert_seconds": first_early_time,
            "first_valid_alert_seconds": first_valid_time,
            "early_to_valid_seconds": transition_seconds,
            "episodes_between_early_and_valid": interruptions,
            "episodes": episodes,
        })

    def mean(values):
        return (
            float(np.mean(values))
            if values else None
        )

    def median(values):
        return (
            float(np.median(values))
            if values else None
        )

    def percentile(values, percentile_value):
        return (
            float(np.percentile(values, percentile_value))
            if values else None
        )

    return {
        "group": group_name,

        "total_runs": total_runs,
        "failure_runs": failure_runs,
        "normal_runs": normal_runs,

        "runs_with_alerts": runs_with_alerts,
        "runs_with_multiple_episodes": (
            runs_with_multiple_episodes
        ),

        "total_alert_episodes": total_episodes,
        "total_alert_rows": total_alert_rows,
        "total_alert_duration_seconds": float(
            total_alert_duration
        ),

        "early_episodes": early_episodes,
        "valid_episodes": valid_episodes,
        "late_episodes": late_episodes,
        "normal_episodes": normal_episodes,
        "boundary_episodes": boundary_episodes,
        "mixed_early_valid_episodes": (
            mixed_early_valid_episodes
        ),

        "mean_episodes_per_run": mean(episodes_per_run),
        "median_episodes_per_run": median(episodes_per_run),

        "mean_episode_duration_seconds": mean(
            all_episode_durations
        ),
        "median_episode_duration_seconds": median(
            all_episode_durations
        ),
        "p90_episode_duration_seconds": percentile(
            all_episode_durations,
            90,
        ),

        "mean_longest_episode_per_run_seconds": mean(
            longest_episode_durations
        ),
        "median_longest_episode_per_run_seconds": median(
            longest_episode_durations
        ),

        "early_warning_runs": early_warning_runs,
        "valid_prediction_runs": valid_prediction_runs,
        "early_to_valid_runs": early_to_valid_runs,

        "mean_early_to_valid_seconds": mean(
            early_to_valid_intervals
        ),
        "median_early_to_valid_seconds": median(
            early_to_valid_intervals
        ),

        "mean_episodes_between_early_and_valid": mean(
            interruptions_before_valid
        ),

        "mean_early_episodes_per_failure_run": mean(
            early_episode_counts
        ),
        "mean_valid_episodes_per_failure_run": mean(
            valid_episode_counts
        ),

        "run_details": run_details,
    }


def print_summary(
    title: str,
    metrics: dict[str, Any],
) -> None:

    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)

    print(f"Total runs: {metrics['total_runs']}")
    print(f"Failure runs: {metrics['failure_runs']}")
    print(f"Normal runs: {metrics['normal_runs']}")

    print("\nAlert episodes:")
    print(f"  Total episodes: {metrics['total_alert_episodes']}")
    print(f"  Alert rows: {metrics['total_alert_rows']}")
    print(f"  Runs with alerts: {metrics['runs_with_alerts']}")
    print(
        f"  Runs with multiple episodes: "
        f"{metrics['runs_with_multiple_episodes']}"
    )

    print("\nEpisode types:")
    print(f"  Early: {metrics['early_episodes']}")
    print(f"  Valid: {metrics['valid_episodes']}")
    print(f"  Late: {metrics['late_episodes']}")
    print(f"  Normal: {metrics['normal_episodes']}")
    print(f"  Boundary: {metrics['boundary_episodes']}")
    print(
        f"  Early-to-valid combined: "
        f"{metrics['mixed_early_valid_episodes']}"
    )

    print("\nEpisode duration:")
    print(
        f"  Mean: "
        f"{metrics['mean_episode_duration_seconds']}"
    )
    print(
        f"  Median: "
        f"{metrics['median_episode_duration_seconds']}"
    )
    print(
        f"  P90: "
        f"{metrics['p90_episode_duration_seconds']}"
    )
    print(
        f"  Mean longest episode per run: "
        f"{metrics['mean_longest_episode_per_run_seconds']}"
    )

    print("\nEarly-to-valid transition:")
    print(
        f"  Runs with both: "
        f"{metrics['early_to_valid_runs']}"
    )
    print(
        f"  Mean transition: "
        f"{metrics['mean_early_to_valid_seconds']}"
    )
    print(
        f"  Mean episodes between early and valid: "
        f"{metrics['mean_episodes_between_early_and_valid']}"
    )


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - ALERT PERSISTENCE EVALUATION")
    print("=" * 72)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    if not DATA_PATH.exists():
        raise FileNotFoundError(DATA_PATH)

    bundle = joblib.load(MODEL_PATH)
    dataframe = pd.read_csv(DATA_PATH)

    required_columns = {
        "run_id",
        "time_seconds",
        "failure_mode",
        "shift_type",
        "label_failure_onset_seconds",
        TARGET,
    }

    missing_columns = (
        required_columns - set(dataframe.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: "
            f"{sorted(missing_columns)}"
        )

    feature_columns = bundle["feature_columns"]
    threshold = float(bundle["threshold"])

    missing_features = (
        set(feature_columns) - set(dataframe.columns)
    )

    if missing_features:
        raise ValueError(
            f"Missing model features: "
            f"{sorted(missing_features)}"
        )

    X_test = dataframe[feature_columns].replace(
        [np.inf, -np.inf],
        np.nan,
    )

    print(f"\nModel: {bundle['model_name']}")
    print(f"Threshold: {threshold:.4f}")
    print(f"Features: {len(feature_columns)}")
    print(f"Test rows: {len(dataframe):,}")
    print(f"Test runs: {dataframe['run_id'].nunique()}")

    print("\nGenerating predictions...")

    dataframe["probability"] = (
        bundle["model"].predict_proba(X_test)[:, 1]
    )

    dataframe["prediction"] = (
        dataframe["probability"] >= threshold
    ).astype(int)

    print("Evaluating alert persistence...")

    overall = summarize_group(
        dataframe,
        "overall",
    )

    by_shift = {}

    for shift_type, group in dataframe.groupby("shift_type"):

        by_shift[str(shift_type)] = summarize_group(
            group,
            str(shift_type),
        )

    by_failure_mode = {}

    for failure_mode, group in dataframe.groupby("failure_mode"):

        by_failure_mode[str(failure_mode)] = summarize_group(
            group,
            str(failure_mode),
        )

    report = {
        "experiment": "robustness_v1",
        "diagnostic": "alert_persistence",
        "model_name": str(bundle["model_name"]),
        "threshold": threshold,
        "feature_count": len(feature_columns),
        "prediction_horizon_seconds": HORIZON_SECONDS,
        "timestamp_tolerance_multiplier": (
            TIMESTAMP_TOLERANCE
        ),
        "episode_definition": (
            "Consecutive predicted-positive observations "
            "belong to the same episode when the timestamp "
            "gap is no greater than 1.5 times the inferred "
            "run sampling interval."
        ),
        "duration_definition": (
            "Episode duration equals last alert timestamp "
            "minus first alert timestamp plus one sampling "
            "interval."
        ),
        "overall": overall,
        "by_shift": by_shift,
        "by_failure_mode": by_failure_mode,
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

    print_summary(
        "OVERALL ALERT PERSISTENCE",
        overall,
    )

    print("\n" + "=" * 72)
    print("SHIFT-WISE PERSISTENCE")
    print("=" * 72)

    for shift_type, metrics in by_shift.items():

        print(f"\n{shift_type}")

        print(
            f"  Episodes: "
            f"{metrics['total_alert_episodes']}"
        )

        print(
            f"  Multiple-episode runs: "
            f"{metrics['runs_with_multiple_episodes']}/"
            f"{metrics['total_runs']}"
        )

        print(
            f"  Mean episode duration: "
            f"{metrics['mean_episode_duration_seconds']}"
        )

        print(
            f"  Mean longest episode: "
            f"{metrics['mean_longest_episode_per_run_seconds']}"
        )

        print(
            f"  Mean early-to-valid transition: "
            f"{metrics['mean_early_to_valid_seconds']}"
        )

    print("\n" + "=" * 72)
    print("FAILURE-MODE PERSISTENCE")
    print("=" * 72)

    for failure_mode, metrics in by_failure_mode.items():

        print(f"\n{failure_mode}")

        print(
            f"  Total episodes: "
            f"{metrics['total_alert_episodes']}"
        )

        print(
            f"  Mean episode duration: "
            f"{metrics['mean_episode_duration_seconds']}"
        )

        print(
            f"  Mean longest episode: "
            f"{metrics['mean_longest_episode_per_run_seconds']}"
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nAlert persistence evaluation completed.")


if __name__ == "__main__":
    main()
