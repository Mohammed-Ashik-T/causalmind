
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT / "data/processed/robustness_v1/unseen_test.csv"
)

MODEL_PATH = (
    ROOT
    / "artifacts/models/robustness_v1/failure_prediction_model.joblib"
)

ATTEMPT_REPORT = (
    ROOT
    / "artifacts/experiments/robustness_v1/"
    "recovery_interruption_analysis.json"
)

OUTPUT_PATH = (
    ROOT
    / "artifacts/experiments/robustness_v1/"
    "recovery_probability_stability.json"
)


def summarize(values):
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return {
            "count": 0,
            "mean": None,
            "median": None,
            "minimum": None,
            "maximum": None,
            "p90": None,
        }

    return {
        "count": int(len(values)),
        "mean": round(float(np.mean(values)), 6),
        "median": round(float(np.median(values)), 6),
        "minimum": round(float(np.min(values)), 6),
        "maximum": round(float(np.max(values)), 6),
        "p90": round(float(np.percentile(values, 90)), 6),
    }


def main():

    print("=" * 72)
    print("CAUSALMIND - RECOVERY PROBABILITY STABILITY")
    print("=" * 72)

    dataframe = pd.read_csv(DATA_PATH)

    with ATTEMPT_REPORT.open(
        "r",
        encoding="utf-8",
    ) as file:
        attempt_report = json.load(file)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    threshold = float(bundle["threshold"])
    feature_columns = bundle["feature_columns"]

    dataframe = dataframe.reset_index(drop=True)

    print("Model:", bundle["model_name"])
    print("Threshold:", threshold)
    print("Rows:", len(dataframe))

    print("\nGenerating probabilities...")

    probabilities = model.predict_proba(
        dataframe[feature_columns]
    )[:, 1]

    dataframe["predicted_probability"] = probabilities

    dataframe["predicted_class"] = (
        probabilities >= threshold
    ).astype(int)

    # Lookup probability observations by run and timestamp.
    run_lookup = {}

    for run_id, group in dataframe.groupby(
        "run_id",
        sort=False,
    ):

        ordered = group.sort_values(
            "time_seconds"
        )

        run_lookup[str(run_id)] = ordered

    policies = {}

    for policy_name, policy_result in (
        attempt_report["recovery_policies"].items()
    ):

        print("\nAnalyzing:", policy_name)

        attempt_details = []

        for run in policy_result["per_run"]:

            run_id = run["run_id"]

            ordered = run_lookup[run_id]

            times = ordered["time_seconds"].to_numpy()
            probs = ordered[
                "predicted_probability"
            ].to_numpy()

            classes = ordered[
                "predicted_class"
            ].to_numpy()

            for attempt in run["attempts"]:

                start = attempt["start_time_seconds"]
                end = attempt["end_time_seconds"]

                mask = (
                    (times >= start)
                    & (times <= end)
                )

                attempt_probs = probs[mask]
                attempt_classes = classes[mask]

                if len(attempt_probs) == 0:
                    continue

                # The last observation is the interruption
                # prediction for interrupted attempts.
                is_interrupted = (
                    attempt["outcome"] == "interrupted"
                )

                recovery_probs = (
                    attempt_probs[:-1]
                    if is_interrupted
                    else attempt_probs
                )

                interruption_probability = (
                    float(attempt_probs[-1])
                    if is_interrupted
                    else None
                )

                detail = {
                    "run_id": run_id,
                    "failure_mode": run["failure_mode"],
                    "shift_type": run["shift_type"],
                    "outcome": attempt["outcome"],
                    "duration_seconds": attempt[
                        "elapsed_seconds"
                    ],
                    "negative_predictions": attempt[
                        "negative_predictions"
                    ],
                    "recovery_probability_mean": (
                        round(
                            float(np.mean(recovery_probs)),
                            6,
                        )
                        if len(recovery_probs)
                        else None
                    ),
                    "recovery_probability_min": (
                        round(
                            float(np.min(recovery_probs)),
                            6,
                        )
                        if len(recovery_probs)
                        else None
                    ),
                    "recovery_probability_max": (
                        round(
                            float(np.max(recovery_probs)),
                            6,
                        )
                        if len(recovery_probs)
                        else None
                    ),
                    "interruption_probability": (
                        round(
                            interruption_probability,
                            6,
                        )
                        if interruption_probability is not None
                        else None
                    ),
                    "near_threshold_observations": int(
                        np.sum(
                            np.abs(
                                recovery_probs - threshold
                            ) <= 0.05
                        )
                    ),
                    "recovery_observations": int(
                        len(recovery_probs)
                    ),
                    "recovery_positive_predictions": int(
                        np.sum(recovery_probs >= threshold)
                    ),
                }

                attempt_details.append(detail)

        interrupted = [
            item
            for item in attempt_details
            if item["outcome"] == "interrupted"
        ]

        recovered = [
            item
            for item in attempt_details
            if item["outcome"] == "recovered"
        ]

        def probability_values(items, field):
            return [
                item[field]
                for item in items
                if item[field] is not None
            ]

        by_failure_mode = {}
        by_shift = {}

        for field, destination in [
            ("failure_mode", by_failure_mode),
            ("shift_type", by_shift),
        ]:

            groups = {}

            for item in attempt_details:
                groups.setdefault(
                    item[field],
                    [],
                ).append(item)

            for name, items in groups.items():

                failed = [
                    item
                    for item in items
                    if item["outcome"] == "interrupted"
                ]

                successful = [
                    item
                    for item in items
                    if item["outcome"] == "recovered"
                ]

                destination[name] = {
                    "total_attempts": len(items),
                    "interrupted": len(failed),
                    "recovered": len(successful),
                    "interrupted_mean_probability": summarize(
                        probability_values(
                            failed,
                            "recovery_probability_mean",
                        )
                    ),
                    "recovered_mean_probability": summarize(
                        probability_values(
                            successful,
                            "recovery_probability_mean",
                        )
                    ),
                    "interruption_probability": summarize(
                        probability_values(
                            failed,
                            "interruption_probability",
                        )
                    ),
                }

        policies[policy_name] = {
            "total_attempts": len(attempt_details),
            "interrupted_attempts": len(interrupted),
            "recovered_attempts": len(recovered),
            "interrupted_recovery_probability": summarize(
                probability_values(
                    interrupted,
                    "recovery_probability_mean",
                )
            ),
            "successful_recovery_probability": summarize(
                probability_values(
                    recovered,
                    "recovery_probability_mean",
                )
            ),
            "interruption_prediction_probability": summarize(
                probability_values(
                    interrupted,
                    "interruption_probability",
                )
            ),
            "interrupted_attempts_near_threshold": sum(
                item["near_threshold_observations"] > 0
                for item in interrupted
            ),
            "by_failure_mode": by_failure_mode,
            "by_shift": by_shift,
            "attempt_details": attempt_details,
        }

        print(
            "Interrupted:",
            len(interrupted),
            "| Recovered:",
            len(recovered),
        )

        print(
            "Mean recovery probability (interrupted):",
            policies[policy_name][
                "interrupted_recovery_probability"
            ]["mean"],
        )

        print(
            "Mean recovery probability (recovered):",
            policies[policy_name][
                "successful_recovery_probability"
            ]["mean"],
        )

    report = {
        "experiment": (
            "robustness_v1_recovery_probability_stability"
        ),
        "model_name": bundle["model_name"],
        "threshold": threshold,
        "test_rows": len(dataframe),
        "policies": policies,
        "interpretation_notes": [
            (
                "Recovery probabilities are model scores, "
                "not calibrated probabilities of physical recovery."
            ),
            (
                "Interrupted attempts exclude the final positive "
                "prediction from their recovery probability statistics."
            ),
            (
                "Near-threshold observations are within 0.05 "
                "of the classification threshold."
            ),
            (
                "This diagnostic does not change model predictions "
                "or alert policy behavior."
            ),
        ],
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
        )

    print("\nReport saved:")
    print(OUTPUT_PATH)

    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
