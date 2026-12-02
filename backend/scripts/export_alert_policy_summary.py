
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "experiments"
    / "robustness_v1"
    / "alert_policy_evaluation.json"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "artifacts"
    / "experiments"
    / "robustness_v1"
    / "alert_policy_summary.txt"
)

METRICS = [
    "total_runs",
    "failure_runs",
    "normal_runs",
    "detected_failure_runs",
    "missed_failure_runs",
    "failure_run_detection_rate",
    "normal_false_alert_runs",
    "normal_false_alert_run_rate",
    "early_warning_runs",
    "early_warning_run_rate",
    "valid_prediction_runs",
    "mean_valid_prediction_lead_seconds",
    "median_valid_prediction_lead_seconds",
    "mean_detection_delay_seconds",
    "total_raw_alert_rows",
    "total_policy_alert_rows",
    "total_policy_episodes",
]


def format_metrics(data):
    lines = []

    for metric in METRICS:
        if metric in data:
            value = data[metric]

            if isinstance(value, float):
                value = round(value, 4)

            lines.append(f"{metric}: {value}")

    return "\n".join(lines)


def main():
    with INPUT_PATH.open("r", encoding="utf-8") as file:
        report = json.load(file)

    output = []

    output.append("=" * 75)
    output.append("CAUSALMIND - ALERT POLICY SUMMARY")
    output.append("=" * 75)

    output.append(f"Experiment: {report['experiment']}")
    output.append(f"Model: {report['model_name']}")
    output.append(f"Threshold: {report['threshold']}")
    output.append(
        f"Horizon: {report['prediction_horizon_seconds']} seconds"
    )

    for policy, sections in report["results"].items():

        output.append("\n" + "#" * 75)
        output.append(f"PERSISTENCE POLICY: {policy} seconds")
        output.append("#" * 75)

        output.append("\n--- OVERALL ---")
        output.append(format_metrics(sections["overall"]))

        output.append("\n--- BY SHIFT ---")

        for shift, metrics in sections["by_shift"].items():
            output.append(f"\n[{shift}]")
            output.append(format_metrics(metrics))

        output.append("\n--- BY FAILURE MODE ---")

        for mode, metrics in sections["by_failure_mode"].items():
            output.append(f"\n[{mode}]")
            output.append(format_metrics(metrics))

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    OUTPUT_PATH.write_text(
        "\n".join(output),
        encoding="utf-8"
    )

    print("Summary exported successfully.")
    print(f"Output: {OUTPUT_PATH}")
    print(f"Total characters: {sum(map(len, output))}")


if __name__ == "__main__":
    main()
