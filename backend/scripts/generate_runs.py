
from __future__ import annotations

from pathlib import Path

import pandas as pd

from causalmind.simulation.generator import MotorBearingSimulator
from causalmind.simulation.types import FailureMode


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic" / "runs"

RUNS_PER_SCENARIO = 20
BASE_SEED = 202600

SCENARIOS = [
    FailureMode.NORMAL,
    FailureMode.BEARING_DEGRADATION,
    FailureMode.LUBRICATION_FAILURE,
    FailureMode.COOLING_FAILURE,
    FailureMode.OVERLOAD,
]


def generate_runs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    simulator = MotorBearingSimulator()
    total_runs = len(SCENARIOS) * RUNS_PER_SCENARIO

    print("=" * 60)
    print("CAUSALMIND - MULTI-RUN SYNTHETIC DATA GENERATION")
    print("=" * 60)
    print(f"Scenarios: {len(SCENARIOS)}")
    print(f"Runs per scenario: {RUNS_PER_SCENARIO}")
    print(f"Total runs: {total_runs}")
    print()

    generated_count = 0

    for scenario_index, failure_mode in enumerate(SCENARIOS):
        scenario_name = failure_mode.value
        scenario_dir = OUTPUT_DIR / scenario_name
        scenario_dir.mkdir(parents=True, exist_ok=True)

        print(f"Scenario: {scenario_name}")

        for run_index in range(RUNS_PER_SCENARIO):
            seed = BASE_SEED + scenario_index * 1000 + run_index

            run_id = f"{scenario_name}_run_{run_index + 1:03d}"

            dataframe = simulator.run(
                failure_mode=failure_mode,
                seed=seed,
            )

            dataframe.insert(0, "run_id", run_id)

            output_path = scenario_dir / f"{run_id}.csv"
            dataframe.to_csv(output_path, index=False)

            generated_count += 1

            print(
                f"  [{generated_count:03d}/{total_runs}] "
                f"{run_id} | seed={seed} | rows={len(dataframe)}"
            )

    print()
    print(f"Generation completed: {generated_count} runs")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    generate_runs()
