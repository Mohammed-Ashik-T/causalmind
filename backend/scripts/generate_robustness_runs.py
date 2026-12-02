
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from causalmind.simulation.config import SimulatorConfig
from causalmind.simulation.generator import MotorBearingSimulator
from causalmind.simulation.types import FailureMode


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "synthetic"
    / "robustness_v1"
)

MANIFEST_PATH = OUTPUT_DIR / "manifest.csv"

BASE_SEED = 830000

DURATION_SECONDS = 3600
FAILURE_RAMP_SECONDS = 1200

TRAIN_RUNS_PER_SCENARIO = 12
VALIDATION_RUNS_PER_SCENARIO = 4
TEST_RUNS_PER_MODE_PER_SHIFT = 3

SCENARIOS = list(FailureMode)

NOISE_BASELINES = {
    "sensor_noise_temperature": 0.8,
    "sensor_noise_vibration": 0.12,
    "sensor_noise_current": 0.25,
}

TEST_SHIFTS = (
    "ambient_shift",
    "load_shift",
    "precursor_shift",
    "onset_shift",
    "sensor_noise_shift",
    "combined_shift",
)


def random_noise_parameters(
    rng: np.random.Generator,
    minimum: float = 0.75,
    maximum: float = 1.25,
) -> dict[str, float]:

    parameters = {}

    for name, baseline in NOISE_BASELINES.items():
        multiplier = float(
            rng.uniform(minimum, maximum)
        )

        parameters[name] = baseline * multiplier

    return parameters


def sample_training_config(
    rng: np.random.Generator,
) -> SimulatorConfig:

    parameters = {
        "duration_seconds": DURATION_SECONDS,
        "sample_interval_seconds": 1.0,
        "failure_start_seconds": int(
            rng.integers(900, 1501)
        ),
        "failure_ramp_seconds": FAILURE_RAMP_SECONDS,
        "precursor_duration_seconds": float(
            rng.uniform(180.0, 360.0)
        ),
        "ambient_temperature_c": float(
            rng.uniform(18.0, 30.0)
        ),
        "base_temperature_c": float(
            rng.uniform(50.0, 62.0)
        ),
        "base_vibration_mm_s": 1.5,
        "base_current_a": 12.0,
        "base_load": float(
            rng.uniform(0.45, 0.75)
        ),
    }

    parameters.update(
        random_noise_parameters(rng)
    )

    return SimulatorConfig(**parameters)


def sample_test_config(
    shift_type: str,
    rng: np.random.Generator,
) -> SimulatorConfig:

    # Begin with an in-distribution configuration.
    parameters = asdict(
        sample_training_config(rng)
    )

    if shift_type == "ambient_shift":

        # Make ambient temperature the dominant
        # temperature floor in the simulation.
        parameters["ambient_temperature_c"] = float(
            rng.uniform(40.0, 48.0)
        )

        parameters["base_temperature_c"] = float(
            rng.uniform(35.0, 42.0)
        )

    elif shift_type == "load_shift":

        parameters["base_load"] = float(
            rng.uniform(0.80, 0.92)
        )

    elif shift_type == "precursor_shift":

        parameters["precursor_duration_seconds"] = float(
            rng.uniform(420.0, 600.0)
        )

    elif shift_type == "onset_shift":

        parameters["failure_start_seconds"] = int(
            rng.integers(1650, 2201)
        )

    elif shift_type == "sensor_noise_shift":

        parameters.update(
            random_noise_parameters(
                rng,
                minimum=1.75,
                maximum=2.50,
            )
        )

    elif shift_type == "combined_shift":

        parameters["ambient_temperature_c"] = float(
            rng.uniform(40.0, 48.0)
        )

        parameters["base_temperature_c"] = float(
            rng.uniform(35.0, 42.0)
        )

        parameters["base_load"] = float(
            rng.uniform(0.80, 0.92)
        )

        parameters["precursor_duration_seconds"] = float(
            rng.uniform(420.0, 600.0)
        )

        parameters["failure_start_seconds"] = int(
            rng.integers(1650, 2201)
        )

        parameters.update(
            random_noise_parameters(
                rng,
                minimum=1.75,
                maximum=2.25,
            )
        )

    else:
        raise ValueError(
            f"Unsupported shift type: {shift_type}"
        )

    return SimulatorConfig(**parameters)


def calculate_label_onset(
    config: SimulatorConfig,
    failure_mode: FailureMode,
) -> float | None:

    if failure_mode == FailureMode.NORMAL:
        return None

    active_threshold_time = (
        config.failure_start_seconds
        + 0.2 * config.failure_ramp_seconds
    )

    sample_times = np.arange(
        0.0,
        config.duration_seconds,
        config.sample_interval_seconds,
    )

    active_samples = sample_times[
        sample_times >= active_threshold_time
    ]

    if len(active_samples) == 0:
        raise ValueError(
            "Failure becomes active outside simulation duration."
        )

    return float(active_samples[0])


def generate_one_run(
    *,
    run_id: str,
    split: str,
    shift_type: str,
    failure_mode: FailureMode,
    config: SimulatorConfig,
    seed: int,
) -> dict:

    simulator = MotorBearingSimulator(
        config=config
    )

    dataframe = simulator.run(
        failure_mode=failure_mode,
        seed=seed,
    )

    dataframe.insert(
        0,
        "run_id",
        run_id,
    )

    output_directory = OUTPUT_DIR / split

    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        output_directory
        / f"{run_id}.csv"
    )

    dataframe.to_csv(
        output_path,
        index=False,
    )

    configuration = asdict(config)

    manifest_record = {
        "run_id": run_id,
        "split": split,
        "shift_type": shift_type,
        "failure_mode": failure_mode.value,
        "seed": seed,
        "file_path": str(
            output_path.relative_to(PROJECT_ROOT)
        ),
        "physical_failure_start_seconds": (
            config.failure_start_seconds
            if failure_mode != FailureMode.NORMAL
            else None
        ),
        "label_failure_onset_seconds": (
            calculate_label_onset(
                config,
                failure_mode,
            )
        ),
        **configuration,
    }

    return manifest_record


def generate_training_and_validation(
    rng: np.random.Generator,
    manifest_records: list[dict],
    seed_counter: int,
) -> int:

    print("\nGenerating training and validation runs...")

    partitions = (
        (
            "train",
            TRAIN_RUNS_PER_SCENARIO,
        ),
        (
            "validation",
            VALIDATION_RUNS_PER_SCENARIO,
        ),
    )

    for split, runs_per_scenario in partitions:

        for failure_mode in SCENARIOS:

            for run_index in range(
                runs_per_scenario
            ):

                config = sample_training_config(rng)

                run_id = (
                    f"robustness_v1_{split}_"
                    f"{failure_mode.value}_"
                    f"{run_index + 1:03d}"
                )

                record = generate_one_run(
                    run_id=run_id,
                    split=split,
                    shift_type="in_distribution",
                    failure_mode=failure_mode,
                    config=config,
                    seed=seed_counter,
                )

                manifest_records.append(record)

                seed_counter += 1

                print(
                    f"  {split:10s} | "
                    f"{run_id}"
                )

    return seed_counter


def generate_unseen_test(
    rng: np.random.Generator,
    manifest_records: list[dict],
    seed_counter: int,
) -> int:

    print("\nGenerating unseen distribution-shift runs...")

    for shift_type in TEST_SHIFTS:

        print(f"\nShift: {shift_type}")

        for failure_mode in SCENARIOS:

            for run_index in range(
                TEST_RUNS_PER_MODE_PER_SHIFT
            ):

                config = sample_test_config(
                    shift_type,
                    rng,
                )

                run_id = (
                    f"robustness_v1_unseen_test_"
                    f"{shift_type}_"
                    f"{failure_mode.value}_"
                    f"{run_index + 1:03d}"
                )

                record = generate_one_run(
                    run_id=run_id,
                    split="unseen_test",
                    shift_type=shift_type,
                    failure_mode=failure_mode,
                    config=config,
                    seed=seed_counter,
                )

                manifest_records.append(record)

                seed_counter += 1

                print(
                    f"  {run_id}"
                )

    return seed_counter


def validate_manifest(
    manifest: pd.DataFrame,
) -> None:

    if manifest["run_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate run IDs found in manifest."
        )

    expected_counts = {
        "train": (
            len(SCENARIOS)
            * TRAIN_RUNS_PER_SCENARIO
        ),
        "validation": (
            len(SCENARIOS)
            * VALIDATION_RUNS_PER_SCENARIO
        ),
        "unseen_test": (
            len(TEST_SHIFTS)
            * len(SCENARIOS)
            * TEST_RUNS_PER_MODE_PER_SHIFT
        ),
    }

    actual_counts = (
        manifest["split"]
        .value_counts()
        .to_dict()
    )

    for split, expected in expected_counts.items():

        actual = actual_counts.get(split, 0)

        if actual != expected:
            raise RuntimeError(
                f"{split}: expected {expected} runs, "
                f"found {actual}"
            )

    # Verify every test shift contains every scenario.
    test_manifest = manifest[
        manifest["split"] == "unseen_test"
    ]

    for shift in TEST_SHIFTS:

        shift_data = test_manifest[
            test_manifest["shift_type"] == shift
        ]

        observed_modes = set(
            shift_data["failure_mode"]
        )

        expected_modes = {
            mode.value
            for mode in SCENARIOS
        }

        if observed_modes != expected_modes:
            raise RuntimeError(
                f"Scenario coverage is incomplete for {shift}"
            )

    print("\nManifest validation: PASSED")


def main() -> None:

    print("=" * 72)
    print("CAUSALMIND - ROBUSTNESS V1 DATA GENERATION")
    print("=" * 72)

    print(f"Output: {OUTPUT_DIR}")

    rng = np.random.default_rng(BASE_SEED)

    manifest_records: list[dict] = []

    seed_counter = BASE_SEED

    seed_counter = generate_training_and_validation(
        rng,
        manifest_records,
        seed_counter,
    )

    seed_counter = generate_unseen_test(
        rng,
        manifest_records,
        seed_counter,
    )

    manifest = pd.DataFrame(
        manifest_records
    )

    validate_manifest(manifest)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest.to_csv(
        MANIFEST_PATH,
        index=False,
    )

    print("\n" + "=" * 72)
    print("ROBUSTNESS DATA GENERATION COMPLETED")
    print("=" * 72)

    print("\nRun counts:")
    print(
        manifest["split"]
        .value_counts()
        .to_string()
    )

    print("\nTest shift counts:")
    print(
        manifest[
            manifest["split"] == "unseen_test"
        ]["shift_type"]
        .value_counts()
        .to_string()
    )

    print("\nScenario counts:")
    print(
        manifest.groupby(
            ["split", "failure_mode"]
        ).size().to_string()
    )

    print(f"\nTotal runs: {len(manifest)}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
