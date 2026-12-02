
from pathlib import Path

from causalmind.simulation import FailureMode, MotorBearingSimulator


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "data" / "synthetic"


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    simulator = MotorBearingSimulator()

    for failure_mode in FailureMode:
        dataset = simulator.run(
            failure_mode=failure_mode,
            seed=42,
        )

        output_path = OUTPUT_DIR / f"{failure_mode.value}.csv"
        dataset.to_csv(output_path, index=False)

        print(
            f"Generated {failure_mode.value}: "
            f"{len(dataset)} rows -> {output_path}"
        )


if __name__ == "__main__":
    main()
