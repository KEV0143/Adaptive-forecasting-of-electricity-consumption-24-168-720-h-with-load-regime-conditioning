"""Create a synthetic Excel input for checking the forecasting pipeline."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/demo/hourly_energy.xlsx")
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")

    timestamp = pd.date_range("2012-01-01", "2023-01-31 23:00:00", freq="h")
    rng = np.random.default_rng(42)
    hour = timestamp.hour.to_numpy()
    year_phase = 2 * np.pi * timestamp.dayofyear.to_numpy() / 365.25
    daily = np.sin(2 * np.pi * (hour - 15) / 24)
    temperature = (
        8 - 13 * np.cos(year_phase) + 3 * daily + rng.normal(0, 0.6, len(timestamp))
    )
    load = (
        4200
        + 45 * np.maximum(14 - temperature, 0)
        + 520 * np.sin(2 * np.pi * (hour - 7) / 24)
        - 300 * (timestamp.dayofweek.to_numpy() >= 5)
        + rng.normal(0, 90, len(timestamp))
    )
    frame = pd.DataFrame(
        {
            "timestamp": timestamp,
            "timestamp_end": timestamp + pd.Timedelta(hours=1),
            "load": np.round(load, 2),
            "temperature": np.round(temperature, 2),
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_excel(args.output, index=False)
    print(f"Wrote {len(frame)} synthetic hourly rows to {args.output}")


if __name__ == "__main__":
    main()
