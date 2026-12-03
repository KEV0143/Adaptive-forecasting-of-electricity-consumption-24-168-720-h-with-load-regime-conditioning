"""Plot paired differences in MAE from archived trajectory-level errors."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.analyze_fixed_model_results import paired_intervals

ROOT = Path(__file__).resolve().parents[1]
CONTROLS = {
    "LeadWeightedEnsemble": "Lead-specific weights",
    "StaticMAEEnsemble": "Static MAE-optimal weights",
}
# Key, horizon in hours, block length in consecutive forecast origins, bootstrap seed.
HORIZONS = [("24h", 24, 7, 42), ("7d", 168, 5, 43), ("1m", 720, 5, 44)]


def summarize(trajectories: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for key, hours, block, seed in HORIZONS:
        group = trajectories.loc[trajectories["horizon_name"] == key].sort_values(
            "origin_timestamp"
        )
        if group["origin_timestamp"].duplicated().any():
            raise ValueError(f"Duplicate forecast origin for {key}")
        errors = group[list(CONTROLS)]
        if not np.isfinite(errors.to_numpy()).all():
            raise ValueError(f"Missing or non-finite error difference for {key}")
        lower, upper = paired_intervals(
            errors.to_numpy(), block, repetitions=4000, seed=seed
        )
        for column, control in enumerate(CONTROLS):
            rows.append(
                {
                    "horizon_hours": hours,
                    "control": control,
                    "n_origins": len(group),
                    "delta_MAE": errors[control].mean(),
                    "lower": lower[column],
                    "upper": upper[column],
                }
            )
    return pd.DataFrame(rows)


def plot(summary: pd.DataFrame, output: Path) -> None:
    fig, (axis, values_axis) = plt.subplots(
        1, 2, figsize=(9.4, 4.3), gridspec_kw={"width_ratios": [2.4, 1.15]}
    )
    fig.subplots_adjust(left=0.16, right=0.985, top=0.94, bottom=0.20, wspace=0.08)
    values_axis.axis("off")
    for item in (axis, values_axis):
        item.set_ylim(-0.2, 7.8)
    axis.spines[["top", "left", "right"]].set_visible(False)
    axis.spines["bottom"].set_color("#89929b")
    axis.grid(axis="x", color="#e1e5e8", linewidth=0.8, zorder=0)
    axis.axvline(0, color="#414952", linewidth=1.1, zorder=1)
    ticks = []
    tick_labels = []
    for position, (control, title) in enumerate(CONTROLS.items()):
        group = summary[summary["control"] == control]
        top = 7.3 - 4.0 * position
        color = ["#245e79", "#8d4526"][position]
        axis.text(
            0,
            top,
            title,
            transform=axis.get_yaxis_transform(),
            fontsize=11,
            fontweight="bold",
            va="center",
            color=color,
        )
        for i, row in enumerate(group.itertuples(index=False)):
            y = top - 1 - i
            axis.plot(
                [row.lower, row.upper],
                [y, y],
                color=color,
                linewidth=2,
                marker="|",
                markersize=8,
            )
            axis.scatter(row.delta_MAE, y, color=color, s=38, zorder=3)
            values_axis.text(
                0,
                y,
                f"{row.delta_MAE:+.2f}   [{row.lower:+.2f}, {row.upper:+.2f}]",
                va="center",
                fontfamily="DejaVu Sans Mono",
                fontsize=9.6,
            )
            ticks.append(y)
            tick_labels.append(f"{row.horizon_hours} h")
    values_axis.text(
        0, 7.3, "Difference [95% interval]", fontsize=10, fontweight="bold", va="center"
    )
    axis.set_yticks(ticks, tick_labels)
    axis.tick_params(axis="y", length=0, pad=9)
    axis.margins(x=0.06)
    axis.set_xlabel(
        "MAE of control minus MAE of regime-weighted ensemble (MWh)", labelpad=9
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output, dpi=190, bbox_inches="tight", facecolor="white", pad_inches=0.18
    )
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/paired_mae.png"))
    args = parser.parse_args()
    file = ROOT / "results/fixed_model/trajectory_comparisons.csv"
    summary = summarize(pd.read_csv(file, parse_dates=["origin_timestamp"]))
    plot(summary, args.output)
    print(summary.round(3).to_string(index=False))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
