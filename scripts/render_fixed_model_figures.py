"""Reproduce the revised scientific figures from the frozen experiment."""

import argparse
import json
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

decimal = FuncFormatter(lambda x, _pos: f"{x:g}".replace(".", ","))


def polish(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#303030")
        ax.spines[side].set_linewidth(0.65)
    ax.tick_params(direction="out", pad=3)
    ax.yaxis.set_major_formatter(decimal)
    ax.grid(axis="y", color="#dddddd", linewidth=0.45)
    ax.set_axisbelow(True)


def export(fig, stem, output_dir, preview_dir):
    fig.canvas.draw()
    for suffix in ("png", "svg", "pdf"):
        fig.savefig(output_dir / f"{stem}.{suffix}", dpi=600)
    if preview_dir:
        fig.savefig(preview_dir / f"{stem}.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--figure-dir", type=Path, required=True)
    parser.add_argument("--preview-dir", type=Path)
    args = parser.parse_args()
    data = args.input_dir.resolve()
    out = args.figure_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.preview_dir:
        args.preview_dir.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "axes.linewidth": 0.65,
            "axes.unicode_minus": True,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "mathtext.fontset": "stix",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.major.size": 3,
            "ytick.major.size": 3,
        }
    )

    weights = pd.read_csv(data / "AdaptiveLeadRegimeWeighted_weights.csv")
    regimes = [
        ("stable", "Устойчивый", "#244d78", "-"),
        ("transition", "Переходный", "#676767", (0, (5.5, 2.2))),
        ("peak", "Пиковый", "#a04030", (0, (4.8, 1.9, 1.2, 1.9))),
    ]
    models = [
        ("SeasonalNaive", "Недельный повтор"),
        ("XGBoost", "XGBoost"),
        ("LightGBM", "LightGBM"),
        ("CatBoost", "CatBoost"),
    ]
    fig = plt.figure(figsize=(6.46, 4.90))
    axes = [
        fig.add_axes([left, bottom, 0.37, 0.30])
        for bottom in (0.55, 0.11)
        for left in (0.11, 0.59)
    ]
    counts = {}
    for i, (ax, (model, title)) in enumerate(zip(axes, models)):
        polish(ax)
        ax.set_title(f"{'абвг'[i]}) {title}", loc="left", pad=5)
        for regime, label, color, style in regimes:
            series = weights[
                (weights.horizon_name == "7d")
                & (weights.issue_regime == regime)
                & (weights.model == model)
            ].sort_values("lead_hours")
            assert len(series) == 168 and np.isfinite(series.weight).all()
            counts[regime] = int(series.n_origins.iloc[0])
            ax.plot(
                series.lead_hours,
                series.weight,
                color=color,
                linestyle=style,
                linewidth=1.15,
            )
        ax.set_xlim(1, 168)
        ax.set_xticks([1, 48, 96, 144, 168])
        ax.set_ylim(0, 0.5)
        ax.set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5])
        if i < 2:
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel("Шаг прогноза $h$, ч", labelpad=4)
    fig.text(0.018, 0.48, "Вес модели", rotation=90, va="center")
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linestyle=style,
            linewidth=1.35,
            label=f"{label} ($n={counts[regime]}$)",
        )
        for regime, label, color, style in regimes
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.984),
        ncol=3,
        frameon=False,
        handlelength=2.8,
        columnspacing=1.4,
        handletextpad=0.6,
        fontsize=9.5,
    )
    export(fig, "ensemble_weights", out, args.preview_dir)

    profiles = pd.read_csv(data / "figure_2_profile.csv")
    comparators = [
        ("WeightedEnsemble", "Общие обратные веса", "#676767", (0, (5.5, 2.2)), None),
        ("LeadWeightedEnsemble", "Веса по шагу", "#244d78", (0, (3.5, 1.8)), "o"),
        ("StaticMAEEnsemble", "Статические веса", "#a04030", "-", None),
    ]
    fig = plt.figure(figsize=(6.46, 5.10))
    axes = [
        fig.add_axes([0.13, bottom, 0.825, 0.185]) for bottom in (0.645, 0.37, 0.095)
    ]
    scales = {}
    for i, (ax, name, horizon) in enumerate(
        zip(axes, ("24h", "7d", "1m"), (24, 168, 720))
    ):
        polish(ax)
        ax.set_title(f"{'абв'[i]}) $H={horizon}$ ч", loc="left", pad=5)
        ax.axhline(0, color="#333333", linewidth=0.75, zorder=2)
        shown = []
        for model, label, color, style, marker in comparators:
            series = profiles[
                (profiles.horizon_name == name) & (profiles.comparator == model)
            ].sort_values("lead_center")
            assert (
                len(series)
                and np.isfinite(series[["mean", "lower", "upper"]]).all().all()
            )
            shown.extend(series["mean"].tolist())
            if model == "StaticMAEEnsemble":
                shown.extend(series.lower.tolist())
                shown.extend(series.upper.tolist())
                ax.fill_between(
                    series.lead_center,
                    series.lower,
                    series.upper,
                    color="#a7a7a7",
                    alpha=0.22,
                    linewidth=0,
                    zorder=1,
                )
                ax.plot(
                    series.lead_center,
                    series.lower,
                    color="#919191",
                    linewidth=0.45,
                    zorder=1,
                )
                ax.plot(
                    series.lead_center,
                    series.upper,
                    color="#919191",
                    linewidth=0.45,
                    zorder=1,
                )
            ax.plot(
                series.lead_center,
                series["mean"],
                color=color,
                linestyle=style,
                linewidth=1.25,
                marker=marker,
                markersize=2.8,
                markerfacecolor="white",
                markeredgewidth=0.7,
                markevery=max(1, len(series) // 7),
                zorder=3,
            )
        step = {24: 5, 168: 10, 720: 10}[horizon]
        lower = step * np.floor(min(shown) / step)
        upper = step * np.ceil(max(shown) / step)
        ax.set_ylim(lower, upper)
        tickstep = {24: 5, 168: 20, 720: 20}[horizon]
        ax.set_yticks(
            np.arange(np.ceil(lower / tickstep) * tickstep, upper + 1, tickstep)
        )
        ax.set_xlim(1, horizon)
        ax.set_xticks(
            {
                24: [1, 6, 12, 18, 24],
                168: [1, 24, 48, 72, 96, 120, 144, 168],
                720: [1, 120, 240, 360, 480, 600, 720],
            }[horizon]
        )
        scales[name] = [float(lower), float(upper)]
    axes[-1].set_xlabel("Шаг прогноза $h$, ч", labelpad=4)
    fig.text(0.018, 0.46, "Разность MAE, МВт·ч", rotation=90, va="center")
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linestyle=style,
            linewidth=1.35,
            marker=marker,
            markersize=3,
            markerfacecolor="white",
            markeredgewidth=0.7,
            label=label,
        )
        for model, label, color, style, marker in comparators
    ]
    handles.append(
        Patch(
            facecolor="#a7a7a7",
            edgecolor="#919191",
            linewidth=0.45,
            alpha=0.35,
            label="95%-й интервал",
        )
    )
    fig.legend(
        handles=[handles[0], handles[2], handles[1], handles[3]],
        loc="upper center",
        bbox_to_anchor=(0.54, 0.99),
        ncol=2,
        frameon=False,
        handlelength=2.8,
        columnspacing=2.0,
        handletextpad=0.6,
        fontsize=9.5,
    )
    export(fig, "paired_error_comparison", out, args.preview_dir)

    archive = out.parent / (out.name + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(out.glob("*")):
            if path.suffix in {".png", ".pdf", ".svg"}:
                z.write(path, path.name)
    print(
        json.dumps(
            {
                "figures": 2,
                "figure_1_panels": 4,
                "figure_2_scales": scales,
                "archive": str(archive),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
