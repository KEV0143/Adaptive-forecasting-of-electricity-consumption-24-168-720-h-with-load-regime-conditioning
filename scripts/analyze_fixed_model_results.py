"""Paired scientific analysis and two publication figures for the article.

The bootstrap unit is a whole forecast trajectory. Overlapping target hours
are never treated as independent replicates. Seeds and bins are recorded.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from energy_forecasting.ensemble import inverse_error_weights

ADAPTIVE = "AdaptiveLeadRegimeWeighted"
HORIZONS = [("24h", 24), ("7d", 168), ("1m", 720)]


def block_indices(n, length, repetitions, rng):
    """Ordinary moving-block resampling; last sampled block is truncated."""
    if not 1 <= length <= n:
        raise ValueError("Block length must lie between one and n.")
    starts = rng.integers(
        0, n - length + 1, size=(repetitions, int(np.ceil(n / length)))
    )
    return (starts[:, :, None] + np.arange(length)).reshape(repetitions, -1)[:, :n]


def paired_intervals(matrix, length, repetitions=4000, seed=42):
    """Matrix rows are issue dates, columns are lead bins or comparators."""
    matrix = np.asarray(matrix, dtype=float)
    idx = block_indices(len(matrix), length, repetitions, np.random.default_rng(seed))
    # Counts avoid an unnecessarily large repetitions x n x lead allocation.
    counts = np.stack([np.bincount(row, minlength=len(matrix)) for row in idx])
    replicates = counts @ matrix / len(matrix)
    return np.quantile(replicates, [0.025, 0.975], axis=0)


def savefig(fig, stem):
    for suffix in ["png", "pdf", "svg"]:
        fig.savefig(
            str(stem) + "." + suffix,
            dpi=600,
            facecolor="white",
            bbox_inches="tight",
            pad_inches=0.035,
        )
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input-dir", type=Path, required=True)
    p.add_argument("--figure-dir", type=Path, required=True)
    args = p.parse_args()
    out = args.input_dir
    figures = args.figure_dir
    figures.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(
        out / "test_predictions_all.csv.gz",
        parse_dates=["origin_timestamp", "target_timestamp"],
    )
    df["loss"] = abs(df.y_pred - df.y_true)
    summary = {
        "bootstrap_repetitions": 4000,
        "seed": 42,
        "comparison": {},
        "counts": {},
        "weight_diagnostics": {},
    }
    comparisons = []
    profiles = []
    regimes = []
    sensitivity = []
    controls = [
        "MeanEnsemble",
        "WeightedEnsemble",
        "LeadWeightedEnsemble",
        "AdaptiveRegimeWeighted",
        "StaticMAEEnsemble",
    ]
    for hi, (name, H) in enumerate(HORIZONS):
        frame = df[df.horizon_name == name]
        panel = frame.pivot(
            index=["origin_timestamp", "lead_hours"], columns="model", values="loss"
        ).sort_index()
        trajectories = (
            (panel[controls].sub(panel[ADAPTIVE], axis=0)).groupby(level=0).mean()
        )
        lengths = [7, 14, 28] if H == 24 else ([3, 5, 7] if H == 168 else [5, 7, 9])
        primary = lengths[0] if H == 24 else 5
        ci = paired_intervals(trajectories.to_numpy(), primary, seed=42 + hi)
        summary["counts"][name] = {
            "origins": int(frame.origin_timestamp.nunique()),
            "forecast_pairs": int(len(panel)),
            "distinct_target_hours": int(frame.target_timestamp.nunique()),
            "primary_block_origins": primary,
            "issue_regimes": frame[frame.model == ADAPTIVE]
            .groupby("issue_regime")
            .origin_timestamp.nunique()
            .to_dict(),
        }
        summary["comparison"][name] = {}
        for j, control in enumerate(controls):
            row = {
                "horizon_name": name,
                "comparator": control,
                "delta_MAE": float(trajectories[control].mean()),
                "lower": float(ci[0, j]),
                "upper": float(ci[1, j]),
                "block_origins": primary,
            }
            comparisons.append(row)
            summary["comparison"][name][control] = row
        for length in lengths:
            cis = paired_intervals(trajectories.to_numpy(), length, seed=42 + hi)
            for j, control in enumerate(controls):
                sensitivity.append(
                    {
                        "horizon_name": name,
                        "comparator": control,
                        "block_origins": length,
                        "delta_MAE": float(trajectories[control].mean()),
                        "lower": float(cis[0, j]),
                        "upper": float(cis[1, j]),
                    }
                )
        # Equal fixed bins; no moving smoothing or selective hours.
        bin_hours = {24: 1, 168: 6, 720: 24}[H]
        for control in [
            "StaticMAEEnsemble",
            "LeadWeightedEnsemble",
            "WeightedEnsemble",
        ]:
            diff = panel[control] - panel[ADAPTIVE]
            values = diff.unstack("lead_hours").to_numpy()
            binned = values.reshape(len(values), H // bin_hours, bin_hours).mean(axis=2)
            cis = paired_intervals(binned, primary, seed=42 + hi)
            for b in range(H // bin_hours):
                profiles.append(
                    {
                        "horizon_name": name,
                        "comparator": control,
                        "lead_center": 1 + b * bin_hours + (bin_hours - 1) / 2,
                        "bin_hours": bin_hours,
                        "mean": float(binned[:, b].mean()),
                        "lower": float(cis[0, b]),
                        "upper": float(cis[1, b]),
                    }
                )
        for regime, group in frame.groupby("issue_regime"):
            vals = group.groupby("model").loss.mean()
            regimes.append(
                {
                    "horizon_name": name,
                    "regime": regime,
                    "n_origins": int(group.origin_timestamp.nunique()),
                    "adaptive_MAE": float(vals[ADAPTIVE]),
                    "static_MAE": float(vals.StaticMAEEnsemble),
                    "lead_MAE": float(vals.LeadWeightedEnsemble),
                    "global_MAE": float(vals.WeightedEnsemble),
                }
            )
        w = pd.read_csv(out / "AdaptiveLeadRegimeWeighted_weights.csv")
        w = w[w.horizon_name == name]
        summary["weight_diagnostics"][name] = {
            "min_n_origins": int(w.n_origins.min()),
            "min_weight": float(w.weight.min()),
            "max_weight": float(w.weight.max()),
            "max_sum_error": float(
                abs(w.groupby(["lead_hours", "issue_regime"]).weight.sum() - 1).max()
            ),
        }
    pd.DataFrame(comparisons).to_csv(out / "paired_comparisons.csv", index=False)
    pd.DataFrame(profiles).to_csv(out / "figure_2_profile.csv", index=False)
    pd.DataFrame(regimes).to_csv(out / "regime_comparisons.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "bootstrap_sensitivity.csv", index=False)
    # Numerical theorem checks across many non-degenerate error vectors.
    rng = np.random.default_rng(42)
    max_bound_ratio = 0.0
    max_stationarity = 0.0
    for _ in range(2000):
        e = rng.uniform(1, 500, 4)
        ep = np.maximum(0, e + rng.normal(0, 5, 4))
        eps = 1e-6
        w = inverse_error_weights(pd.Series(e))
        wp = inverse_error_weights(pd.Series(ep))
        bound = 2 / (min(e.min(), ep.min()) + eps) * abs(ep - e).max()
        max_bound_ratio = max(max_bound_ratio, float(abs(wp - w).sum() / bound))
        max_stationarity = max(max_stationarity, float(np.ptp((e + eps) * w)))
        assert abs(wp - w).sum() <= bound + 1e-12
    summary["mathematical_checks"] = {
        "cases": 2000,
        "largest_L1_bound_ratio": max_bound_ratio,
        "max_KKT_stationarity_error": max_stationarity,
    }
    (out / "article_analysis.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#777777",
            "axes.linewidth": 0.65,
            "grid.color": "#e1e3e5",
            "grid.linewidth": 0.55,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    colors = {
        "SeasonalNaive": "#8b8e93",
        "XGBoost": "#df6b3e",
        "LightGBM": "#159b82",
        "CatBoost": "#347cb6",
    }
    styles = {"SeasonalNaive": "--", "XGBoost": "-", "LightGBM": "-.", "CatBoost": ":"}
    # Figure 1 is fixed in advance at H=168 and always includes all regimes.
    weights = pd.read_csv(out / "AdaptiveLeadRegimeWeighted_weights.csv")
    weights = weights[weights.horizon_name == "7d"]
    weight_ceiling = max(0.5, float(np.ceil(weights.weight.max() * 10) / 10))
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.65), sharey=True)
    titles = {"stable": "Устойчивый", "transition": "Переходный", "peak": "Пиковый"}
    for ax, regime in zip(axs, ["stable", "transition", "peak"]):
        wf = weights[weights.issue_regime == regime]
        n = int(wf.n_origins.iloc[0]) if not wf.empty else 0
        ax.set_title(titles[regime] + f"\n$n_c={n}$", loc="left", fontweight="medium")
        ax.axhline(0.25, color="#b4b8bb", lw=0.7, ls=(0, (2, 3)), zorder=0)
        for model in colors:
            line = wf[wf.model == model].sort_values("lead_hours")
            ax.plot(
                line.lead_hours,
                line.weight,
                color=colors[model],
                ls=styles[model],
                lw=1.45,
            )
        ax.set_xlim(1, 168)
        ax.set_xticks([1, 48, 96, 168])
        ax.set_xlabel("Шаг прогноза h, ч")
        ax.grid(axis="y")
        ax.set_ylim(0, weight_ceiling)
        ax.set_yticks(np.arange(0, weight_ceiling + 0.05, 0.1))
    axs[0].set_ylabel("Вес модели")
    handles = [
        Line2D(
            [0],
            [0],
            color=colors[m],
            ls=styles[m],
            lw=1.8,
            label={"SeasonalNaive": "Недельный повтор"}.get(m, m),
        )
        for m in colors
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.015),
        ncol=4,
        frameon=False,
        handlelength=2.1,
        columnspacing=1.1,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.085, right=0.995, top=0.83, bottom=0.28, wspace=0.2)
    savefig(fig, figures / "Рисунок_1_Веса_ансамбля")
    # Figure 2: paired improvement, matched colors, common y-axis, zero line.
    prof = pd.DataFrame(profiles)
    comp_colors = {
        "StaticMAEEnsemble": "#df6b3e",
        "LeadWeightedEnsemble": "#159b82",
        "WeightedEnsemble": "#7c8187",
    }
    comp_labels = {
        "StaticMAEEnsemble": "Статический MAE",
        "LeadWeightedEnsemble": "Только шаг",
        "WeightedEnsemble": "Общие веса",
    }
    comp_ls = {
        "StaticMAEEnsemble": "-",
        "LeadWeightedEnsemble": "-.",
        "WeightedEnsemble": "--",
    }
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.8), sharey=True)
    for ax, (name, H) in zip(axs, HORIZONS):
        ax.set_title(f"H = {H} ч", loc="left", fontweight="medium")
        ax.axhline(0, color="#494e53", lw=0.9, zorder=1)
        for model in comp_colors:
            line = prof[(prof.horizon_name == name) & (prof.comparator == model)]
            if model == "StaticMAEEnsemble":
                ax.fill_between(
                    line.lead_center,
                    line.lower,
                    line.upper,
                    color=comp_colors[model],
                    alpha=0.13,
                    lw=0,
                )
            ax.plot(
                line.lead_center,
                line["mean"],
                color=comp_colors[model],
                ls=comp_ls[model],
                lw=1.35,
                marker="o" if model == "StaticMAEEnsemble" else None,
                ms=2.1,
                mew=0,
            )
        ax.set_xlim(0, H)
        ax.set_xticks(
            {
                24: [1, 6, 12, 18, 24],
                168: [1, 48, 96, 168],
                720: [1, 168, 336, 504, 720],
            }[H]
        )
        ax.set_xlabel("Шаг прогноза h, ч")
        ax.grid(axis="y")
    axs[0].set_ylabel("Снижение MAE, МВт·ч")
    handles = [
        Line2D(
            [0], [0], color=comp_colors[m], ls=comp_ls[m], lw=1.6, label=comp_labels[m]
        )
        for m in comp_colors
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.51, 0.012),
        ncol=3,
        frameon=False,
        handlelength=2.1,
        columnspacing=1.1,
        fontsize=8,
    )
    fig.subplots_adjust(left=0.11, right=0.995, top=0.91, bottom=0.28, wspace=0.17)
    savefig(fig, figures / "Рисунок_2_Парное_сравнение_ошибок")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
