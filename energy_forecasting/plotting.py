from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .config import (
    HORIZON_LABELS,
    HORIZON_ORDER,
    MODEL_COLORS,
    MODEL_DISPLAY_NAMES,
    MODEL_LINESTYLES,
    REGIME_COLORS,
    REGIME_LABELS,
)
from .metrics import evaluate_frame


def set_plot_style() -> None:
    sns.set_theme(style="ticks", context="notebook")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Serif",
            "font.size": 11,
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#ffffff",
            "savefig.facecolor": "#ffffff",
            "grid.color": "#d9d9d9",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
        }
    )


def _save(fig: plt.Figure, base_path: Path, dpi: int, formats: tuple[str, ...]) -> None:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        fig.savefig(base_path.with_suffix(f".{fmt}"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def _model_label(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)


def _short_model_label(model_name: str) -> str:
    aliases = {
        "SeasonalNaive": "Baseline",
        "AdaptiveRegimeWeighted": "Regime-weighted",
        "AdaptiveRegimeBest": "Regime-best",
        "AdaptiveLeadRegimeWeighted": "Lead-weighted",
        "AdaptiveLeadRegimeBest": "Lead-best",
    }
    return aliases.get(model_name, _model_label(model_name))


def _regime_label(regime_name: str) -> str:
    return REGIME_LABELS.get(regime_name, regime_name.title())


def _horizon_label(horizon_name: str) -> str:
    return HORIZON_LABELS.get(horizon_name, horizon_name)


def _display_copy(frame: pd.DataFrame) -> pd.DataFrame:
    displayed = frame.copy()
    if "horizon_name" in displayed.columns:
        displayed["horizon_name"] = displayed["horizon_name"].map(_horizon_label).fillna(displayed["horizon_name"])
    if "model" in displayed.columns:
        displayed["model"] = displayed["model"].map(_model_label).fillna(displayed["model"])
    if "issue_regime" in displayed.columns:
        displayed["issue_regime"] = displayed["issue_regime"].map(_regime_label).fillna(displayed["issue_regime"])
    if "target_regime" in displayed.columns:
        displayed["target_regime"] = displayed["target_regime"].map(_regime_label).fillna(displayed["target_regime"])
    if "regime" in displayed.columns:
        displayed["regime"] = displayed["regime"].map(_regime_label).fillna(displayed["regime"])
    return displayed


def _add_models_caption(fig: plt.Figure, model_names: list[str]) -> None:
    if not model_names:
        return
    display_names = [_model_label(model_name) for model_name in model_names]
    fig.text(0.01, 0.01, "Models: " + ", ".join(display_names), ha="left", va="bottom", fontsize=8)


def _place_figure_legend(fig: plt.Figure, handles, labels, ncol: int = 4, y: float = 0.98) -> None:
    if not handles:
        return
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, y),
        ncol=min(ncol, len(labels)),
        frameon=False,
    )


def _format_axis(ax: plt.Axes, x_grid: bool = False) -> None:
    ax.grid(axis="y", alpha=0.6)
    if x_grid:
        ax.grid(axis="x", alpha=0.25)
    ax.set_axisbelow(True)


def _format_time_axis(ax: plt.Axes, maxticks: int = 8) -> None:
    locator = mdates.AutoDateLocator(minticks=4, maxticks=maxticks)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.tick_params(axis="x", rotation=0)
    ax.xaxis.get_offset_text().set_visible(False)
    ax.margins(x=0.01)


def _format_daily_axis(ax: plt.Axes, interval: int = 4) -> None:
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=interval))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.tick_params(axis="x", rotation=0)
    ax.xaxis.get_offset_text().set_visible(False)
    ax.margins(x=0.01)


def _format_horizon_time_axis(ax: plt.Axes, horizon_name: str) -> None:
    if horizon_name == "24h":
        ax.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n%d %b"))
    elif horizon_name == "7d":
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    elif horizon_name == "1m":
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=7))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    else:
        _format_time_axis(ax)
        return
    ax.tick_params(axis="x", rotation=0)
    ax.xaxis.get_offset_text().set_visible(False)
    ax.margins(x=0.01)


def _horizon_filename(horizon_name: str) -> str:
    return {
        "24h": "24_hours",
        "7d": "7_days",
        "1m": "1_month",
    }.get(horizon_name, horizon_name)


def _regime_patches() -> list[Patch]:
    return [
        Patch(facecolor=color, edgecolor="#7f7f7f", linewidth=0.6, alpha=0.55, label=_regime_label(label))
        for label, color in REGIME_COLORS.items()
    ]


def _forecast_line_legend_handles() -> list[Line2D]:
    return [
        Line2D([0], [0], color="#111111", linewidth=2.1, label="Factual data"),
    ]


def _interval_legend_handles() -> list[object]:
    return [
        Line2D([0], [0], color="#111111", linewidth=2.0, label="Factual data"),
        Line2D([0], [0], color=MODEL_COLORS.get("SeasonalNaive", "#777777"), linewidth=1.4, linestyle="--", label="Seasonal baseline"),
        Patch(facecolor="#6F8194", edgecolor="none", alpha=0.24, label="80% prediction interval"),
        Patch(facecolor="#6F8194", edgecolor="none", alpha=0.12, label="95% prediction interval"),
    ]


def _regime_alpha(regime_name: str) -> float:
    return {
        "stable": 0.12,
        "transition": 0.20,
        "peak": 0.28,
    }.get(regime_name, 0.18)


def _select_showcase_models(
    overall_metrics: pd.DataFrame,
    horizon_name: str,
    available_models: list[str],
    max_models: int = 4,
) -> list[str]:
    reference_order = [
        "SeasonalNaive",
        "XGBoost",
        "LightGBM",
        "AdaptiveLeadRegimeWeighted",
        "CatBoost",
        "WeightedEnsemble",
        "ETS",
    ]
    selected = [model_name for model_name in reference_order if model_name in available_models]
    horizon_metrics = overall_metrics.loc[overall_metrics["horizon_name"] == horizon_name].copy()
    overall_winner = None
    if not horizon_metrics.empty:
        ranked = horizon_metrics.sort_values(["sMAPE", "MAE", "model"])
        for model_name in ranked["model"].tolist():
            if model_name in available_models:
                overall_winner = model_name
                break
    if overall_winner is not None and overall_winner not in selected:
        insert_at = 1 if selected else 0
        selected.insert(insert_at, overall_winner)
    if len(selected) >= max_models:
        return selected[:max_models]

    ranked_models = horizon_metrics.sort_values(["sMAPE", "MAE", "model"])["model"].tolist()
    for model_name in ranked_models:
        if model_name in available_models and model_name not in selected:
            selected.append(model_name)
        if len(selected) >= max_models:
            break

    return selected[:max_models]


def _best_overall_model(
    overall_metrics: pd.DataFrame,
    horizon_name: str,
    available_models: set[str] | None = None,
) -> str | None:
    horizon_metrics = overall_metrics.loc[overall_metrics["horizon_name"] == horizon_name].copy()
    if horizon_metrics.empty:
        return None

    ranked = horizon_metrics.sort_values(["sMAPE", "MAE", "model"])
    for model_name in ranked["model"].tolist():
        if available_models is None or model_name in available_models:
            return str(model_name)
    return None


def _select_representative_origin(
    horizon_frame: pd.DataFrame,
    overall_metrics: pd.DataFrame,
    horizon_name: str,
    reference_model: str | None = None,
) -> pd.Timestamp:
    available_models = set(horizon_frame["model"].unique().tolist())
    model_name = reference_model or _best_overall_model(
        overall_metrics,
        horizon_name,
        available_models=available_models,
    )
    if model_name is None:
        return horizon_frame["origin_timestamp"].drop_duplicates().sort_values().iloc[0]

    model_frame = horizon_frame.loc[horizon_frame["model"] == model_name].copy()
    if model_frame.empty:
        return horizon_frame["origin_timestamp"].drop_duplicates().sort_values().iloc[0]

    overall_row = overall_metrics.loc[
        (overall_metrics["horizon_name"] == horizon_name) & (overall_metrics["model"] == model_name)
    ]
    target_smape = float(overall_row.iloc[0]["sMAPE"]) if not overall_row.empty else None
    target_mape = float(overall_row.iloc[0]["MAPE"]) if not overall_row.empty else None

    rows: list[dict[str, object]] = []
    for origin_timestamp, origin_frame in model_frame.groupby("origin_timestamp"):
        metrics = evaluate_frame(origin_frame)
        rows.append(
            {
                "origin_timestamp": origin_timestamp,
                "local_smape": float(metrics["sMAPE"]),
                "local_mape": float(metrics["MAPE"]),
            }
        )

    scores = pd.DataFrame(rows)
    if scores.empty:
        return horizon_frame["origin_timestamp"].drop_duplicates().sort_values().iloc[0]

    if target_smape is None:
        median_idx = len(scores) // 2
        return scores.sort_values("origin_timestamp").iloc[median_idx]["origin_timestamp"]

    scores["smape_distance"] = (scores["local_smape"] - target_smape).abs()
    if target_mape is not None:
        scores["mape_distance"] = (scores["local_mape"] - target_mape).abs()
        sort_cols = ["smape_distance", "mape_distance", "origin_timestamp"]
    else:
        sort_cols = ["smape_distance", "origin_timestamp"]

    return scores.sort_values(sort_cols, ascending=[True] * len(sort_cols)).iloc[0]["origin_timestamp"]


def _shade_regimes(ax: plt.Axes, frame: pd.DataFrame) -> None:
    frame = frame.sort_values("timestamp").reset_index(drop=True)
    if frame.empty:
        return

    start_idx = 0
    current_regime = frame.loc[0, "regime"]
    for idx in range(1, len(frame)):
        if frame.loc[idx, "regime"] != current_regime:
            ax.axvspan(
                frame.loc[start_idx, "timestamp"],
                frame.loc[idx, "timestamp"],
                color=REGIME_COLORS[current_regime],
                alpha=_regime_alpha(current_regime),
                linewidth=0,
            )
            start_idx = idx
            current_regime = frame.loc[idx, "regime"]

    ax.axvspan(
        frame.loc[start_idx, "timestamp"],
        frame.loc[len(frame) - 1, "timestamp"],
        color=REGIME_COLORS[current_regime],
        alpha=_regime_alpha(current_regime),
        linewidth=0,
    )


def plot_overview(df: pd.DataFrame, output_dir: Path, dpi: int, formats: tuple[str, ...]) -> None:
    monthly = df.set_index("timestamp")[["load", "temperature"]].resample("ME").mean().reset_index()
    sample = df.tail(24 * 28).copy()

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), height_ratios=[1.1, 1.0])
    axes[0].plot(monthly["timestamp"], monthly["load"], color="#111111", linewidth=1.7)
    axes[0].set_title("Long-term monthly electricity demand profile")
    axes[0].set_ylabel("Load, MWh")
    _format_axis(axes[0])
    _format_time_axis(axes[0], maxticks=10)

    axes[1].plot(sample["timestamp"], sample["load"], color="#4E6E81", linewidth=1.5, label="Load")
    ax2 = axes[1].twinx()
    ax2.plot(sample["timestamp"], sample["temperature"], color="#9C6A4A", linewidth=1.2, label="Temperature")
    axes[1].set_title("Recent 28-day profile: load and ambient temperature")
    axes[1].set_ylabel("Load, MWh")
    ax2.set_ylabel("Temperature, deg C")
    _format_axis(axes[1])
    _format_daily_axis(axes[1], interval=4)

    handles1, labels1 = axes[1].get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    axes[1].legend(
        handles1 + handles2,
        labels1 + labels2,
        loc="upper left",
        bbox_to_anchor=(0.0, 1.02),
        ncol=2,
        frameon=False,
    )
    fig.tight_layout()
    _save(fig, output_dir / "figures" / "dataset_overview", dpi, formats)


def plot_load_patterns(df: pd.DataFrame, output_dir: Path, dpi: int, formats: tuple[str, ...]) -> None:
    frame = df.copy()
    frame["hour"] = frame["timestamp"].dt.hour
    frame["dow"] = frame["timestamp"].dt.dayofweek
    frame["week_type"] = frame["dow"].map(lambda value: "Weekend" if value >= 5 else "Weekday")
    frame["month"] = frame["timestamp"].dt.month

    hourly = frame.groupby(["hour", "week_type"], as_index=False)["load"].mean()
    heatmap_data = frame.pivot_table(index="month", columns="hour", values="load", aggfunc="mean")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.4), gridspec_kw={"width_ratios": [1.0, 1.25]})
    sns.lineplot(
        data=hourly,
        x="hour",
        y="load",
        hue="week_type",
        palette=["#4E6E81", "#9C6A4A"],
        linewidth=2.0,
        ax=axes[0],
    )
    axes[0].set_title("Mean intra-day pattern")
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("Mean load, MWh")
    axes[0].legend(frameon=False, title="")
    _format_axis(axes[0])

    sns.heatmap(
        heatmap_data,
        cmap="Greys",
        linewidths=0.15,
        linecolor="#f0f0f0",
        cbar_kws={"label": "Mean load, MWh"},
        ax=axes[1],
    )
    axes[1].set_title("Month-hour mean demand heatmap")
    axes[1].set_xlabel("Hour of day")
    axes[1].set_ylabel("Month")
    fig.tight_layout()
    _save(fig, output_dir / "figures" / "load_patterns_and_heatmap", dpi, formats)


def plot_regime_sample(
    df: pd.DataFrame,
    output_dir: Path,
    start_timestamp: str,
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    start = pd.Timestamp(start_timestamp)
    end = start + pd.Timedelta(days=21)
    sample = df.loc[(df["timestamp"] >= start) & (df["timestamp"] < end)].copy()
    if sample.empty:
        sample = df.tail(24 * 21).copy()

    fig, ax = plt.subplots(figsize=(15, 5.5))
    _shade_regimes(ax, sample)
    ax.plot(sample["timestamp"], sample["load"], color="#111111", linewidth=1.5)
    ax.set_title("Example of load-regime segmentation")
    ax.set_ylabel("Load, MWh")
    _format_axis(ax)
    _format_daily_axis(ax, interval=4)
    ax.legend(
        handles=[Line2D([0], [0], color="#111111", linewidth=1.7, label="Observed load")] + _regime_patches(),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=4,
        frameon=False,
        title="",
    )
    fig.tight_layout()
    _save(fig, output_dir / "figures" / "regime_segmentation_example", dpi, formats)


def plot_regime_distribution(
    yearly_regime_share: pd.DataFrame,
    output_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    pivot = yearly_regime_share.pivot(index="year", columns="regime", values="share").fillna(0.0)
    pivot = pivot[[regime for regime in ["stable", "transition", "peak"] if regime in pivot.columns]]

    fig, ax = plt.subplots(figsize=(13, 5))
    bottom = pd.Series(0.0, index=pivot.index)
    for regime in pivot.columns:
        ax.bar(
            pivot.index,
            pivot[regime].values * 100.0,
            bottom=bottom.values * 100.0,
            color=REGIME_COLORS[regime],
            edgecolor="white",
            linewidth=0.5,
            label=_regime_label(regime),
        )
        bottom = bottom + pivot[regime]

    ax.set_title("Yearly distribution of load regimes")
    ax.set_xlabel("Year")
    ax.set_ylabel("Share, %")
    ax.legend(frameon=False, ncol=3)
    _format_axis(ax)
    fig.tight_layout()
    _save(fig, output_dir / "figures" / "regime_distribution_by_year", dpi, formats)


def plot_metrics_heatmaps(
    metrics_df: pd.DataFrame,
    output_dir: Path,
    model_order: list[str],
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    ordered = _display_copy(metrics_df)
    display_model_order = [_model_label(model_name) for model_name in model_order]
    display_horizons = [_horizon_label(horizon_name) for horizon_name in HORIZON_ORDER]
    ordered["model"] = pd.Categorical(ordered["model"], categories=display_model_order, ordered=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6))
    for ax, metric_name in zip(axes, ["MAE", "sMAPE"]):
        pivot = ordered.pivot_table(index="model", columns="horizon_name", values=metric_name)
        pivot = pivot.reindex(display_model_order)
        pivot = pivot[[label for label in display_horizons if label in pivot.columns]]
        sns.heatmap(pivot, cmap="Greys_r", annot=True, fmt=".2f", linewidths=0.25, linecolor="#f0f0f0", ax=ax)
        ax.set_title(f"{metric_name} across models and horizons")
        ax.set_xlabel("Forecast horizon")
        ax.set_ylabel("")

    _add_models_caption(fig, model_order)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, output_dir / "figures" / "model_metrics_heatmap", dpi, formats)


def plot_model_ranks(
    ranks_df: pd.DataFrame,
    output_dir: Path,
    model_order: list[str],
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    frame = _display_copy(ranks_df)
    display_horizons = [_horizon_label(horizon_name) for horizon_name in HORIZON_ORDER]
    frame["horizon_name"] = pd.Categorical(frame["horizon_name"], categories=display_horizons, ordered=True)
    frame = frame.sort_values(["model", "horizon_name"])

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    for model_name in model_order:
        display_name = _model_label(model_name)
        subset = frame.loc[frame["model"] == display_name]
        if subset.empty:
            continue
        ax.plot(
            subset["horizon_name"],
            subset["rank"],
            label=display_name,
            color=MODEL_COLORS.get(model_name),
            linestyle=MODEL_LINESTYLES.get(model_name, "-"),
            marker="o",
            linewidth=1.8,
            markersize=4.5,
        )

    ax.invert_yaxis()
    ax.set_title("Model ranking by forecast horizon (lower is better)")
    ax.set_xlabel("Forecast horizon")
    ax.set_ylabel("Rank by sMAPE")
    _format_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    _place_figure_legend(fig, handles, labels, ncol=4, y=0.965)
    fig.tight_layout(rect=(0, 0.02, 1, 0.90))
    _save(fig, output_dir / "figures" / "model_rankings_by_horizon", dpi, formats)


def plot_regime_winner_map(
    metrics_by_target_regime: pd.DataFrame,
    output_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    frame = metrics_by_target_regime.copy()
    if frame.empty:
        return

    idx = frame.groupby(["horizon_name", "target_regime"])["sMAPE"].idxmin()
    winners = frame.loc[idx].copy()
    horizon_names = [horizon_name for horizon_name in HORIZON_ORDER if horizon_name in winners["horizon_name"].unique()]
    regime_names = [regime_name for regime_name in ["stable", "transition", "peak"] if regime_name in winners["target_regime"].unique()]
    if not horizon_names or not regime_names:
        return

    value_grid = np.full((len(horizon_names), len(regime_names)), np.nan, dtype=float)
    annotations = np.full((len(horizon_names), len(regime_names)), "", dtype=object)
    for row_idx, horizon_name in enumerate(horizon_names):
        for col_idx, regime_name in enumerate(regime_names):
            match = winners.loc[
                (winners["horizon_name"] == horizon_name) & (winners["target_regime"] == regime_name)
            ]
            if match.empty:
                continue
            row = match.iloc[0]
            value_grid[row_idx, col_idx] = float(row["sMAPE"])
            annotations[row_idx, col_idx] = f"{_model_label(row['model'])}\n{row['sMAPE']:.2f}%"

    fig, ax = plt.subplots(figsize=(4.8 + 1.3 * len(regime_names), 3.8 + 0.8 * len(horizon_names)))
    sns.heatmap(
        value_grid,
        cmap="Greys_r",
        linewidths=0.35,
        linecolor="#f0f0f0",
        annot=annotations,
        fmt="",
        cbar_kws={"label": "Best sMAPE, %"},
        xticklabels=[_regime_label(regime_name) for regime_name in regime_names],
        yticklabels=[_horizon_label(horizon_name) for horizon_name in horizon_names],
        ax=ax,
    )
    ax.set_title("Best model by target regime and forecast horizon")
    ax.set_xlabel("Target regime")
    ax.set_ylabel("Forecast horizon")
    fig.tight_layout()
    _save(fig, output_dir / "figures" / "best_model_by_regime_and_horizon", dpi, formats)


def plot_relative_gain(
    gain_df: pd.DataFrame,
    output_dir: Path,
    model_order: list[str],
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    frame = gain_df.loc[gain_df["model"] != "SeasonalNaive"].copy()
    horizon_names = [horizon_name for horizon_name in HORIZON_ORDER if horizon_name in frame["horizon_name"].unique()]
    if not horizon_names:
        return

    fig, axes = plt.subplots(1, len(horizon_names), figsize=(5.2 * len(horizon_names), 5.4), squeeze=False)
    for ax, horizon_name in zip(axes[0], horizon_names):
        subset = frame.loc[frame["horizon_name"] == horizon_name].copy()
        subset = subset.set_index("model").reindex(model_order).reset_index()
        subset = subset.dropna(subset=["sMAPE_gain_pct"])
        if subset.empty:
            continue
        subset = subset.sort_values("sMAPE_gain_pct", ascending=True).reset_index(drop=True)
        ax.barh(
            [_model_label(model_name) for model_name in subset["model"]],
            subset["sMAPE_gain_pct"],
            color=[MODEL_COLORS.get(model_name, "#777777") for model_name in subset["model"]],
            alpha=0.9,
        )
        ax.invert_yaxis()
        ax.axvline(0.0, color="#333333", linewidth=1.0, linestyle="--")
        ax.set_title(f"Gain against baseline: {_horizon_label(horizon_name)}")
        ax.set_xlabel("sMAPE gain against baseline, %")
        ax.set_ylabel("")
        _format_axis(ax, x_grid=True)
        x_min = min(float(subset["sMAPE_gain_pct"].min()), 0.0)
        x_max = max(float(subset["sMAPE_gain_pct"].max()), 0.0)
        axis_pad = max((x_max - x_min) * 0.12, 2.0)
        ax.set_xlim(x_min - axis_pad, x_max + axis_pad)
        offset = max((x_max - x_min) * 0.02, 0.6)
        for patch, value in zip(ax.patches, subset["sMAPE_gain_pct"]):
            x_coord = float(value) + offset if value >= 0 else float(value) - offset
            ha = "left" if value >= 0 else "right"
            ax.text(
                x_coord,
                patch.get_y() + patch.get_height() / 2.0,
                f"{value:.1f}%",
                va="center",
                ha=ha,
                fontsize=8.5,
                color="#333333",
            )

    fig.tight_layout()
    _save(fig, output_dir / "figures" / "gain_against_baseline", dpi, formats)


def plot_leadtime_comparison(
    lead_hour_metrics: pd.DataFrame,
    lead_day_metrics: pd.DataFrame,
    output_dir: Path,
    model_order: list[str],
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2))
    horizon_specs = [
        ("24h", lead_hour_metrics, "lead_hours", "Lead hour"),
        ("7d", lead_day_metrics, "lead_day", "Lead day"),
        ("1m", lead_day_metrics, "lead_day", "Lead day"),
    ]

    for ax, (horizon_name, source_df, x_col, xlabel) in zip(axes, horizon_specs):
        subset = source_df.loc[source_df["horizon_name"] == horizon_name].copy()
        for model_name in model_order:
            model_subset = subset.loc[subset["model"] == model_name]
            if model_subset.empty:
                continue
            ax.plot(
                model_subset[x_col],
                model_subset["sMAPE"],
                color=MODEL_COLORS.get(model_name),
                linestyle=MODEL_LINESTYLES.get(model_name, "-"),
                linewidth=1.7,
                label=_model_label(model_name),
            )
        ax.set_title(f"Percentage deviation from actual: {_horizon_label(horizon_name)}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("sMAPE, %")
        _format_axis(ax)

    handles, labels = axes[0].get_legend_handles_labels()
    _place_figure_legend(fig, handles, labels, ncol=4, y=0.975)
    fig.tight_layout(rect=(0, 0.02, 1, 0.88))
    _save(fig, output_dir / "figures" / "lead_time_error_profiles", dpi, formats)


def plot_horizon_profiles(
    lead_hour_metrics: pd.DataFrame,
    lead_day_metrics: pd.DataFrame,
    output_dir: Path,
    model_order: list[str],
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    horizon_specs = [
        ("24h", lead_hour_metrics, "lead_hours", "Lead hour"),
        ("7d", lead_day_metrics, "lead_day", "Lead day"),
        ("1m", lead_day_metrics, "lead_day", "Lead day"),
    ]

    for horizon_name, source_df, x_col, xlabel in horizon_specs:
        subset = source_df.loc[source_df["horizon_name"] == horizon_name].copy()
        if subset.empty:
            continue

        fig, axes = plt.subplots(2, 1, figsize=(12.5, 7.2), sharex=True)
        for model_name in model_order:
            model_subset = subset.loc[subset["model"] == model_name].copy()
            if model_subset.empty:
                continue
            axes[0].plot(
                model_subset[x_col],
                model_subset["MAE"],
                color=MODEL_COLORS.get(model_name),
                linestyle=MODEL_LINESTYLES.get(model_name, "-"),
                linewidth=1.8,
                marker="o",
                markersize=3.0,
                label=_model_label(model_name),
            )
            axes[1].plot(
                model_subset[x_col],
                model_subset["Bias"],
                color=MODEL_COLORS.get(model_name),
                linestyle=MODEL_LINESTYLES.get(model_name, "-"),
                linewidth=1.8,
                marker="o",
                markersize=3.0,
                label=_model_label(model_name),
            )

        fig.suptitle(f"Deviation from actual by model: {_horizon_label(horizon_name)}", y=0.975, fontsize=14)
        axes[0].set_ylabel("Absolute deviation, MWh")
        axes[1].set_ylabel("Signed deviation, MWh")
        axes[1].set_xlabel(xlabel)
        axes[0].axhline(0.0, color="#4d4d4d", linewidth=0.9, linestyle="--")
        axes[1].axhline(0.0, color="#4d4d4d", linewidth=0.9, linestyle="--")
        _format_axis(axes[0])
        _format_axis(axes[1])

        handles, labels = axes[0].get_legend_handles_labels()
        _place_figure_legend(fig, handles, labels, ncol=4, y=0.945)
        fig.tight_layout(rect=(0, 0.03, 1, 0.86))
        _save(fig, output_dir / "figures" / f"forecast_error_profile_{_horizon_filename(horizon_name)}", dpi, formats)


def plot_regime_heatmap(
    metrics_by_regime: pd.DataFrame,
    output_dir: Path,
    model_order: list[str],
    dpi: int,
    formats: tuple[str, ...],
    regime_axis_label: str = "Issue-time regime",
) -> None:
    horizons = [horizon for horizon in HORIZON_ORDER if horizon in metrics_by_regime["horizon_name"].unique()]
    if not horizons:
        return

    fig, axes = plt.subplots(1, len(horizons), figsize=(5.8 * len(horizons), 6), squeeze=False)
    for ax, horizon_name in zip(axes[0], horizons):
        subset = metrics_by_regime.loc[metrics_by_regime["horizon_name"] == horizon_name].copy()
        subset = _display_copy(subset)
        pivot = subset.pivot_table(index="model", columns="issue_regime", values="sMAPE")
        pivot = pivot.reindex([_model_label(model_name) for model_name in model_order])
        ordered_cols = [_regime_label(regime_name) for regime_name in ["stable", "transition", "peak"]]
        ordered_cols = [label for label in ordered_cols if label in pivot.columns]
        pivot = pivot[ordered_cols]
        sns.heatmap(pivot, cmap="Greys_r", annot=True, fmt=".2f", linewidths=0.25, linecolor="#f0f0f0", ax=ax)
        ax.set_title(f"Regime-sensitive sMAPE: {_horizon_label(horizon_name)}")
        ax.set_xlabel(regime_axis_label)
        ax.set_ylabel("")

    _add_models_caption(fig, model_order)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    _save(fig, output_dir / "figures" / "regime_sensitivity_heatmap", dpi, formats)


def plot_forecast_examples(
    predictions: pd.DataFrame,
    overall_metrics: pd.DataFrame,
    output_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    for horizon_name in [horizon for horizon in HORIZON_ORDER if horizon in predictions["horizon_name"].unique()]:
        horizon_frame = predictions.loc[predictions["horizon_name"] == horizon_name].copy()
        if horizon_frame.empty:
            continue

        overall_winner_model = _best_overall_model(
            overall_metrics,
            horizon_name,
            available_models=set(horizon_frame["model"].unique().tolist()),
        )
        selected_origin = _select_representative_origin(
            horizon_frame,
            overall_metrics,
            horizon_name,
            reference_model=overall_winner_model,
        )
        subset = horizon_frame.loc[horizon_frame["origin_timestamp"] == selected_origin].copy()
        actual = subset.drop_duplicates("target_timestamp").sort_values("target_timestamp")
        regime_frame = actual[["target_timestamp", "target_regime"]].rename(
            columns={"target_timestamp": "timestamp", "target_regime": "regime"}
        )

        plot_models = _select_showcase_models(
            overall_metrics=overall_metrics,
            horizon_name=horizon_name,
            available_models=sorted(subset["model"].unique().tolist()),
            max_models=4,
        )
        if not plot_models:
            continue

        example_rows: list[dict[str, object]] = []
        for model_name in plot_models:
            model_frame = subset.loc[subset["model"] == model_name].sort_values("target_timestamp").copy()
            if model_frame.empty:
                continue
            metrics = evaluate_frame(model_frame)
            example_rows.append({"model": model_name, **metrics})

        if not example_rows:
            continue

        example_metrics = pd.DataFrame(example_rows).sort_values(["sMAPE", "MAE", "model"]).reset_index(drop=True)
        metrics_by_model = example_metrics.set_index("model")
        overall_metrics_by_model = (
            overall_metrics.loc[overall_metrics["horizon_name"] == horizon_name]
            .sort_values(["sMAPE", "MAE", "model"])
            .drop_duplicates(subset=["model"])
            .set_index("model")
        )
        ordered_models = [model_name for model_name in plot_models if model_name in metrics_by_model.index]
        winner_model = overall_winner_model if overall_winner_model in ordered_models else example_metrics.iloc[0]["model"]

        fig, axes = plt.subplots(2, 2, figsize=(16, 9.2), sharex=True, sharey=True)
        axes_flat = axes.flatten()
        ymin = min(subset["y_true"].min(), subset["y_pred"].min())
        ymax = max(subset["y_true"].max(), subset["y_pred"].max())
        padding = max((ymax - ymin) * 0.07, 50.0)

        for ax, model_name in zip(axes_flat, ordered_models):
            model_frame = subset.loc[subset["model"] == model_name].sort_values("target_timestamp").copy()
            model_color = MODEL_COLORS.get(model_name, "#333333")
            _shade_regimes(ax, regime_frame)
            ax.plot(
                actual["target_timestamp"],
                actual["y_true"],
                color="#111111",
                linewidth=2.1,
            )
            ax.plot(
                model_frame["target_timestamp"],
                model_frame["y_pred"],
                color=model_color,
                linewidth=2.0,
                linestyle=MODEL_LINESTYLES.get(model_name, "-"),
            )
            ax.fill_between(
                model_frame["target_timestamp"],
                model_frame["y_true"].to_numpy(dtype=float),
                model_frame["y_pred"].to_numpy(dtype=float),
                color=model_color,
                alpha=0.08,
            )
            metrics_row = metrics_by_model.loc[model_name]
            overall_row = overall_metrics_by_model.loc[model_name] if model_name in overall_metrics_by_model.index else None
            overall_mape = float(overall_row["MAPE"]) if overall_row is not None else float(metrics_row["MAPE"])
            overall_smape = float(overall_row["sMAPE"]) if overall_row is not None else float(metrics_row["sMAPE"])
            overall_mae = float(overall_row["MAE"]) if overall_row is not None else float(metrics_row["MAE"])
            title = f"{_model_label(model_name)} | overall sMAPE {overall_smape:.2f}%"
            ax.set_title(title, color=model_color, fontweight="bold" if model_name == winner_model else "normal")
            ax.text(
                0.02,
                0.04,
                (
                    "Overall period:\n"
                    f"sMAPE: {overall_smape:.2f}%\n"
                    f"MAPE: {overall_mape:.2f}%\n"
                    f"MAE: {overall_mae:.1f} MWh\n\n"
                    "Representative example window:\n"
                    f"sMAPE: {metrics_row['sMAPE']:.2f}%\n"
                    f"MAPE: {metrics_row['MAPE']:.2f}%"
                ),
                transform=ax.transAxes,
                ha="left",
                va="bottom",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
            )
            ax.set_ylim(ymin - padding, ymax + padding)
            _format_axis(ax)
            _format_horizon_time_axis(ax, horizon_name)

        for ax in axes_flat[len(ordered_models) :]:
            ax.axis("off")

        regime_name = subset["issue_regime"].iloc[0]
        fig.suptitle(
            f"Forecast vs factual data: {_horizon_label(horizon_name)} | issue-time regime: {_regime_label(regime_name)}",
            y=0.985,
            fontsize=14,
        )
        fig.text(
            0.5,
            0.95,
            "Black line = factual data. Colored line = forecast of the model named in the panel title. The panel title shows overall sMAPE; the box separates overall metrics from the representative example window.",
            ha="center",
            va="center",
            fontsize=9.6,
        )
        for row_axes in axes:
            row_axes[0].set_ylabel("Load, MWh")
        axes[1, 0].set_xlabel("Forecast timestamp")
        axes[1, 1].set_xlabel("Forecast timestamp")

        forecast_handles = _forecast_line_legend_handles() + _regime_patches()
        _place_figure_legend(
            fig,
            forecast_handles,
            [handle.get_label() for handle in forecast_handles],
            ncol=4,
            y=0.918,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.88))
        _save(fig, output_dir / "figures" / f"forecast_vs_actual_{_horizon_filename(horizon_name)}", dpi, formats)


def plot_interval_overview(
    interval_predictions: pd.DataFrame,
    overall_metrics: pd.DataFrame,
    interval_coverage: pd.DataFrame,
    output_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    horizons = [horizon for horizon in HORIZON_ORDER if horizon in interval_predictions["horizon_name"].unique()]
    if not horizons:
        return

    fig, axes = plt.subplots(len(horizons), 1, figsize=(15, 4.2 * len(horizons)), sharex=False)
    if len(horizons) == 1:
        axes = [axes]

    for ax, horizon_name in zip(axes, horizons):
        best_row = overall_metrics.loc[overall_metrics["horizon_name"] == horizon_name].sort_values(["sMAPE", "MAE"]).head(1)
        if best_row.empty:
            ax.axis("off")
            continue
        best_model = best_row["model"].iloc[0]
        horizon_frame = interval_predictions.loc[interval_predictions["horizon_name"] == horizon_name].copy()
        baseline_frame = horizon_frame.loc[horizon_frame["model"] == "SeasonalNaive"].copy()
        winner_frame = horizon_frame.loc[horizon_frame["model"] == best_model].copy()
        if winner_frame.empty:
            ax.axis("off")
            continue

        selected_origin = _select_representative_origin(
            horizon_frame,
            overall_metrics,
            horizon_name,
            reference_model=best_model,
        )
        winner_frame = winner_frame.loc[winner_frame["origin_timestamp"] == selected_origin].sort_values("target_timestamp")
        baseline_frame = baseline_frame.loc[baseline_frame["origin_timestamp"] == selected_origin].sort_values("target_timestamp")
        actual = winner_frame.drop_duplicates("target_timestamp").sort_values("target_timestamp")
        regime_frame = actual[["target_timestamp", "target_regime"]].rename(
            columns={"target_timestamp": "timestamp", "target_regime": "regime"}
        )

        model_color = MODEL_COLORS.get(best_model, "#333333")
        _shade_regimes(ax, regime_frame)
        ax.fill_between(
            winner_frame["target_timestamp"],
            winner_frame["lower_95"].to_numpy(dtype=float),
            winner_frame["upper_95"].to_numpy(dtype=float),
            color=model_color,
            alpha=0.12,
        )
        ax.fill_between(
            winner_frame["target_timestamp"],
            winner_frame["lower_80"].to_numpy(dtype=float),
            winner_frame["upper_80"].to_numpy(dtype=float),
            color=model_color,
            alpha=0.24,
        )
        ax.plot(actual["target_timestamp"], actual["y_true"], color="#111111", linewidth=2.0)
        ax.plot(
            winner_frame["target_timestamp"],
            winner_frame["y_pred"],
            color=model_color,
            linewidth=1.9,
        )
        if not baseline_frame.empty:
            ax.plot(
                baseline_frame["target_timestamp"],
                baseline_frame["y_pred"],
                color=MODEL_COLORS.get("SeasonalNaive", "#777777"),
                linewidth=1.4,
                linestyle="--",
            )

        coverage_95 = interval_coverage.loc[
            (interval_coverage["horizon_name"] == horizon_name)
            & (interval_coverage["model"] == best_model)
            & (interval_coverage["nominal_coverage_label"] == "95%"),
            "empirical_coverage",
        ]
        coverage_80 = interval_coverage.loc[
            (interval_coverage["horizon_name"] == horizon_name)
            & (interval_coverage["model"] == best_model)
            & (interval_coverage["nominal_coverage_label"] == "80%"),
            "empirical_coverage",
        ]
        caption = []
        if not coverage_80.empty:
            caption.append(f"80% interval cover: {coverage_80.iloc[0] * 100:.1f}%")
        if not coverage_95.empty:
            caption.append(f"95% interval cover: {coverage_95.iloc[0] * 100:.1f}%")
        caption_text = " | ".join(caption)
        overall_smape = float(best_row.iloc[0]["sMAPE"])
        overall_mape = float(best_row.iloc[0]["MAPE"])
        overall_mae = float(best_row.iloc[0]["MAE"])

        ax.set_title(
            f"{_horizon_label(horizon_name)} | best model: {_model_label(best_model)} | overall sMAPE {overall_smape:.2f}%",
            color=model_color,
        )
        summary_lines = [
            f"Overall MAPE: {overall_mape:.2f}%",
            f"Overall MAE: {overall_mae:.1f} MWh",
        ]
        if caption_text:
            summary_lines.append(caption_text)
        if summary_lines:
            ax.text(
                0.01,
                0.96,
                "\n".join(summary_lines),
                transform=ax.transAxes,
                ha="left",
                va="top",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
            )
        ax.set_ylabel("Load, MWh")
        _format_axis(ax)
        _format_horizon_time_axis(ax, horizon_name)

    axes[-1].set_xlabel("Forecast timestamp")
    fig.suptitle("Forecast intervals for the best model on each horizon", y=0.99, fontsize=15)
    fig.text(
        0.5,
        0.955,
        "Black line = factual data. Colored line = best-model forecast on a representative window. The title and the box report overall metrics and empirical interval coverage.",
        ha="center",
        va="center",
        fontsize=9.5,
    )
    interval_handles = _interval_legend_handles()
    _place_figure_legend(
        fig,
        interval_handles,
        [handle.get_label() for handle in interval_handles],
        ncol=3,
        y=0.923,
    )
    _place_figure_legend(
        fig,
        _regime_patches(),
        [handle.get_label() for handle in _regime_patches()],
        ncol=3,
        y=0.892,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.86))
    _save(fig, output_dir / "figures" / "forecast_intervals_overview", dpi, formats)


def plot_adaptive_gain_map(
    adaptive_gain_issue: pd.DataFrame,
    adaptive_gain_target: pd.DataFrame,
    output_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
) -> None:
    if adaptive_gain_issue.empty and adaptive_gain_target.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.8), squeeze=False)
    value_frames = [frame["sMAPE_gain_pct"] for frame in [adaptive_gain_issue, adaptive_gain_target] if not frame.empty]
    if value_frames:
        global_min = min(float(series.min()) for series in value_frames)
        global_max = max(float(series.max()) for series in value_frames)
        color_limit = max(abs(global_min), abs(global_max), 1.0)
    else:
        color_limit = 1.0
    panels = [
        (axes[0, 0], adaptive_gain_issue, "issue_regime", "By issue-time regime"),
        (axes[0, 1], adaptive_gain_target, "target_regime", "By target regime"),
    ]

    for ax, frame, regime_col, title in panels:
        if frame.empty:
            ax.axis("off")
            continue
        horizons = [horizon for horizon in HORIZON_ORDER if horizon in frame["horizon_name"].unique()]
        regimes = ["stable", "transition", "peak"]
        value_grid = np.full((len(horizons), len(regimes)), np.nan, dtype=float)
        annotations = np.full((len(horizons), len(regimes)), "", dtype=object)
        missing_mask = np.zeros((len(horizons), len(regimes)), dtype=bool)

        for row_idx, horizon_name in enumerate(horizons):
            for col_idx, regime_name in enumerate(regimes):
                match = frame.loc[(frame["horizon_name"] == horizon_name) & (frame[regime_col] == regime_name)]
                if match.empty:
                    missing_mask[row_idx, col_idx] = True
                    annotations[row_idx, col_idx] = "N/A\nno observations"
                    continue
                row = match.iloc[0]
                value_grid[row_idx, col_idx] = float(row["sMAPE_gain_pct"])
                annotations[row_idx, col_idx] = (
                    f"{row['sMAPE_gain_pct']:+.1f}%\n"
                    f"{_short_model_label(row['adaptive_model'])}\nvs {_short_model_label(row['best_base_model'])}"
                )

        sns.heatmap(
            value_grid,
            cmap=sns.diverging_palette(15, 140, s=95, l=45, as_cmap=True),
            center=0.0,
            vmin=-color_limit,
            vmax=color_limit,
            linewidths=0.35,
            linecolor="#f0f0f0",
            annot=annotations,
            fmt="",
            annot_kws={"fontsize": 8.5},
            cbar_kws={"label": "sMAPE gain, %"},
            xticklabels=[_regime_label(regime_name) for regime_name in regimes],
            yticklabels=[_horizon_label(horizon_name) for horizon_name in horizons],
            ax=ax,
        )
        for row_idx in range(len(horizons)):
            for col_idx in range(len(regimes)):
                if not missing_mask[row_idx, col_idx]:
                    continue
                ax.add_patch(
                    plt.Rectangle(
                        (col_idx, row_idx),
                        1,
                        1,
                        facecolor="#f2f2f2",
                        edgecolor="#f0f0f0",
                        linewidth=0.35,
                        zorder=2,
                    )
                )
                ax.text(
                    col_idx + 0.5,
                    row_idx + 0.5,
                    annotations[row_idx, col_idx],
                    ha="center",
                    va="center",
                    fontsize=8.5,
                    color="#666666",
                    zorder=3,
                )
        ax.set_title(title)
        ax.set_xlabel("Regime")
        ax.set_ylabel("Forecast horizon")

    fig.suptitle("Where adaptive selection wins against a single model", y=0.995, fontsize=15)
    fig.tight_layout(rect=(0, 0.0, 1, 0.95))
    _save(fig, output_dir / "figures" / "adaptive_gain_by_regime", dpi, formats)


def plot_feature_importance(
    consensus_importance: pd.DataFrame,
    per_model_importance: pd.DataFrame,
    output_dir: Path,
    dpi: int,
    formats: tuple[str, ...],
    top_n: int = 18,
) -> None:
    if consensus_importance.empty:
        return

    top_features = consensus_importance.head(top_n).copy()
    ordered_labels = top_features["feature_label"].tolist()[::-1]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, max(6.5, top_n * 0.32)), gridspec_kw={"width_ratios": [1.0, 1.05]})

    axes[0].barh(
        top_features["feature_label"][::-1],
        top_features["mean_normalized_importance"][::-1],
        color="#6F8194",
        alpha=0.9,
    )
    axes[0].set_title("Most influential forecasting features")
    axes[0].set_xlabel("Mean normalized importance, %")
    axes[0].set_ylabel("")
    _format_axis(axes[0], x_grid=True)

    if not per_model_importance.empty:
        heatmap_frame = per_model_importance.loc[per_model_importance["feature"].isin(top_features["feature"])].copy()
        pivot = heatmap_frame.pivot_table(index="feature_label", columns="model", values="normalized_importance").fillna(0.0)
        pivot = pivot.reindex(ordered_labels)
        ordered_models = [model_name for model_name in ["XGBoost", "LightGBM", "CatBoost"] if model_name in pivot.columns]
        pivot = pivot[ordered_models]
        pivot.columns = [_model_label(model_name) for model_name in pivot.columns]
        sns.heatmap(
            pivot,
            cmap="Greys_r",
            linewidths=0.25,
            linecolor="#f0f0f0",
            annot=True,
            fmt=".1f",
            cbar_kws={"label": "Normalized importance, %"},
            ax=axes[1],
        )
        axes[1].set_title("Importance by tree model")
        axes[1].set_xlabel("")
        axes[1].set_ylabel("")
    else:
        axes[1].axis("off")

    fig.tight_layout()
    _save(fig, output_dir / "figures" / "feature_importance_ranking", dpi, formats)
