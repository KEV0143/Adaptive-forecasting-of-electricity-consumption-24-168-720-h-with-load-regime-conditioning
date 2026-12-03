from __future__ import annotations

import pandas as pd

from .config import BASE_MODEL_ORDER, ENSEMBLE_ORDER
from .metrics import summarize_predictions


def add_lead_buckets(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = predictions.copy()
    frame["lead_day"] = ((frame["lead_hours"] - 1) // 24) + 1
    frame["lead_week"] = ((frame["lead_hours"] - 1) // (24 * 7)) + 1
    frame["abs_error"] = (frame["y_true"] - frame["y_pred"]).abs()
    frame["signed_error"] = frame["y_pred"] - frame["y_true"]
    return frame


def summarize_by_lead_hour(predictions: pd.DataFrame) -> pd.DataFrame:
    return summarize_predictions(predictions, ["horizon_name", "model", "lead_hours"])


def summarize_by_lead_day(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = add_lead_buckets(predictions)
    return summarize_predictions(frame, ["horizon_name", "model", "lead_day"])


def summarize_by_lead_day_and_regime(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = add_lead_buckets(predictions)
    return summarize_predictions(frame, ["horizon_name", "issue_regime", "model", "lead_day"])


def summarize_regime_share(segmented_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    overall = (
        segmented_df["regime"]
        .value_counts(normalize=True)
        .rename_axis("regime")
        .reset_index(name="share")
        .sort_values("regime")
        .reset_index(drop=True)
    )

    yearly = segmented_df.copy()
    yearly["year"] = yearly["timestamp"].dt.year
    yearly = (
        yearly.groupby(["year", "regime"], as_index=False)
        .size()
        .rename(columns={"size": "n_points"})
    )
    yearly["share"] = yearly.groupby("year")["n_points"].transform(lambda values: values / values.sum())
    return overall, yearly


def compute_relative_gain(
    metrics_df: pd.DataFrame,
    baseline_model: str = "SeasonalNaive",
    metric_name: str = "sMAPE",
) -> pd.DataFrame:
    baseline = (
        metrics_df.loc[metrics_df["model"] == baseline_model, ["horizon_name", metric_name]]
        .rename(columns={metric_name: f"{metric_name}_baseline"})
        .copy()
    )
    frame = metrics_df.merge(baseline, on="horizon_name", how="left")
    frame[f"{metric_name}_gain_pct"] = (
        (frame[f"{metric_name}_baseline"] - frame[metric_name]) / frame[f"{metric_name}_baseline"] * 100.0
    )
    return frame


def compute_model_ranks(metrics_df: pd.DataFrame, metric_name: str = "sMAPE") -> pd.DataFrame:
    frame = metrics_df.copy()
    frame["rank"] = frame.groupby("horizon_name")[metric_name].rank(method="dense")
    return frame.sort_values(["horizon_name", "rank", "model"]).reset_index(drop=True)


def select_presentation_models(
    metrics_df: pd.DataFrame,
    baseline_model: str = "SeasonalNaive",
    max_models: int = 5,
) -> list[str]:
    if metrics_df.empty:
        return []

    ranked = compute_model_ranks(metrics_df, metric_name="sMAPE")
    average_rank = (
        ranked.groupby("model", as_index=False)
        .agg(mean_rank=("rank", "mean"), mean_smape=("sMAPE", "mean"))
        .sort_values(["mean_rank", "mean_smape", "model"])
        .reset_index(drop=True)
    )

    selected: list[str] = []
    if baseline_model in average_rank["model"].values:
        selected.append(baseline_model)

    best_overall = average_rank.loc[average_rank["model"] != baseline_model, "model"]
    if not best_overall.empty:
        selected.append(best_overall.iloc[0])

    best_ensemble = average_rank.loc[average_rank["model"].isin(ENSEMBLE_ORDER), "model"]
    if not best_ensemble.empty and best_ensemble.iloc[0] not in selected:
        selected.append(best_ensemble.iloc[0])

    base_candidates = average_rank.loc[
        average_rank["model"].isin(["ETS", "XGBoost", "LightGBM", "CatBoost", "TorchMLP"]),
        "model",
    ]
    for model_name in base_candidates.tolist():
        if model_name not in selected:
            selected.append(model_name)
        if len(selected) >= max_models:
            return selected[:max_models]

    for model_name in average_rank["model"].tolist():
        if model_name not in selected:
            selected.append(model_name)
        if len(selected) >= max_models:
            break

    return selected[:max_models]


def summarize_best_models(
    metrics_df: pd.DataFrame,
    group_cols: list[str],
    metric_name: str = "sMAPE",
) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame(columns=group_cols + ["model", metric_name])

    idx = metrics_df.groupby(group_cols)[metric_name].idxmin()
    return metrics_df.loc[idx].sort_values(group_cols).reset_index(drop=True)


def build_key_results_table(
    metrics_df: pd.DataFrame,
    gain_df: pd.DataFrame,
    metric_name: str = "sMAPE",
) -> pd.DataFrame:
    best_overall = summarize_best_models(metrics_df, ["horizon_name"], metric_name=metric_name)
    key = best_overall.merge(
        gain_df[["horizon_name", "model", f"{metric_name}_gain_pct"]],
        on=["horizon_name", "model"],
        how="left",
    )
    return key.sort_values("horizon_name").reset_index(drop=True)


def compute_adaptive_gain_vs_best_base(
    metrics_df: pd.DataFrame,
    group_cols: list[str],
    metric_name: str = "sMAPE",
) -> pd.DataFrame:
    if metrics_df.empty:
        return pd.DataFrame(
            columns=group_cols
            + [
                "adaptive_model",
                f"adaptive_{metric_name}",
                "best_base_model",
                f"best_base_{metric_name}",
                f"{metric_name}_gain_pct",
                f"{metric_name}_gain_abs",
            ]
        )

    adaptive_candidates = [
        "AdaptiveRegimeWeighted",
        "AdaptiveRegimeBest",
        "AdaptiveLeadRegimeWeighted",
        "AdaptiveLeadRegimeBest",
    ]
    base_candidates = [model_name for model_name in BASE_MODEL_ORDER if model_name in metrics_df["model"].unique()]

    adaptive_metrics = metrics_df.loc[metrics_df["model"].isin(adaptive_candidates)].copy()
    base_metrics = metrics_df.loc[metrics_df["model"].isin(base_candidates)].copy()
    if adaptive_metrics.empty or base_metrics.empty:
        return pd.DataFrame()

    adaptive_best = summarize_best_models(adaptive_metrics, group_cols, metric_name=metric_name).rename(
        columns={"model": "adaptive_model", metric_name: f"adaptive_{metric_name}"}
    )
    adaptive_best = adaptive_best[group_cols + ["adaptive_model", f"adaptive_{metric_name}"]]

    base_best = summarize_best_models(base_metrics, group_cols, metric_name=metric_name).rename(
        columns={"model": "best_base_model", metric_name: f"best_base_{metric_name}"}
    )
    base_best = base_best[group_cols + ["best_base_model", f"best_base_{metric_name}"]]

    comparison = adaptive_best.merge(base_best, on=group_cols, how="inner")
    comparison[f"{metric_name}_gain_abs"] = (
        comparison[f"best_base_{metric_name}"] - comparison[f"adaptive_{metric_name}"]
    )
    comparison[f"{metric_name}_gain_pct"] = (
        comparison[f"{metric_name}_gain_abs"] / comparison[f"best_base_{metric_name}"] * 100.0
    )
    return comparison.sort_values(group_cols).reset_index(drop=True)
