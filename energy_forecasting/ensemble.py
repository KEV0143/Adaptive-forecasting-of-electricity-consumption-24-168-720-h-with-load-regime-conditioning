from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis_tables import add_lead_buckets
from .metrics import best_model_table, summarize_predictions


PREDICTION_KEY_COLS = [
    "split",
    "horizon_name",
    "horizon_hours",
    "origin_timestamp",
    "issue_time",
    "lead_hours",
    "target_timestamp",
    "issue_regime",
    "target_regime",
    "y_true",
]


def validate_prediction_panel(frame: pd.DataFrame) -> None:
    """Reject partial panels instead of silently summing incomplete ensembles."""
    if frame.empty:
        raise ValueError("No base predictions available for ensemble construction.")
    required = PREDICTION_KEY_COLS + ["model", "y_pred"]
    if frame[required].isna().any().any() or not np.isfinite(frame[["y_true", "y_pred"]]).all().all():
        raise ValueError("Prediction panel contains missing or non-finite values.")
    keys = ["horizon_name", "origin_timestamp", "lead_hours"]
    if frame.duplicated(keys + ["model"]).any():
        raise ValueError("Duplicate model prediction for the same origin and lead.")
    for _, horizon in frame.groupby("horizon_name"):
        expected = horizon["model"].nunique()
        if not horizon.groupby(keys)["model"].nunique().eq(expected).all():
            raise ValueError("Base models do not cover the same forecast events.")
        for column in ["y_true", "issue_regime", "target_regime", "target_timestamp"]:
            if not horizon.groupby(keys)[column].nunique().eq(1).all():
                raise ValueError(f"Inconsistent {column} across base models.")


def inverse_error_weights(values: pd.Series, epsilon: float = 1e-6) -> np.ndarray:
    if epsilon <= 0 or not np.isfinite(epsilon):
        raise ValueError("epsilon must be finite and positive.")
    errors = values.to_numpy(dtype=float)
    if not np.isfinite(errors).all() or (errors < 0).any():
        raise ValueError("Errors must be finite and nonnegative.")
    inverse = 1.0 / (errors + epsilon)
    return inverse / inverse.sum()


def _aggregate_predictions(frame: pd.DataFrame, model_name: str) -> pd.DataFrame:
    if not np.isfinite(frame["weighted_prediction"]).all():
        raise ValueError("Unresolved ensemble weights.")
    if not np.allclose(frame.groupby(PREDICTION_KEY_COLS)["weight"].sum(), 1.0):
        raise ValueError("Ensemble weights do not sum to one for every forecast event.")
    grouped = (
        frame.groupby(PREDICTION_KEY_COLS, as_index=False)
        .agg(y_pred=("weighted_prediction", "sum"))
        .assign(model=model_name)
    )
    return grouped


def _with_lead_segment(predictions: pd.DataFrame) -> pd.DataFrame:
    frame = add_lead_buckets(predictions)
    frame["lead_segment"] = np.where(
        frame["horizon_name"] == "24h",
        "hours_" + (((frame["lead_hours"] - 1) // 6) * 6 + 1).astype(int).astype(str),
        np.where(
            frame["horizon_name"] == "7d",
            "day_" + frame["lead_day"].astype(int).astype(str),
            "week_" + frame["lead_week"].astype(int).astype(str),
        ),
    )
    return frame


def build_mean_ensemble(predictions: pd.DataFrame) -> pd.DataFrame:
    validate_prediction_panel(predictions)
    grouped = (
        predictions.groupby(PREDICTION_KEY_COLS, as_index=False)
        .agg(y_pred=("y_pred", "mean"))
        .assign(model="MeanEnsemble")
    )
    return grouped


def build_weighted_ensemble(
    validation_predictions: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_metrics = summarize_predictions(validation_predictions, ["horizon_name", "model"])
    validation_metrics["weight"] = validation_metrics.groupby("horizon_name")["MAE"].transform(
        inverse_error_weights
    )

    weighted = predictions.merge(
        validation_metrics[["horizon_name", "model", "weight"]],
        on=["horizon_name", "model"],
        how="left",
    )
    weighted["weighted_prediction"] = weighted["y_pred"] * weighted["weight"]
    ensemble = _aggregate_predictions(weighted, "WeightedEnsemble")
    return ensemble, validation_metrics[["horizon_name", "model", "weight", "MAE", "sMAPE"]].copy()


def build_adaptive_weighted_ensemble(
    validation_predictions: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_metrics = summarize_predictions(validation_predictions, ["horizon_name", "issue_regime", "model"])
    validation_metrics["weight"] = validation_metrics.groupby(["horizon_name", "issue_regime"])["MAE"].transform(
        inverse_error_weights
    )
    fallback_metrics = summarize_predictions(validation_predictions, ["horizon_name", "model"])
    fallback_metrics["fallback_weight"] = fallback_metrics.groupby("horizon_name")["MAE"].transform(
        inverse_error_weights
    )

    weighted = predictions.merge(
        validation_metrics[["horizon_name", "issue_regime", "model", "weight"]],
        on=["horizon_name", "issue_regime", "model"],
        how="left",
    )
    weighted = weighted.merge(
        fallback_metrics[["horizon_name", "model", "fallback_weight"]],
        on=["horizon_name", "model"],
        how="left",
    )
    weighted["weight"] = weighted["weight"].fillna(weighted["fallback_weight"])
    weighted["weighted_prediction"] = weighted["y_pred"] * weighted["weight"]
    ensemble = _aggregate_predictions(weighted, "AdaptiveRegimeWeighted")
    artifact = validation_metrics[["horizon_name", "issue_regime", "model", "weight", "MAE", "sMAPE"]].copy()
    fallback_artifact = fallback_metrics[["horizon_name", "model", "fallback_weight", "MAE", "sMAPE"]].rename(
        columns={"fallback_weight": "weight"}
    )
    fallback_artifact["issue_regime"] = "__fallback__"
    artifact = pd.concat([artifact, fallback_artifact], ignore_index=True)
    return ensemble, artifact


def build_adaptive_best_ensemble(
    validation_predictions: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_metrics = summarize_predictions(validation_predictions, ["horizon_name", "issue_regime", "model"])
    best = best_model_table(validation_metrics, ["horizon_name", "issue_regime"], metric_name="MAE").rename(
        columns={"model": "selected_model"}
    )
    fallback_best = best_model_table(
        summarize_predictions(validation_predictions, ["horizon_name", "model"]),
        ["horizon_name"],
        metric_name="MAE",
    ).rename(columns={"model": "fallback_model"})
    selected = predictions.merge(
        best[["horizon_name", "issue_regime", "selected_model"]],
        on=["horizon_name", "issue_regime"],
        how="left",
    )
    selected = selected.merge(
        fallback_best[["horizon_name", "fallback_model"]],
        on=["horizon_name"],
        how="left",
    )
    selected["selected_model"] = selected["selected_model"].fillna(selected["fallback_model"])
    selected = selected.loc[selected["model"] == selected["selected_model"]].copy()
    selected["model"] = "AdaptiveRegimeBest"
    artifact = best.copy()
    fallback_artifact = fallback_best.rename(columns={"fallback_model": "selected_model"})
    fallback_artifact["issue_regime"] = "__fallback__"
    artifact = pd.concat([artifact, fallback_artifact], ignore_index=True)
    return selected[PREDICTION_KEY_COLS + ["model", "y_pred"]], artifact


def build_adaptive_lead_regime_weighted_ensemble(
    validation_predictions: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_frame = _with_lead_segment(validation_predictions)
    prediction_frame = _with_lead_segment(predictions)

    lead_metrics = summarize_predictions(
        validation_frame,
        ["horizon_name", "issue_regime", "lead_segment", "model"],
    )
    lead_metrics["weight"] = lead_metrics.groupby(["horizon_name", "issue_regime", "lead_segment"])["MAE"].transform(
        inverse_error_weights
    )

    regime_metrics = summarize_predictions(validation_frame, ["horizon_name", "issue_regime", "model"])
    regime_metrics["regime_weight"] = regime_metrics.groupby(["horizon_name", "issue_regime"])["MAE"].transform(
        inverse_error_weights
    )

    fallback_metrics = summarize_predictions(validation_frame, ["horizon_name", "model"])
    fallback_metrics["fallback_weight"] = fallback_metrics.groupby("horizon_name")["MAE"].transform(
        inverse_error_weights
    )

    weighted = prediction_frame.merge(
        lead_metrics[["horizon_name", "issue_regime", "lead_segment", "model", "weight"]],
        on=["horizon_name", "issue_regime", "lead_segment", "model"],
        how="left",
    )
    weighted = weighted.merge(
        regime_metrics[["horizon_name", "issue_regime", "model", "regime_weight"]],
        on=["horizon_name", "issue_regime", "model"],
        how="left",
    )
    weighted = weighted.merge(
        fallback_metrics[["horizon_name", "model", "fallback_weight"]],
        on=["horizon_name", "model"],
        how="left",
    )
    weighted["weight"] = weighted["weight"].fillna(weighted["regime_weight"]).fillna(weighted["fallback_weight"])
    weighted["weighted_prediction"] = weighted["y_pred"] * weighted["weight"]
    ensemble = _aggregate_predictions(weighted, "AdaptiveLeadRegimeWeighted")

    artifact = lead_metrics[["horizon_name", "issue_regime", "lead_segment", "model", "weight", "MAE", "sMAPE"]].copy()
    regime_artifact = regime_metrics[["horizon_name", "issue_regime", "model", "regime_weight", "MAE", "sMAPE"]].rename(
        columns={"regime_weight": "weight"}
    )
    regime_artifact["lead_segment"] = "__fallback_regime__"
    fallback_artifact = fallback_metrics[["horizon_name", "model", "fallback_weight", "MAE", "sMAPE"]].rename(
        columns={"fallback_weight": "weight"}
    )
    fallback_artifact["issue_regime"] = "__fallback__"
    fallback_artifact["lead_segment"] = "__fallback__"
    artifact = pd.concat([artifact, regime_artifact, fallback_artifact], ignore_index=True)
    return ensemble, artifact


def build_adaptive_lead_regime_best_ensemble(
    validation_predictions: pd.DataFrame,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validation_frame = _with_lead_segment(validation_predictions)
    prediction_frame = _with_lead_segment(predictions)

    lead_metrics = summarize_predictions(
        validation_frame,
        ["horizon_name", "issue_regime", "lead_segment", "model"],
    )
    lead_best = best_model_table(
        lead_metrics,
        ["horizon_name", "issue_regime", "lead_segment"],
        metric_name="MAE",
    ).rename(columns={"model": "selected_model"})

    regime_best = best_model_table(
        summarize_predictions(validation_frame, ["horizon_name", "issue_regime", "model"]),
        ["horizon_name", "issue_regime"],
        metric_name="MAE",
    ).rename(columns={"model": "regime_model"})

    fallback_best = best_model_table(
        summarize_predictions(validation_frame, ["horizon_name", "model"]),
        ["horizon_name"],
        metric_name="MAE",
    ).rename(columns={"model": "fallback_model"})

    selected = prediction_frame.merge(
        lead_best[["horizon_name", "issue_regime", "lead_segment", "selected_model"]],
        on=["horizon_name", "issue_regime", "lead_segment"],
        how="left",
    )
    selected = selected.merge(
        regime_best[["horizon_name", "issue_regime", "regime_model"]],
        on=["horizon_name", "issue_regime"],
        how="left",
    )
    selected = selected.merge(
        fallback_best[["horizon_name", "fallback_model"]],
        on=["horizon_name"],
        how="left",
    )
    selected["selected_model"] = (
        selected["selected_model"].fillna(selected["regime_model"]).fillna(selected["fallback_model"])
    )
    selected = selected.loc[selected["model"] == selected["selected_model"]].copy()
    selected["model"] = "AdaptiveLeadRegimeBest"

    artifact = lead_best.copy()
    regime_artifact = regime_best.rename(columns={"regime_model": "selected_model"})
    regime_artifact["lead_segment"] = "__fallback_regime__"
    fallback_artifact = fallback_best.rename(columns={"fallback_model": "selected_model"})
    fallback_artifact["issue_regime"] = "__fallback__"
    fallback_artifact["lead_segment"] = "__fallback__"
    artifact = pd.concat([artifact, regime_artifact, fallback_artifact], ignore_index=True)
    return selected[PREDICTION_KEY_COLS + ["model", "y_pred"]], artifact


def build_all_ensembles(
    validation_predictions: pd.DataFrame,
    test_predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    validate_prediction_panel(validation_predictions)
    validate_prediction_panel(test_predictions)
    if set(validation_predictions["model"]) != set(test_predictions["model"]):
        raise ValueError("Validation and test panels use different base models.")
    mean_ensemble = build_mean_ensemble(test_predictions)
    weighted_ensemble, weighted_map = build_weighted_ensemble(validation_predictions, test_predictions)
    adaptive_weighted_ensemble, adaptive_weighted_map = build_adaptive_weighted_ensemble(
        validation_predictions, test_predictions
    )
    adaptive_best_ensemble, adaptive_best_map = build_adaptive_best_ensemble(validation_predictions, test_predictions)
    adaptive_lead_weighted, adaptive_lead_weighted_map = build_adaptive_lead_regime_weighted_ensemble(
        validation_predictions, test_predictions
    )
    adaptive_lead_best, adaptive_lead_best_map = build_adaptive_lead_regime_best_ensemble(
        validation_predictions, test_predictions
    )

    ensemble_predictions = pd.concat(
        [
            mean_ensemble,
            weighted_ensemble,
            adaptive_weighted_ensemble,
            adaptive_best_ensemble,
            adaptive_lead_weighted,
            adaptive_lead_best,
        ],
        ignore_index=True,
    )
    artifacts = {
        "weighted_map": weighted_map,
        "adaptive_weighted_map": adaptive_weighted_map,
        "adaptive_best_map": adaptive_best_map,
        "adaptive_lead_weighted_map": adaptive_lead_weighted_map,
        "adaptive_lead_best_map": adaptive_lead_best_map,
    }
    return ensemble_predictions, artifacts
