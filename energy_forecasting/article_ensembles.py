"""Comparable ensemble variants for the point-forecast article."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.optimize import linprog

from .ensemble import (
    _aggregate_predictions,
    inverse_error_weights,
    validate_prediction_panel,
)
from .metrics import summarize_predictions


def contextual_ensemble(
    validation: pd.DataFrame, predictions: pd.DataFrame, context: list[str], name: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    validate_prediction_panel(validation)
    validate_prediction_panel(predictions)
    if set(validation.model) != set(predictions.model):
        raise ValueError("Validation and evaluation must use the same base models.")
    metrics = summarize_predictions(validation, context + ["model"])
    metrics["weight"] = metrics.groupby(context)["MAE"].transform(inverse_error_weights)
    counts = (
        validation.groupby(context + ["model"])["origin_timestamp"]
        .nunique()
        .reset_index(name="n_origins")
    )
    metrics = metrics.merge(counts, on=context + ["model"], validate="one_to_one")
    pooled = summarize_predictions(validation, ["horizon_name", "model"])
    pooled["fallback_weight"] = pooled.groupby("horizon_name")["MAE"].transform(
        inverse_error_weights
    )
    frame = predictions.merge(
        metrics[context + ["model", "weight"]],
        on=context + ["model"],
        how="left",
        validate="many_to_one",
    )
    frame = frame.merge(
        pooled[["horizon_name", "model", "fallback_weight"]],
        on=["horizon_name", "model"],
        how="left",
        validate="many_to_one",
    )
    frame["weight"] = frame["weight"].fillna(frame["fallback_weight"])
    frame["weighted_prediction"] = frame["weight"] * frame["y_pred"]
    return _aggregate_predictions(frame, name), metrics


def static_mae_ensemble(
    validation: pd.DataFrame, predictions: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a convex static combination by an exact L1 linear programme."""
    validate_prediction_panel(validation)
    validate_prediction_panel(predictions)
    maps = []
    for horizon, frame in validation.groupby("horizon_name"):
        keys = ["origin_timestamp", "lead_hours"]
        pivot = frame.pivot(index=keys, columns="model", values="y_pred")
        truth = frame.groupby(keys)["y_true"].first().reindex(pivot.index).to_numpy()
        errors = pivot.to_numpy() - truth[:, None]
        n, m = errors.shape
        eye = sparse.eye(n, format="csr")
        A = sparse.vstack(
            [
                sparse.hstack([sparse.csr_matrix(errors), -eye]),
                sparse.hstack([sparse.csr_matrix(-errors), -eye]),
            ],
            format="csr",
        )
        objective = np.r_[np.zeros(m), np.ones(n) / n]
        equality = sparse.csr_matrix(
            (np.ones(m), (np.zeros(m), np.arange(m))), shape=(1, m + n)
        )
        result = linprog(
            objective,
            A_ub=A,
            b_ub=np.zeros(2 * n),
            A_eq=equality,
            b_eq=[1.0],
            bounds=(0, None),
            method="highs",
            options={"time_limit": 180},
        )
        if not result.success:
            raise RuntimeError(
                f"Static MAE optimization failed for {horizon}: {result.message}"
            )
        weights = result.x[:m]
        maps.append(
            pd.DataFrame(
                {
                    "horizon_name": horizon,
                    "model": pivot.columns,
                    "weight": weights,
                    "validation_MAE": result.fun,
                }
            )
        )
    artifact = pd.concat(maps, ignore_index=True)
    frame = predictions.merge(
        artifact[["horizon_name", "model", "weight"]],
        on=["horizon_name", "model"],
        validate="many_to_one",
    )
    frame["weighted_prediction"] = frame["weight"] * frame["y_pred"]
    return _aggregate_predictions(frame, "StaticMAEEnsemble"), artifact


def build_article_ensembles(validation: pd.DataFrame, predictions: pd.DataFrame):
    from .ensemble import build_mean_ensemble

    frames = [build_mean_ensemble(predictions)]
    artifacts = {}
    variants = [
        ("WeightedEnsemble", ["horizon_name"]),
        ("LeadWeightedEnsemble", ["horizon_name", "lead_hours"]),
        ("AdaptiveRegimeWeighted", ["horizon_name", "issue_regime"]),
        ("AdaptiveLeadRegimeWeighted", ["horizon_name", "lead_hours", "issue_regime"]),
    ]
    for name, context in variants:
        frame, artifact = contextual_ensemble(validation, predictions, context, name)
        frames.append(frame)
        artifacts[name] = artifact
    frame, artifact = static_mae_ensemble(validation, predictions)
    frames.append(frame)
    artifacts["StaticMAEEnsemble"] = artifact
    return pd.concat(frames, ignore_index=True), artifacts
