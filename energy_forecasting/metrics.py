from __future__ import annotations

import numpy as np
import pandas as pd


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def medae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.median(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    denom = np.maximum(np.abs(y_true), eps)
    return float(np.mean(np.abs((y_true - y_pred) / denom)) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    denom = np.maximum(np.abs(y_true) + np.abs(y_pred), eps)
    return float(np.mean(2.0 * np.abs(y_true - y_pred) / denom) * 100)


def bias(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(y_pred - y_true))


def p95ae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.quantile(np.abs(y_true - y_pred), 0.95))


def evaluate_frame(frame: pd.DataFrame) -> dict[str, float]:
    y_true = frame["y_true"].to_numpy(dtype=float)
    y_pred = frame["y_pred"].to_numpy(dtype=float)
    return {
        "n_points": float(len(frame)),
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MedAE": medae(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "sMAPE": smape(y_true, y_pred),
        "Bias": bias(y_true, y_pred),
        "P95AE": p95ae(y_true, y_pred),
    }


def summarize_predictions(
    predictions: pd.DataFrame,
    group_cols: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, frame in predictions.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        metrics_row = {column: value for column, value in zip(group_cols, keys)}
        metrics_row.update(evaluate_frame(frame))
        rows.append(metrics_row)

    result = pd.DataFrame(rows)
    sort_cols = [column for column in group_cols if column in result.columns]
    return result.sort_values(sort_cols).reset_index(drop=True)


def best_model_table(
    validation_metrics: pd.DataFrame,
    group_cols: list[str],
    metric_name: str = "MAE",
) -> pd.DataFrame:
    idx = validation_metrics.groupby(group_cols)[metric_name].idxmin()
    best = validation_metrics.loc[idx].copy()
    return best.reset_index(drop=True)
