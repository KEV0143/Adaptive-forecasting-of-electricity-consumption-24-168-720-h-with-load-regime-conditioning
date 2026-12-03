from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from .base import BaseForecastModel


class ETSModel(BaseForecastModel):
    def __init__(
        self,
        seasonal_period: int = 168,
        history_window_hours: int = 24 * 42,
    ) -> None:
        self.name = "ETS"
        self.seasonal_period = seasonal_period
        self.history_window_hours = history_window_hours

    def fit(self, train_frame: pd.DataFrame, feature_columns: list[str]) -> "ETSModel":
        return self

    def forecast(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> np.ndarray:
        history = history_df["load"].astype(float)
        if len(history) < max(self.seasonal_period * 2, 24 * 14):
            return self._seasonal_naive(history.to_numpy(dtype=float), len(future_df))

        series = history.iloc[-self.history_window_hours :].to_numpy(dtype=float)
        floor = max(float(np.quantile(series, 0.01) * 0.8), 0.0)
        cap = float(np.quantile(series, 0.99) * 1.2)

        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                fitted = ExponentialSmoothing(
                    series,
                    trend="add",
                    damped_trend=True,
                    seasonal="add",
                    seasonal_periods=self.seasonal_period,
                    initialization_method="estimated",
                ).fit(optimized=True, use_brute=False)
            forecast = np.asarray(fitted.forecast(len(future_df)), dtype=float)
        except Exception:
            forecast = self._seasonal_naive(series, len(future_df))

        return np.clip(forecast, floor, cap)

    def _seasonal_naive(self, history: np.ndarray, horizon: int) -> np.ndarray:
        values = history.tolist()
        predictions: list[float] = []
        for _ in range(horizon):
            if len(values) >= self.seasonal_period:
                pred = float(values[-self.seasonal_period])
            elif len(values) >= 24:
                pred = float(values[-24])
            else:
                pred = float(values[-1])
            predictions.append(pred)
            values.append(pred)
        return np.asarray(predictions, dtype=float)
