from __future__ import annotations

import numpy as np
import pandas as pd

from .base import BaseForecastModel


class SeasonalNaiveModel(BaseForecastModel):
    def __init__(self, seasonal_period: int = 168) -> None:
        self.name = "SeasonalNaive"
        self.seasonal_period = seasonal_period

    def fit(self, train_frame: pd.DataFrame, feature_columns: list[str]) -> "SeasonalNaiveModel":
        return self

    def forecast(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> np.ndarray:
        history = history_df["load"].tolist()
        predictions: list[float] = []
        for _ in range(len(future_df)):
            if len(history) >= self.seasonal_period:
                pred = float(history[-self.seasonal_period])
            elif len(history) >= 24:
                pred = float(history[-24])
            else:
                pred = float(history[-1])
            predictions.append(pred)
            history.append(pred)
        return np.asarray(predictions, dtype=float)
