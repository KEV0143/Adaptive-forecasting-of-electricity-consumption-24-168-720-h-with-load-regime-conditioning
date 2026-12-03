from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd

from ..feature_engineering import FeatureSpec, build_feature_row


class BaseForecastModel(ABC):
    name: str

    @abstractmethod
    def fit(self, train_frame: pd.DataFrame, feature_columns: list[str]) -> "BaseForecastModel":
        raise NotImplementedError

    @abstractmethod
    def forecast(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError


class RecursiveFeatureModel(BaseForecastModel):
    def __init__(self, name: str, feature_spec: FeatureSpec) -> None:
        self.name = name
        self.feature_spec = feature_spec
        self.feature_columns: list[str] = []
        self.feature_defaults: dict[str, float] = {}
        self.prediction_floor: float = 0.0
        self.prediction_cap: float = float("inf")

    def fit(self, train_frame: pd.DataFrame, feature_columns: list[str]) -> "RecursiveFeatureModel":
        self.feature_columns = feature_columns
        self.feature_defaults = train_frame[feature_columns].median(numeric_only=True).to_dict()
        self.prediction_floor = float(train_frame["load"].quantile(0.01) * 0.8)
        self.prediction_cap = float(train_frame["load"].quantile(0.99) * 1.2)
        self._fit_estimator(train_frame[feature_columns], train_frame["load"])
        return self

    @abstractmethod
    def _fit_estimator(self, X: pd.DataFrame, y: pd.Series) -> None:
        raise NotImplementedError

    @abstractmethod
    def _predict_estimator(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _forecast_next_temperature(temp_history: list[float]) -> float:
        if len(temp_history) >= 168:
            return float(0.7 * temp_history[-24] + 0.3 * temp_history[-168])
        if len(temp_history) >= 24:
            return float(temp_history[-24])
        return float(temp_history[-1])

    def forecast(self, history_df: pd.DataFrame, future_df: pd.DataFrame) -> np.ndarray:
        # All feature windows are finite. Keeping the whole historical series
        # at every recursive step unnecessarily makes forecasting quadratic.
        history_size = max(max(self.feature_spec.lag_hours), max(self.feature_spec.rolling_windows), 170)
        load_history = history_df["load"].iloc[-history_size:].tolist()
        temp_history = history_df["temperature"].iloc[-history_size:].tolist()
        predictions: list[float] = []

        for row in future_df.itertuples(index=False):
            if hasattr(row, "temperature") and not pd.isna(row.temperature):
                temperature_now = float(row.temperature)
            else:
                temperature_now = self._forecast_next_temperature(temp_history)

            feature_row = build_feature_row(
                load_history=load_history,
                temperature_history=temp_history,
                timestamp=row.timestamp,
                temperature_now=temperature_now,
                spec=self.feature_spec,
            )
            frame = pd.DataFrame([feature_row], columns=self.feature_columns)
            frame = frame.replace([np.inf, -np.inf], np.nan).fillna(self.feature_defaults)
            pred = float(self._predict_estimator(frame)[0])
            pred = float(np.clip(pred, self.prediction_floor, self.prediction_cap))
            predictions.append(pred)
            load_history.append(pred)
            temp_history.append(temperature_now)
            if len(load_history) > history_size:
                del load_history[0]
                del temp_history[0]

        return np.asarray(predictions, dtype=float)
