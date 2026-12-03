from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(slots=True)
class RegimeThresholds:
    peak_deviation: float
    peak_ratio: float
    transition_ramp: float
    transition_volatility: float
    transition_curvature: float


class RegimeSegmenter:
    def __init__(self) -> None:
        self.thresholds: RegimeThresholds | None = None

    @staticmethod
    def _signals(df: pd.DataFrame) -> pd.DataFrame:
        frame = df.copy()
        load = frame["load"]
        shifted = load.shift(1)
        rolling_mean_168 = shifted.rolling(168).mean()
        rolling_std_168 = shifted.rolling(168).std().replace(0, np.nan)
        expanding_mean = shifted.expanding(min_periods=1).mean()
        baseline = 0.6 * load.shift(24) + 0.4 * load.shift(168)
        baseline = baseline.fillna(rolling_mean_168)
        baseline = baseline.fillna(expanding_mean)

        frame["regime_baseline"] = baseline
        frame["regime_deviation_z"] = ((load - baseline) / rolling_std_168).replace([np.inf, -np.inf], np.nan)
        frame["regime_level_ratio"] = (load / baseline).replace([np.inf, -np.inf], np.nan)
        frame["regime_ramp_rate"] = (load.diff().abs() / rolling_mean_168).replace([np.inf, -np.inf], np.nan)
        frame["regime_volatility_24"] = (
            load.diff().abs().shift(1).rolling(24).mean() / rolling_mean_168
        ).replace([np.inf, -np.inf], np.nan)
        frame["regime_curvature"] = (
            load.diff().diff().abs().shift(1).rolling(24).mean() / rolling_mean_168
        ).replace([np.inf, -np.inf], np.nan)

        return frame

    def fit(self, train_df: pd.DataFrame) -> "RegimeSegmenter":
        frame = self._signals(train_df).dropna(
            subset=[
                "regime_deviation_z",
                "regime_level_ratio",
                "regime_ramp_rate",
                "regime_volatility_24",
                "regime_curvature",
            ]
        )

        self.thresholds = RegimeThresholds(
            peak_deviation=float(frame["regime_deviation_z"].quantile(0.82)),
            peak_ratio=float(frame["regime_level_ratio"].quantile(0.84)),
            transition_ramp=float(frame["regime_ramp_rate"].quantile(0.78)),
            transition_volatility=float(frame["regime_volatility_24"].quantile(0.78)),
            transition_curvature=float(frame["regime_curvature"].quantile(0.78)),
        )
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.thresholds is None:
            raise RuntimeError("RegimeSegmenter must be fitted before transform.")

        frame = self._signals(df)
        thresholds = self.thresholds

        peak_mask = (
            (frame["regime_deviation_z"] >= thresholds.peak_deviation)
            & (frame["regime_level_ratio"] >= thresholds.peak_ratio)
        )
        transition_mask = (
            (frame["regime_ramp_rate"] >= thresholds.transition_ramp)
            | (frame["regime_volatility_24"] >= thresholds.transition_volatility)
            | (frame["regime_curvature"] >= thresholds.transition_curvature)
        )

        frame["regime"] = np.where(peak_mask, "peak", np.where(transition_mask, "transition", "stable"))
        frame["regime"] = frame["regime"].fillna("stable")
        return frame

    def fit_transform(self, df: pd.DataFrame, train_end: pd.Timestamp) -> pd.DataFrame:
        train_df = df.loc[df["timestamp"] <= train_end].copy()
        self.fit(train_df)
        return self.transform(df)
