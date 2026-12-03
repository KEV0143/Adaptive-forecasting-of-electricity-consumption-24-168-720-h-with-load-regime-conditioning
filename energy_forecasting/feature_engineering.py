from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

try:
    import holidays
except Exception:
    holidays = None

REGIME_SIGNAL_COLUMNS = (
    "regime_deviation_z",
    "regime_level_ratio",
    "regime_ramp_rate",
    "regime_volatility_24",
    "regime_curvature",
)


@dataclass(slots=True)
class FeatureSpec:
    lag_hours: tuple[int, ...]
    rolling_windows: tuple[int, ...]
    use_temperature: bool = True
    holiday_country: str | None = None


def _safe_div(num: pd.Series, den: pd.Series) -> pd.Series:
    return (num / den.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


def _safe_div_scalar(num: float, den: float) -> float:
    if abs(den) < 1e-6:
        den = 1e-6
    return float(num / den)


def _heating_degree(temp: float, base_temp: float = 18.0) -> float:
    return float(max(base_temp - temp, 0.0))


def _cooling_degree(temp: float, base_temp: float = 18.0) -> float:
    return float(max(temp - base_temp, 0.0))


@lru_cache(maxsize=32)
def _holiday_calendar(country: str, year: int):
    if holidays is None:
        return {}
    years = tuple(range(year - 1, year + 2))
    return holidays.country_holidays(country, years=years)


def _holiday_features(timestamp: pd.Timestamp, holiday_country: str | None) -> dict[str, float]:
    if holiday_country is None or holidays is None:
        is_holiday = 0.0
        is_preholiday = 0.0
        is_postholiday = 0.0
    else:
        calendar = _holiday_calendar(holiday_country, timestamp.year)
        current_date = timestamp.date()
        prev_date = (timestamp - pd.Timedelta(days=1)).date()
        next_date = (timestamp + pd.Timedelta(days=1)).date()
        is_holiday = float(current_date in calendar)
        is_preholiday = float(next_date in calendar)
        is_postholiday = float(prev_date in calendar)

    return {
        "is_holiday": is_holiday,
        "is_preholiday": is_preholiday,
        "is_postholiday": is_postholiday,
        "is_new_year_period": float(timestamp.month == 1 and timestamp.day <= 8),
        "is_may_holiday_period": float(timestamp.month == 5 and timestamp.day <= 10),
    }


def _compute_previous_regime_signals(load_arr: np.ndarray) -> dict[str, float]:
    current_load = float(load_arr[-1])
    shifted_history = load_arr[:-1] if load_arr.size > 1 else load_arr.copy()
    rolling_source = shifted_history[-168:] if shifted_history.size >= 168 else shifted_history

    rolling_mean_168 = float(rolling_source.mean()) if rolling_source.size else current_load
    rolling_std_168 = float(rolling_source.std(ddof=1)) if rolling_source.size > 1 else 0.0

    baseline_terms: list[tuple[float, float]] = []
    if load_arr.size >= 25:
        baseline_terms.append((0.6, float(load_arr[-25])))
    if load_arr.size >= 169:
        baseline_terms.append((0.4, float(load_arr[-169])))
    if baseline_terms:
        weight_sum = sum(weight for weight, _ in baseline_terms)
        baseline = sum(weight * value for weight, value in baseline_terms) / weight_sum
    else:
        baseline = rolling_mean_168

    if not np.isfinite(rolling_mean_168) or abs(rolling_mean_168) < 1e-6:
        rolling_mean_168 = max(abs(current_load), 1.0)
    if not np.isfinite(rolling_std_168) or rolling_std_168 < 1e-6:
        rolling_std_168 = max(abs(rolling_mean_168) * 0.05, 1.0)
    if not np.isfinite(baseline) or abs(baseline) < 1e-6:
        baseline = rolling_mean_168

    first_diff = np.abs(np.diff(shifted_history)) if shifted_history.size > 1 else np.asarray([], dtype=float)
    second_diff = (
        np.abs(np.diff(shifted_history, n=2)) if shifted_history.size > 2 else np.asarray([], dtype=float)
    )
    denom = max(abs(rolling_mean_168), 1e-6)

    volatility_24 = float(first_diff[-24:].mean() / denom) if first_diff.size else 0.0
    curvature = float(second_diff[-24:].mean() / denom) if second_diff.size else 0.0
    ramp_rate = float(abs(load_arr[-1] - load_arr[-2]) / denom) if load_arr.size > 1 else 0.0

    return {
        "regime_deviation_z_prev": float((current_load - baseline) / rolling_std_168),
        "regime_level_ratio_prev": _safe_div_scalar(current_load, baseline),
        "regime_ramp_rate_prev": ramp_rate,
        "regime_volatility_24_prev": volatility_24,
        "regime_curvature_prev": curvature,
    }


def add_calendar_features(df: pd.DataFrame, spec: FeatureSpec) -> pd.DataFrame:
    frame = df.copy()
    ts = frame["timestamp"]
    hour = ts.dt.hour
    dow = ts.dt.dayofweek
    month = ts.dt.month
    doy = ts.dt.dayofyear

    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    frame["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * dow / 7)
    frame["month_sin"] = np.sin(2 * np.pi * month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * month / 12)
    frame["doy_sin"] = np.sin(2 * np.pi * doy / 366)
    frame["doy_cos"] = np.cos(2 * np.pi * doy / 366)
    frame["is_weekend"] = (dow >= 5).astype(int)

    holiday_frame = pd.DataFrame(
        [_holiday_features(timestamp, spec.holiday_country) for timestamp in frame["timestamp"]],
        index=frame.index,
    )
    frame = pd.concat([frame, holiday_frame], axis=1)
    return frame


def build_feature_frame(df: pd.DataFrame, spec: FeatureSpec) -> tuple[pd.DataFrame, list[str]]:
    frame = add_calendar_features(df, spec)
    history = frame["load"]
    shifted_load = history.shift(1)

    feature_columns: list[str] = [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "doy_sin",
        "doy_cos",
        "is_weekend",
        "is_holiday",
        "is_preholiday",
        "is_postholiday",
        "is_new_year_period",
        "is_may_holiday_period",
    ]

    for lag in spec.lag_hours:
        col = f"load_lag_{lag}"
        frame[col] = history.shift(lag)
        feature_columns.append(col)

    for window in spec.rolling_windows:
        mean_col = f"load_roll_mean_{window}"
        std_col = f"load_roll_std_{window}"
        min_col = f"load_roll_min_{window}"
        max_col = f"load_roll_max_{window}"
        frame[mean_col] = shifted_load.rolling(window).mean()
        frame[std_col] = shifted_load.rolling(window).std()
        frame[min_col] = shifted_load.rolling(window).min()
        frame[max_col] = shifted_load.rolling(window).max()
        feature_columns.extend([mean_col, std_col, min_col, max_col])

    frame["diff_last_1"] = history.shift(1) - history.shift(2)
    frame["diff_last_24"] = history.shift(1) - history.shift(24)
    frame["diff_24_168"] = history.shift(24) - history.shift(168)
    frame["load_ratio_24_168"] = _safe_div(history.shift(24), history.shift(168))
    frame["load_ratio_1_24"] = _safe_div(history.shift(1), history.shift(24))
    feature_columns.extend(
        [
            "diff_last_1",
            "diff_last_24",
            "diff_24_168",
            "load_ratio_24_168",
            "load_ratio_1_24",
        ]
    )

    for signal_column in REGIME_SIGNAL_COLUMNS:
        if signal_column in frame.columns:
            shifted_column = f"{signal_column}_prev"
            frame[shifted_column] = frame[signal_column].shift(1)
            feature_columns.append(shifted_column)

    if spec.use_temperature:
        frame["temperature_now"] = frame["temperature"]
        frame["temperature_lag_1"] = frame["temperature"].shift(1)
        frame["temperature_lag_24"] = frame["temperature"].shift(24)
        frame["temperature_roll_mean_24"] = frame["temperature"].shift(1).rolling(24).mean()
        frame["temperature_change_24"] = frame["temperature"].shift(1) - frame["temperature"].shift(24)
        frame["heating_degree_now"] = frame["temperature_now"].map(_heating_degree)
        frame["cooling_degree_now"] = frame["temperature_now"].map(_cooling_degree)
        frame["heating_degree_lag_24"] = frame["temperature_lag_24"].map(_heating_degree)
        frame["cooling_degree_lag_24"] = frame["temperature_lag_24"].map(_cooling_degree)
        frame["temperature_anomaly_24"] = frame["temperature"].shift(1) - frame["temperature_roll_mean_24"]
        feature_columns.extend(
            [
                "temperature_now",
                "temperature_lag_1",
                "temperature_lag_24",
                "temperature_roll_mean_24",
                "temperature_change_24",
                "heating_degree_now",
                "cooling_degree_now",
                "heating_degree_lag_24",
                "cooling_degree_lag_24",
                "temperature_anomaly_24",
            ]
        )

    model_frame = frame.dropna(subset=feature_columns + ["load"]).reset_index(drop=True)
    return model_frame, feature_columns


def build_feature_row(
    load_history: list[float],
    temperature_history: list[float],
    timestamp: pd.Timestamp,
    temperature_now: float,
    spec: FeatureSpec,
) -> dict[str, float]:
    if len(load_history) < max(spec.lag_hours):
        raise ValueError("Insufficient history to build recursive features.")

    load_arr = np.asarray(load_history, dtype=float)
    temp_arr = np.asarray(temperature_history, dtype=float)
    row: dict[str, float] = {}

    hour = timestamp.hour
    dow = timestamp.dayofweek
    month = timestamp.month
    doy = timestamp.dayofyear
    row["hour_sin"] = float(np.sin(2 * np.pi * hour / 24))
    row["hour_cos"] = float(np.cos(2 * np.pi * hour / 24))
    row["dow_sin"] = float(np.sin(2 * np.pi * dow / 7))
    row["dow_cos"] = float(np.cos(2 * np.pi * dow / 7))
    row["month_sin"] = float(np.sin(2 * np.pi * month / 12))
    row["month_cos"] = float(np.cos(2 * np.pi * month / 12))
    row["doy_sin"] = float(np.sin(2 * np.pi * doy / 366))
    row["doy_cos"] = float(np.cos(2 * np.pi * doy / 366))
    row["is_weekend"] = float(dow >= 5)
    row.update(_holiday_features(timestamp, spec.holiday_country))

    for lag in spec.lag_hours:
        row[f"load_lag_{lag}"] = float(load_arr[-lag])

    for window in spec.rolling_windows:
        window_values = load_arr[-window:]
        row[f"load_roll_mean_{window}"] = float(window_values.mean())
        row[f"load_roll_std_{window}"] = float(window_values.std(ddof=1))
        row[f"load_roll_min_{window}"] = float(window_values.min())
        row[f"load_roll_max_{window}"] = float(window_values.max())

    row["diff_last_1"] = float(load_arr[-1] - load_arr[-2])
    row["diff_last_24"] = float(load_arr[-1] - load_arr[-24])
    row["diff_24_168"] = float(load_arr[-24] - load_arr[-168])
    row["load_ratio_24_168"] = _safe_div_scalar(float(load_arr[-24]), float(load_arr[-168]))
    row["load_ratio_1_24"] = _safe_div_scalar(float(load_arr[-1]), float(load_arr[-24]))
    row.update(_compute_previous_regime_signals(load_arr))

    if spec.use_temperature:
        temp_now = temperature_now
        if np.isnan(temp_now):
            temp_now = float(temp_arr[-1])
        row["temperature_now"] = float(temp_now)
        row["temperature_lag_1"] = float(temp_arr[-1])
        row["temperature_lag_24"] = float(temp_arr[-24])
        row["temperature_roll_mean_24"] = float(temp_arr[-24:].mean())
        row["temperature_change_24"] = float(temp_arr[-1] - temp_arr[-24])
        row["heating_degree_now"] = _heating_degree(float(temp_now))
        row["cooling_degree_now"] = _cooling_degree(float(temp_now))
        row["heating_degree_lag_24"] = _heating_degree(float(temp_arr[-24]))
        row["cooling_degree_lag_24"] = _cooling_degree(float(temp_arr[-24]))
        row["temperature_anomaly_24"] = float(temp_arr[-1] - temp_arr[-24:].mean())

    return row
