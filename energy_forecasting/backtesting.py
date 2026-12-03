from __future__ import annotations

import numpy as np
import pandas as pd

from .data_utils import build_future_slice


def generate_origins(
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    horizon_hours: int,
    stride_hours: int,
    max_origins: int | None = None,
) -> list[pd.Timestamp]:
    if horizon_hours <= 0 or stride_hours <= 0:
        raise ValueError("Horizon and stride must be positive.")
    if max_origins is not None and max_origins <= 0:
        raise ValueError("max_origins must be positive when specified.")
    last_origin = eval_end - pd.Timedelta(hours=horizon_hours - 1)
    if last_origin < eval_start:
        return []

    origins = list(pd.date_range(eval_start, last_origin, freq=f"{stride_hours}h"))
    if max_origins is not None and len(origins) > max_origins:
        indices = np.linspace(0, len(origins) - 1, max_origins, dtype=int)
        origins = [origins[idx] for idx in indices]
    return origins


def run_backtest(
    model,
    full_df: pd.DataFrame,
    split_name: str,
    eval_start: pd.Timestamp,
    eval_end: pd.Timestamp,
    horizon_name: str,
    horizon_hours: int,
    stride_hours: int,
    use_temperature: bool,
    max_origins: int | None = None,
) -> pd.DataFrame:
    origins = generate_origins(
        eval_start=eval_start,
        eval_end=eval_end,
        horizon_hours=horizon_hours,
        stride_hours=stride_hours,
        max_origins=max_origins,
    )
    records: list[dict[str, object]] = []

    for origin in origins:
        history_df = full_df.loc[full_df["timestamp"] < origin, ["timestamp", "load", "temperature"]].copy()
        if history_df.empty:
            continue

        future_df = build_future_slice(
            df=full_df,
            origin_timestamp=origin,
            horizon=horizon_hours,
            use_temperature=use_temperature,
        )
        truth_df = full_df.loc[
            (full_df["timestamp"] >= origin)
            & (full_df["timestamp"] < origin + pd.Timedelta(hours=horizon_hours)),
            ["timestamp", "load", "regime"],
        ].reset_index(drop=True)

        if len(future_df) != horizon_hours or len(truth_df) != horizon_hours:
            continue

        predictions = np.asarray(model.forecast(history_df=history_df, future_df=future_df), dtype=float)
        if predictions.shape != (horizon_hours,) or not np.isfinite(predictions).all():
            raise ValueError(f"{model.name}: invalid prediction trajectory at {origin}.")
        issue_time = origin - pd.Timedelta(hours=1)
        issue_regime_series = full_df.loc[full_df["timestamp"] == issue_time, "regime"]
        issue_regime = issue_regime_series.iloc[0] if not issue_regime_series.empty else "stable"

        for lead_idx, (target_row, pred_value) in enumerate(zip(truth_df.itertuples(index=False), predictions), start=1):
            records.append(
                {
                    "split": split_name,
                    "horizon_name": horizon_name,
                    "horizon_hours": horizon_hours,
                    "model": model.name,
                    "origin_timestamp": origin,
                    "issue_time": issue_time,
                    "lead_hours": lead_idx,
                    "target_timestamp": target_row.timestamp,
                    "issue_regime": issue_regime,
                    "target_regime": target_row.regime,
                    "y_true": float(target_row.load),
                    "y_pred": float(pred_value),
                }
            )

    return pd.DataFrame(records, columns=[
        "split", "horizon_name", "horizon_hours", "model", "origin_timestamp",
        "issue_time", "lead_hours", "target_timestamp", "issue_regime",
        "target_regime", "y_true", "y_pred",
    ])
