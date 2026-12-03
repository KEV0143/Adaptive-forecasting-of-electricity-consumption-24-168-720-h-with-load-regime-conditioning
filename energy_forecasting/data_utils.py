from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


CANONICAL_COLUMNS = {
    "timestamp": "timestamp",
    "timestamp_end": "timestamp_end",
    "load": "load",
    "temperature": "temperature",
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    raw = pd.read_excel(path)
    if raw.shape[1] < 4:
        raise ValueError("Expected at least four columns in the Excel file.")

    rename_map = {
        raw.columns[0]: CANONICAL_COLUMNS["timestamp"],
        raw.columns[1]: CANONICAL_COLUMNS["timestamp_end"],
        raw.columns[2]: CANONICAL_COLUMNS["load"],
        raw.columns[3]: CANONICAL_COLUMNS["temperature"],
    }
    df = raw.rename(columns=rename_map).copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["timestamp_end"] = pd.to_datetime(df["timestamp_end"])
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Daylight-saving artifacts can create duplicate hourly marks.
    if df["timestamp"].duplicated().any():
        df = (
            df.groupby("timestamp", as_index=False)
            .agg(
                timestamp_end=("timestamp_end", "max"),
                load=("load", "mean"),
                temperature=("temperature", "mean"),
            )
            .sort_values("timestamp")
            .reset_index(drop=True)
        )

    full_index = pd.date_range(df["timestamp"].min(), df["timestamp"].max(), freq="h")
    df = df.set_index("timestamp").reindex(full_index)
    df.index.name = "timestamp"
    df = df.reset_index()
    df["timestamp_end"] = df["timestamp_end"].fillna(df["timestamp"] + pd.Timedelta(hours=1))
    df["load_was_missing"] = df["load"].isna().astype(int)
    df["temperature_was_missing"] = df["temperature"].isna().astype(int)
    # A value at time t may not be reconstructed from observations after t.
    # Leave initial missing observations unavailable instead of backfilling.
    for column in ["load", "temperature"]:
        df[column] = pd.to_numeric(df[column], errors="raise").ffill()
        if np.isinf(df[column].to_numpy(dtype=float)).any():
            raise ValueError(f"Non-finite values in {column}.")
    if not df["load"].notna().any():
        raise ValueError("The dataset has no observed load values.")

    return df


def split_boundaries(
    df: pd.DataFrame,
    train_end: str,
    valid_end: str,
    test_end: str,
) -> dict[str, pd.Timestamp]:
    start = df["timestamp"].min()
    boundaries = {
        "train_start": start,
        "train_end": pd.Timestamp(train_end),
        "valid_start": pd.Timestamp(train_end) + pd.Timedelta(hours=1),
        "valid_end": pd.Timestamp(valid_end),
        "test_start": pd.Timestamp(valid_end) + pd.Timedelta(hours=1),
        "test_end": pd.Timestamp(test_end),
    }
    return boundaries


def describe_dataset(df: pd.DataFrame) -> pd.DataFrame:
    desc = {
        "rows": len(df),
        "start": df["timestamp"].min(),
        "end": df["timestamp"].max(),
        "load_min": float(df["load"].min()),
        "load_mean": float(df["load"].mean()),
        "load_max": float(df["load"].max()),
        "temp_min": float(df["temperature"].min()),
        "temp_mean": float(df["temperature"].mean()),
        "temp_max": float(df["temperature"].max()),
        "missing_load_rows": int(df["load_was_missing"].sum()),
        "missing_temp_rows": int(df["temperature_was_missing"].sum()),
    }
    return pd.DataFrame([desc])


def build_future_slice(
    df: pd.DataFrame,
    origin_timestamp: pd.Timestamp,
    horizon: int,
    use_temperature: bool = True,
) -> pd.DataFrame:
    mask = (df["timestamp"] >= origin_timestamp) & (
        df["timestamp"] < origin_timestamp + pd.Timedelta(hours=horizon)
    )
    # Do not pass realized future temperature into the forecast horizon:
    # the recursive model will build a naive temperature forecast from history.
    future = df.loc[mask, ["timestamp"]].copy()
    if use_temperature:
        future["temperature"] = np.nan
    return future.reset_index(drop=True)
