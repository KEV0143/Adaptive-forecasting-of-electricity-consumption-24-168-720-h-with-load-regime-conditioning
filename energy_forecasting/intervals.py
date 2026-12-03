from __future__ import annotations

import numpy as np
import pandas as pd

from .analysis_tables import add_lead_buckets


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
    frame["abs_error"] = (frame["y_true"] - frame["y_pred"]).abs()
    return frame


def build_interval_calibration_map(
    validation_predictions: pd.DataFrame,
    coverages: tuple[float, ...] = (0.8, 0.95),
) -> pd.DataFrame:
    frame = _with_lead_segment(validation_predictions)
    quantile_names = {coverage: f"radius_{int(round(coverage * 100))}" for coverage in coverages}

    granular = (
        frame.groupby(["horizon_name", "model", "issue_regime", "lead_segment"])["abs_error"]
        .quantile(list(coverages))
        .unstack()
        .reset_index()
    )
    granular = granular.rename(columns=quantile_names)

    regime = (
        frame.groupby(["horizon_name", "model", "issue_regime"])["abs_error"]
        .quantile(list(coverages))
        .unstack()
        .reset_index()
    )
    regime = regime.rename(columns={coverage: f"regime_{quantile_names[coverage]}" for coverage in coverages})

    fallback = (
        frame.groupby(["horizon_name", "model"])["abs_error"]
        .quantile(list(coverages))
        .unstack()
        .reset_index()
    )
    fallback = fallback.rename(columns={coverage: f"fallback_{quantile_names[coverage]}" for coverage in coverages})

    calibration = granular.merge(regime, on=["horizon_name", "model", "issue_regime"], how="left")
    calibration = calibration.merge(fallback, on=["horizon_name", "model"], how="left")
    return calibration


def apply_prediction_intervals(
    predictions: pd.DataFrame,
    calibration_map: pd.DataFrame,
    coverages: tuple[float, ...] = (0.8, 0.95),
) -> pd.DataFrame:
    frame = _with_lead_segment(predictions)
    merged = frame.merge(
        calibration_map,
        on=["horizon_name", "model", "issue_regime", "lead_segment"],
        how="left",
    )

    # A context absent from calibration has no granular row. Its fallback
    # cannot be obtained from that missing row; join the pooled maps separately.
    suffixes = [int(round(c * 100)) for c in coverages]
    regime_cols = [f"regime_radius_{s}" for s in suffixes]
    fallback_cols = [f"fallback_radius_{s}" for s in suffixes]
    regime_map = calibration_map[["horizon_name", "model", "issue_regime"] + regime_cols].drop_duplicates()
    fallback_map = calibration_map[["horizon_name", "model"] + fallback_cols].drop_duplicates()
    merged = merged.drop(columns=regime_cols + fallback_cols).merge(
        regime_map, on=["horizon_name", "model", "issue_regime"], how="left", validate="many_to_one"
    ).merge(fallback_map, on=["horizon_name", "model"], how="left", validate="many_to_one")

    for coverage in coverages:
        suffix = int(round(coverage * 100))
        radius_col = f"radius_{suffix}"
        regime_radius_col = f"regime_radius_{suffix}"
        fallback_radius_col = f"fallback_radius_{suffix}"
        merged[radius_col] = merged[radius_col].fillna(merged[regime_radius_col]).fillna(merged[fallback_radius_col])
        if not np.isfinite(merged[radius_col]).all():
            raise ValueError("No interval calibration available for an evaluated model/horizon.")
        merged[f"lower_{suffix}"] = merged["y_pred"] - merged[radius_col]
        merged[f"upper_{suffix}"] = merged["y_pred"] + merged[radius_col]
        merged[f"interval_width_{suffix}"] = merged[f"upper_{suffix}"] - merged[f"lower_{suffix}"]
        merged[f"covered_{suffix}"] = (
            (merged["y_true"] >= merged[f"lower_{suffix}"]) & (merged["y_true"] <= merged[f"upper_{suffix}"])
        ).astype(int)

    return merged


def summarize_interval_coverage(
    interval_predictions: pd.DataFrame,
    group_cols: list[str],
    coverages: tuple[float, ...] = (0.8, 0.95),
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for keys, frame in interval_predictions.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = {column: value for column, value in zip(group_cols, keys)}
        base["n_points"] = float(len(frame))
        for coverage in coverages:
            suffix = int(round(coverage * 100))
            row = dict(base)
            row["nominal_coverage"] = float(coverage)
            row["nominal_coverage_label"] = f"{suffix}%"
            row["empirical_coverage"] = float(frame[f"covered_{suffix}"].mean())
            row["mean_interval_width"] = float(frame[f"interval_width_{suffix}"].mean())
            row["median_interval_width"] = float(frame[f"interval_width_{suffix}"].median())
            rows.append(row)

    result = pd.DataFrame(rows)
    sort_cols = [column for column in group_cols if column in result.columns] + ["nominal_coverage"]
    return result.sort_values(sort_cols).reset_index(drop=True)
