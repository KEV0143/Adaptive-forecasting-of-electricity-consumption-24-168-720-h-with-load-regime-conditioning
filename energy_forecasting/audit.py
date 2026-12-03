from __future__ import annotations

import numpy as np
import pandas as pd

from .backtesting import run_backtest
from .config import ExperimentConfig
from .data_utils import build_future_slice
from .feature_engineering import FeatureSpec, build_feature_frame
from .models.ridge import RidgeModel
from .regime_segmentation import RegimeSegmenter


def _corrupt_future(
    df: pd.DataFrame,
    cutoff: pd.Timestamp,
    load_noise_std: float,
    temp_noise_std: float,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    corrupted = df.copy()
    mask = corrupted["timestamp"] > cutoff
    if mask.any():
        corrupted.loc[mask, "load"] = corrupted.loc[mask, "load"] + rng.normal(0.0, load_noise_std, int(mask.sum()))
        corrupted.loc[mask, "temperature"] = corrupted.loc[mask, "temperature"] + rng.normal(
            0.0, temp_noise_std, int(mask.sum())
        )
    return corrupted


def run_methodology_audit(
    data: pd.DataFrame,
    boundaries: dict[str, pd.Timestamp],
    cfg: ExperimentConfig,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    feature_spec = FeatureSpec(
        lag_hours=cfg.lag_hours,
        rolling_windows=cfg.rolling_windows,
        use_temperature=cfg.use_temperature,
        holiday_country=cfg.holiday_country,
    )

    segmented = RegimeSegmenter().fit_transform(data, train_end=boundaries["train_end"])
    model_frame, feature_columns = build_feature_frame(segmented, feature_spec)

    audit_origin = min(
        boundaries["test_start"] + pd.Timedelta(days=7),
        boundaries["test_end"] - pd.Timedelta(hours=cfg.horizons["24h"] - 1),
    )
    future_slice = build_future_slice(segmented, audit_origin, cfg.horizons["24h"], cfg.use_temperature)
    rows.append(
        {
            "check": "future_slice_hides_realized_temperature",
            "passed": bool(("temperature" not in future_slice.columns) or future_slice["temperature"].isna().all()),
            "details": "Forecast horizon does not expose actual future temperature values.",
        }
    )
    rows.append(
        {
            "check": "future_slice_excludes_future_load",
            "passed": bool("load" not in future_slice.columns),
            "details": "Forecast horizon contains timestamps only plus placeholder exogenous fields.",
        }
    )
    rows.append(
        {
            "check": "raw_series_has_no_missing_load_rows",
            "passed": bool(int(data.get("load_was_missing", pd.Series(dtype=int)).sum()) == 0),
            "details": f"Original dataset missing load rows: {int(data.get('load_was_missing', pd.Series(dtype=int)).sum())}.",
        }
    )
    rows.append(
        {
            "check": "raw_series_has_no_missing_temperature_rows",
            "passed": bool(int(data.get("temperature_was_missing", pd.Series(dtype=int)).sum()) == 0),
            "details": f"Original dataset missing temperature rows: {int(data.get('temperature_was_missing', pd.Series(dtype=int)).sum())}.",
        }
    )

    cutoff = audit_origin - pd.Timedelta(hours=1)
    corrupted = _corrupt_future(
        segmented,
        cutoff=cutoff,
        load_noise_std=max(float(segmented["load"].std()) * 0.35, 1.0),
        temp_noise_std=6.0,
        seed=cfg.random_seed,
    )
    corrupted_segmented = RegimeSegmenter().fit_transform(corrupted, train_end=boundaries["train_end"])
    corrupted_model_frame, _ = build_feature_frame(corrupted_segmented, feature_spec)

    original_features = (
        model_frame.loc[model_frame["timestamp"] <= cutoff, ["timestamp"] + feature_columns]
        .set_index("timestamp")
        .sort_index()
    )
    corrupted_features = (
        corrupted_model_frame.loc[corrupted_model_frame["timestamp"] <= cutoff, ["timestamp"] + feature_columns]
        .set_index("timestamp")
        .sort_index()
    )
    common_feature_index = original_features.index.intersection(corrupted_features.index)
    features_unchanged = original_features.loc[common_feature_index].round(10).equals(
        corrupted_features.loc[common_feature_index].round(10)
    )
    rows.append(
        {
            "check": "feature_frame_is_causal_before_cutoff",
            "passed": bool(features_unchanged),
            "details": f"Features up to {cutoff} remain invariant when future values are perturbed.",
        }
    )

    original_regimes = segmented.loc[segmented["timestamp"] <= cutoff, ["timestamp", "regime"]].set_index("timestamp")
    corrupted_regimes = corrupted_segmented.loc[
        corrupted_segmented["timestamp"] <= cutoff, ["timestamp", "regime"]
    ].set_index("timestamp")
    common_regime_index = original_regimes.index.intersection(corrupted_regimes.index)
    regimes_unchanged = original_regimes.loc[common_regime_index, "regime"].equals(
        corrupted_regimes.loc[common_regime_index, "regime"]
    )
    rows.append(
        {
            "check": "regime_labels_are_causal_before_cutoff",
            "passed": bool(regimes_unchanged),
            "details": f"Regime labels up to {cutoff} do not depend on later observations.",
        }
    )

    fit_frame = model_frame.loc[model_frame["timestamp"] <= boundaries["valid_end"]].copy()
    audit_model = RidgeModel(feature_spec=feature_spec, alpha=cfg.ridge_alpha).fit(fit_frame, feature_columns)
    original_predictions = run_backtest(
        model=audit_model,
        full_df=segmented,
        split_name="audit",
        eval_start=audit_origin,
        eval_end=audit_origin + pd.Timedelta(hours=cfg.horizons["24h"] - 1),
        horizon_name="24h",
        horizon_hours=cfg.horizons["24h"],
        stride_hours=cfg.strides["24h"],
        use_temperature=cfg.use_temperature,
        max_origins=1,
    )
    corrupted_predictions = run_backtest(
        model=audit_model,
        full_df=corrupted_segmented,
        split_name="audit",
        eval_start=audit_origin,
        eval_end=audit_origin + pd.Timedelta(hours=cfg.horizons["24h"] - 1),
        horizon_name="24h",
        horizon_hours=cfg.horizons["24h"],
        stride_hours=cfg.strides["24h"],
        use_temperature=cfg.use_temperature,
        max_origins=1,
    )
    predictions_unchanged = np.allclose(
        original_predictions["y_pred"].to_numpy(dtype=float),
        corrupted_predictions["y_pred"].to_numpy(dtype=float),
    )
    issue_regime_unchanged = original_predictions["issue_regime"].equals(corrupted_predictions["issue_regime"])
    rows.append(
        {
            "check": "forecast_is_invariant_to_future_perturbation",
            "passed": bool(predictions_unchanged),
            "details": "Changing observations after the forecast issue time does not alter generated predictions.",
        }
    )
    rows.append(
        {
            "check": "issue_regime_is_invariant_to_future_perturbation",
            "passed": bool(issue_regime_unchanged),
            "details": "Regime used for adaptive selection at issue time is unaffected by later data.",
        }
    )

    result = pd.DataFrame(rows)
    result["status"] = np.where(result["passed"], "PASS", "FAIL")
    return result[["check", "status", "passed", "details"]]
