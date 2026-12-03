from __future__ import annotations

import re

import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .feature_engineering import FeatureSpec
from .models.factory import instantiate_models


TREE_IMPORTANCE_MODELS = ["XGBoost", "LightGBM", "CatBoost"]


def format_feature_name(feature_name: str) -> str:
    match = re.fullmatch(r"load_lag_(\d+)", feature_name)
    if match:
        return f"Load lag ({match.group(1)}h)"

    match = re.fullmatch(r"load_roll_(mean|std|min|max)_(\d+)", feature_name)
    if match:
        stat_name = {
            "mean": "Load rolling mean",
            "std": "Load rolling std",
            "min": "Load rolling min",
            "max": "Load rolling max",
        }[match.group(1)]
        return f"{stat_name} ({match.group(2)}h)"

    match = re.fullmatch(r"temperature_lag_(\d+)", feature_name)
    if match:
        return f"Temperature lag ({match.group(1)}h)"

    match = re.fullmatch(r"regime_(.+)_prev", feature_name)
    if match:
        signal_name = match.group(1).replace("_", " ")
        return f"Previous regime {signal_name}"

    aliases = {
        "hour_sin": "Hour of day (sin)",
        "hour_cos": "Hour of day (cos)",
        "dow_sin": "Day of week (sin)",
        "dow_cos": "Day of week (cos)",
        "month_sin": "Month (sin)",
        "month_cos": "Month (cos)",
        "doy_sin": "Day of year (sin)",
        "doy_cos": "Day of year (cos)",
        "is_weekend": "Weekend flag",
        "is_holiday": "Holiday flag",
        "is_preholiday": "Pre-holiday flag",
        "is_postholiday": "Post-holiday flag",
        "is_new_year_period": "New Year holiday period",
        "is_may_holiday_period": "May holiday period",
        "diff_last_1": "Recent load change (1h)",
        "diff_last_24": "Recent load change (24h)",
        "diff_24_168": "Load change (24h vs 168h)",
        "load_ratio_24_168": "Load ratio (24h / 168h)",
        "load_ratio_1_24": "Load ratio (1h / 24h)",
        "temperature_now": "Temperature now",
        "temperature_roll_mean_24": "Temperature rolling mean (24h)",
        "temperature_change_24": "Temperature change (24h)",
        "heating_degree_now": "Heating degree",
        "cooling_degree_now": "Cooling degree",
        "heating_degree_lag_24": "Heating degree lag (24h)",
        "cooling_degree_lag_24": "Cooling degree lag (24h)",
        "temperature_anomaly_24": "Temperature anomaly (24h)",
    }
    return aliases.get(feature_name, feature_name.replace("_", " ").title())


def collect_tree_feature_importance(
    train_frame: pd.DataFrame,
    feature_columns: list[str],
    feature_spec: FeatureSpec,
    cfg: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    models = instantiate_models(TREE_IMPORTANCE_MODELS, feature_spec, cfg)
    rows: list[dict[str, object]] = []

    for model in models:
        model.fit(train_frame, feature_columns)
        estimator = getattr(model, "model", None)
        if estimator is None:
            continue

        if model.name == "CatBoost":
            raw_importance = np.asarray(estimator.get_feature_importance(), dtype=float)
        else:
            raw_importance = np.asarray(getattr(estimator, "feature_importances_", np.zeros(len(feature_columns))), dtype=float)

        raw_importance = np.maximum(raw_importance, 0.0)
        total_importance = float(raw_importance.sum())
        if total_importance <= 0.0:
            continue

        normalized = raw_importance / total_importance * 100.0
        for feature_name, raw_value, norm_value in zip(feature_columns, raw_importance, normalized):
            rows.append(
                {
                    "model": model.name,
                    "feature": feature_name,
                    "feature_label": format_feature_name(feature_name),
                    "raw_importance": float(raw_value),
                    "normalized_importance": float(norm_value),
                }
            )

    per_model = pd.DataFrame(rows)
    if per_model.empty:
        empty = pd.DataFrame(columns=["feature", "feature_label", "mean_normalized_importance"])
        return per_model, empty

    consensus = (
        per_model.groupby(["feature", "feature_label"], as_index=False)
        .agg(
            mean_normalized_importance=("normalized_importance", "mean"),
            max_normalized_importance=("normalized_importance", "max"),
            n_models=("model", "nunique"),
        )
        .sort_values(["mean_normalized_importance", "max_normalized_importance", "feature_label"], ascending=[False, False, True])
        .reset_index(drop=True)
    )
    return per_model.sort_values(["model", "normalized_importance"], ascending=[True, False]).reset_index(drop=True), consensus
