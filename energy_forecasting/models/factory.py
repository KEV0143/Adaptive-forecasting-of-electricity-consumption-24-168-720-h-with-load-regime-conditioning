from __future__ import annotations

from ..config import ExperimentConfig
from ..feature_engineering import FeatureSpec
from .catboost import CatBoostModel
from .ets import ETSModel
from .lightgbm import LightGBMModel
from .ridge import RidgeModel
from .seasonal_naive import SeasonalNaiveModel
from .xgboost import XGBoostModel


def instantiate_models(
    selected_models: list[str],
    feature_spec: FeatureSpec,
    cfg: ExperimentConfig,
) -> list:
    models = []
    for name in selected_models:
        if name == "SeasonalNaive":
            models.append(SeasonalNaiveModel(seasonal_period=168))
        elif name == "Ridge":
            models.append(RidgeModel(feature_spec=feature_spec, alpha=cfg.ridge_alpha))
        elif name == "ETS":
            models.append(ETSModel(seasonal_period=168, history_window_hours=24 * 42))
        elif name == "XGBoost":
            models.append(XGBoostModel(feature_spec=feature_spec, params=cfg.xgb_params))
        elif name == "LightGBM":
            models.append(LightGBMModel(feature_spec=feature_spec, params=cfg.lightgbm_params))
        elif name == "CatBoost":
            models.append(CatBoostModel(feature_spec=feature_spec, params=cfg.catboost_params))
        elif name == "TorchMLP":
            try:
                from .torch_mlp import TorchMLPModel

                models.append(
                    TorchMLPModel(
                        feature_spec=feature_spec,
                        params=cfg.torch_params,
                        random_seed=cfg.random_seed,
                    )
                )
            except Exception as exc:
                print(f"Skipping TorchMLP because torch is unavailable: {exc}")
    return models
