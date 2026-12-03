from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from .base import RecursiveFeatureModel
from ..feature_engineering import FeatureSpec
from ..gpu_utils import lightgbm_training_params


class LightGBMModel(RecursiveFeatureModel):
    def __init__(self, feature_spec: FeatureSpec, params: dict[str, object]) -> None:
        super().__init__(name="LightGBM", feature_spec=feature_spec)
        self.params = dict(params)
        self.model: LGBMRegressor | None = None

    def _fit_estimator(self, X: pd.DataFrame, y: pd.Series) -> None:
        params = lightgbm_training_params(self.params)
        try:
            self.model = LGBMRegressor(**params)
            self.model.fit(X, y)
        except Exception:
            params["device_type"] = "cpu"
            params.pop("gpu_platform_id", None)
            params.pop("gpu_device_id", None)
            self.model = LGBMRegressor(**params)
            self.model.fit(X, y)

    def _predict_estimator(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.model.booster_.predict(X.to_numpy(dtype=float), num_threads=1)
