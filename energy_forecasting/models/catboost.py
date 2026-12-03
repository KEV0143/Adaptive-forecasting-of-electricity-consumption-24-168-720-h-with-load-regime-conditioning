from __future__ import annotations

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from .base import RecursiveFeatureModel
from ..feature_engineering import FeatureSpec
from ..gpu_utils import catboost_training_params


class CatBoostModel(RecursiveFeatureModel):
    def __init__(self, feature_spec: FeatureSpec, params: dict[str, object]) -> None:
        super().__init__(name="CatBoost", feature_spec=feature_spec)
        self.params = dict(params)
        self.model: CatBoostRegressor | None = None

    def _fit_estimator(self, X: pd.DataFrame, y: pd.Series) -> None:
        params = catboost_training_params(self.params)
        try:
            self.model = CatBoostRegressor(**params)
            self.model.fit(X, y)
        except Exception:
            params["task_type"] = "CPU"
            self.model = CatBoostRegressor(**params)
            self.model.fit(X, y)

    def _predict_estimator(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.model.predict(X)
