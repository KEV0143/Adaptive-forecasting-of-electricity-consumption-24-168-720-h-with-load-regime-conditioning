from __future__ import annotations

import numpy as np
import pandas as pd
from xgboost import XGBRegressor

from .base import RecursiveFeatureModel
from ..feature_engineering import FeatureSpec
from ..gpu_utils import xgboost_training_params


class XGBoostModel(RecursiveFeatureModel):
    def __init__(self, feature_spec: FeatureSpec, params: dict[str, object]) -> None:
        super().__init__(name="XGBoost", feature_spec=feature_spec)
        self.params = dict(params)
        self.model: XGBRegressor | None = None

    def _fit_estimator(self, X: pd.DataFrame, y: pd.Series) -> None:
        params = xgboost_training_params(self.params)
        try:
            self.model = XGBRegressor(**params)
            self.model.fit(X, y)
        except Exception:
            params["device"] = "cpu"
            self.model = XGBRegressor(**params)
            self.model.fit(X, y)

    def _predict_estimator(self, X: pd.DataFrame) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model must be fitted before prediction.")
        return self.model.get_booster().inplace_predict(X.to_numpy(dtype=np.float32), validate_features=False)
