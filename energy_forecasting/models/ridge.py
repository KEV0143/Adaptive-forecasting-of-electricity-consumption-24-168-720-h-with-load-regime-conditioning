from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .base import RecursiveFeatureModel
from ..feature_engineering import FeatureSpec


class RidgeModel(RecursiveFeatureModel):
    def __init__(self, feature_spec: FeatureSpec, alpha: float = 2.0) -> None:
        super().__init__(name="Ridge", feature_spec=feature_spec)
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", Ridge(alpha=alpha)),
            ]
        )

    def _fit_estimator(self, X: pd.DataFrame, y: pd.Series) -> None:
        self.pipeline.fit(X, y)

    def _predict_estimator(self, X: pd.DataFrame) -> np.ndarray:
        return self.pipeline.predict(X)
