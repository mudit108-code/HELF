"""
models/lgbm_model.py
LightGBM tree-based ensemble forecaster with early stopping.
"""

import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import joblib
import os


class LGBMForecaster:
    """
    Gradient-boosted tree forecaster using LightGBM.
    Robust to non-linearity and volatile demand regimes.
    """

    def __init__(
        self,
        n_estimators: int = 500,
        learning_rate: float = 0.05,
        num_leaves: int = 63,
        min_child_samples: int = 10,
        subsample: float = 0.8,
        colsample_bytree: float = 0.8,
        random_state: int = 42,
    ):
        self.params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            min_child_samples=min_child_samples,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            verbose=-1,
        )
        self.model: Optional[lgb.LGBMRegressor] = None
        self.scaler = StandardScaler()
        self.feature_cols: list = []
        self.is_fitted = False

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
        feature_cols: Optional[list] = None,
    ) -> "LGBMForecaster":
        self.feature_cols = feature_cols or list(X_train.columns)

        Xt = X_train[self.feature_cols].values
        Xt_scaled = self.scaler.fit_transform(Xt)

        self.model = lgb.LGBMRegressor(**self.params)

        callbacks = [lgb.early_stopping(50, verbose=False), lgb.log_evaluation(-1)]

        if X_val is not None and y_val is not None:
            Xv_scaled = self.scaler.transform(X_val[self.feature_cols].values)
            self.model.fit(
                Xt_scaled, y_train,
                eval_set=[(Xv_scaled, y_val)],
                callbacks=callbacks,
            )
        else:
            self.model.fit(Xt_scaled, y_train)

        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first.")
        Xs = self.scaler.transform(X[self.feature_cols].values)
        preds = self.model.predict(Xs)
        return np.maximum(preds, 0)

    def feature_importance(self) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("Model not fitted.")
        imp = self.model.feature_importances_
        return pd.DataFrame(
            {"feature": self.feature_cols, "importance": imp}
        ).sort_values("importance", ascending=False)

    def save(self, path: str) -> None:
        joblib.dump({"model": self.model, "scaler": self.scaler,
                     "feature_cols": self.feature_cols}, path)

    @classmethod
    def load(cls, path: str) -> "LGBMForecaster":
        obj = cls()
        data = joblib.load(path)
        obj.model = data["model"]
        obj.scaler = data["scaler"]
        obj.feature_cols = data["feature_cols"]
        obj.is_fitted = True
        return obj
