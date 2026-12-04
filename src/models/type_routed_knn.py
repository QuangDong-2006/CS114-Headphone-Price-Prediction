"""A cloneable sklearn regressor routing rows by headphone type."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.utils.validation import check_is_fitted


class TypeRoutedRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, wired_model, wireless_model):
        self.wired_model = wired_model
        self.wireless_model = wireless_model

    def _get_masks(self, X):
        if not isinstance(X, pd.DataFrame) or "type" not in X.columns:
            raise ValueError("X must be a DataFrame containing type")
        if not X["type"].isin(["Wired", "Wireless"]).all():
            raise ValueError("Unknown headphone type")
        return (
            X["type"].eq("Wired").to_numpy(),
            X["type"].eq("Wireless").to_numpy(),
        )

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        if y.ndim != 1 or len(X) != len(y):
            raise ValueError("X and y length/shape mismatch")
        if not np.isfinite(y).all():
            raise ValueError("Target contains NaN or Inf")
        wired_mask, wireless_mask = self._get_masks(X)
        if not wired_mask.any() or not wireless_mask.any():
            raise ValueError("Both types are required for fit")

        self.wired_model_ = clone(self.wired_model)
        self.wireless_model_ = clone(self.wireless_model)
        self.wired_model_.fit(X.iloc[wired_mask], y[wired_mask])
        self.wireless_model_.fit(X.iloc[wireless_mask], y[wireless_mask])
        return self

    def predict(self, X):
        check_is_fitted(self, ["wired_model_", "wireless_model_"])
        wired_mask, wireless_mask = self._get_masks(X)
        predictions = np.empty(len(X), dtype=float)
        if wired_mask.any():
            predictions[wired_mask] = self.wired_model_.predict(X.iloc[wired_mask])
        if wireless_mask.any():
            predictions[wireless_mask] = self.wireless_model_.predict(X.iloc[wireless_mask])
        return predictions
