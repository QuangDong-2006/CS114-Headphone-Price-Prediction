"""Factories, reusable CV splits and regression evaluation for KNN."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.features.knn_features import build_preprocessor

RANDOM_STATE = 42
N_SPLITS = 5


def build_knn(branch, n_neighbors=5, p=2, weights="uniform",
              log_target=False, **feature_options):
    model = Pipeline([
        ("features", build_preprocessor(branch, **feature_options)),
        ("knn", KNeighborsRegressor(
            n_neighbors=n_neighbors,
            metric="minkowski",
            p=p,
            weights=weights,
        )),
    ])
    if log_target:
        model = TransformedTargetRegressor(
            regressor=model, func=np.log1p, inverse_func=np.expm1
        )
    return model


def make_folds(X, y):
    # Stratification only; target bins are NOT model input features.
    temp = X[["type"]].copy().reset_index(drop=True)
    temp["price"] = np.asarray(y, dtype=float)
    if not temp["type"].isin(["Wired", "Wireless"]).all():
        raise ValueError("Unknown type in training data")
    if not np.isfinite(temp["price"]).all():
        raise ValueError("Non-finite price in training data")
    price_bins = temp.groupby("type")["price"].transform(
        lambda s: pd.qcut(s, q=5, labels=False, duplicates="drop")
    )
    if price_bins.isna().any():
        raise ValueError("Cannot form price strata; inspect training price distribution")
    strat_key = temp["type"].astype(str) + "_" + price_bins.astype(str)
    if strat_key.value_counts().min() < N_SPLITS:
        raise ValueError("A stratum has fewer than 5 samples; agree on CV strategy")
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                         random_state=RANDOM_STATE)
    return list(cv.split(X, strat_key))


def get_branch_data(X, y, folds, branch):
    if branch not in ("Wired", "Wireless"):
        raise ValueError(f"Invalid branch: {branch}")
    positions = np.flatnonzero(X["type"].eq(branch).to_numpy())
    X_branch = X.iloc[positions].reset_index(drop=True)
    y_branch = pd.Series(np.asarray(y)[positions], name="price_usd")
    branch_folds = []
    for train_idx, val_idx in folds:
        local_train = np.flatnonzero(np.isin(positions, train_idx))
        local_val = np.flatnonzero(np.isin(positions, val_idx))
        branch_folds.append((local_train, local_val))
    return X_branch, y_branch, branch_folds


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred),
    }


def evaluate_cv(model, X, y, folds):
    predictions = cross_val_predict(model, X, y, cv=folds, n_jobs=1)
    if predictions.shape != (len(X),) or not np.isfinite(predictions).all():
        raise ValueError("Invalid OOF predictions")
    y_array = np.asarray(y)
    fold_mae = [
        mean_absolute_error(y_array[val_idx], predictions[val_idx])
        for _, val_idx in folds
    ]
    result = calculate_metrics(y_array, predictions)
    result["MAE_CV"] = float(np.mean(fold_mae))
    result["MAE_std"] = float(np.std(fold_mae))
    return result, predictions
