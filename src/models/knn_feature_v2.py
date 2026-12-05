"""Shared FE V2 builders, extracted unchanged from Notebook 03."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler, MinMaxScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.neighbors import KNeighborsRegressor
from sklearn.utils.validation import check_is_fitted
from src.models.knn_experiment import build_knn

FIXED_KNN = {"n_neighbors": 5, "p": 2, "weights": "uniform"}

CODECS_V2 = ["LDAC", "LHDC", "aptX Adaptive", "aptX HD", "aptX", "AAC"]
CODEC_COLUMNS_V2 = ["has_" + c.lower().replace(" ", "_") for c in CODECS_V2]
REFERENCE_YEAR = 2026

def to_numeric_safe(series):
    return pd.to_numeric(series, errors="coerce").astype(float).replace([np.inf, -np.inf], np.nan)

def to_binary_safe(series):
    return (series.astype("string").str.strip().str.lower()
            .map({"true": 1, "false": 0, "1": 1, "0": 0, "1.0": 1, "0.0": 0}).astype(float))

def clean_category(series):
    return series.astype("string").str.strip().fillna("Unknown").replace("", "Unknown").astype(object)

class FeatureCreatorV2(BaseEstimator, TransformerMixin):
    def __init__(self, branch, relative_weight=False, reference_year=2026):
        self.branch = branch
        self.relative_weight = relative_weight
        self.reference_year = reference_year

    def fit(self, X, y=None):
        if self.relative_weight:
            w = to_numeric_safe(X["weight_g"])
            w = w.where(w > 0)
            groups = clean_category(X["form_factor"])
            medians = w.groupby(groups).median()
            self.weight_medians_ = medians.where(medians > 0).dropna().to_dict()
            global_median = w.median()
            self.global_weight_median_ = float(global_median) if pd.notna(global_median) and np.isfinite(global_median) and global_median > 0 else 1.0
        self.is_fitted_ = True
        return self

    def transform(self, X):
        check_is_fitted(self, "is_fitted_")
        X = X.copy()
        for c in ["freq_low_hz", "freq_high_hz", "impedance_ohm", "cable_length_m", "weight_g", "warranty_yrs", "battery_hrs", "release_year", "review_count"]:
            X[c] = to_numeric_safe(X[c])
        X["log_impedance"] = np.log1p(X["impedance_ohm"].where(X["impedance_ohm"] >= 0))
        bandwidth = X["freq_high_hz"] - X["freq_low_hz"]
        X["freq_bandwidth_hz"] = bandwidth.where(bandwidth >= 0)
        X["log_review_count"] = np.log1p(X["review_count"].where(X["review_count"] >= 0))
        X["product_age"] = self.reference_year - X["release_year"]
        X["is_open"] = (X["open_closed"].astype("string").str.strip().str.lower()
                        .map({"open": 1, "closed": 0}).astype(float))
        for c in ["foldable", "noise_cancellation"]:
            X[c] = to_binary_safe(X[c])
        for c in ["driver_type", "form_factor", "brand", "charging_port"]:
            X[c] = clean_category(X[c])
        if self.relative_weight:
            group_median = X["form_factor"].map(self.weight_medians_).fillna(self.global_weight_median_).astype(float)
            X["relative_weight"] = X["weight_g"].where(X["weight_g"] > 0) / group_median
        if self.branch == "Wireless":
            tokens = X["codecs"].fillna("").astype(str).map(lambda s: {v.strip().lower() for v in s.split(",") if v.strip()})
            for codec, col in zip(CODECS_V2, CODEC_COLUMNS_V2):
                X[col] = tokens.map(lambda t: int(codec.lower() in t)).astype(float)
            X["codec_count"] = X[CODEC_COLUMNS_V2].sum(axis=1).astype(float)
            X["codecs_category"] = clean_category(X["codecs"])
            bt = X["bt_version"].astype("string")
            version = bt.str.extract(r"(\d+\.\d+)")[0]
            X["bt_version_num"] = to_numeric_safe(version)
            X["bt_version_category"] = clean_category(version)
            X["has_multipoint"] = bt.str.contains("Multipoint", case=False, na=False).astype(float)
            water = X["water_rating"].astype("string").str.strip().str.upper()
            ip = water.str.extract(r"^IP([0-6X])([0-9])$")
            X["has_ip_rating"] = ip[1].notna().astype(float)
            X["water_level"] = to_numeric_safe(ip[1]).fillna(0)  # V1 sentinel, không suy diễn mức bảo vệ
            X["dust_rating_reported"] = ip[0].isin(list("0123456")).astype(float)
            X["water_rating_category"] = water.where(ip[1].notna(), "Unknown").astype(object)
        return X


DEFAULT_CONFIG_V2 = {
    "scaler": "robust", "log_impedance": True, "add_bandwidth": False,
    "add_reviews": False, "add_brand": False, "feature_weight": 1.0,
    "log_target": False, "codec_multi": True, "relative_weight": False,
    "codec_count": False, "product_age": False, "bt_encoding": "numeric",
    "water_encoding": "numeric", "drop_features": []
}
DROP_CANDIDATES = {
    "Wired": ["cable_length_m", "weight_g", "warranty_yrs", "freq_low_hz", "form_factor"],
    "Wireless": ["water_rating", "bt_version", "charging_port", "codecs", "weight_g"]
}
DROP_GROUPS = {
    "water_rating": ["water_level", "has_ip_rating", "dust_rating_reported", "water_rating_category"],
    "bt_version": ["bt_version_num", "bt_version_category", "has_multipoint"],
    "codecs": [*CODEC_COLUMNS_V2, "codecs_category", "codec_count"],
    "weight_g": ["weight_g", "relative_weight"],
    "form_factor": ["form_factor", "relative_weight"],
    "freq_low_hz": ["freq_low_hz", "freq_bandwidth_hz"]
}

def normalize_config(options):
    if not isinstance(options, dict):
        raise TypeError("FE options must be a dictionary")
    unknown = set(options) - set(DEFAULT_CONFIG_V2)
    if unknown:
        raise ValueError(f"Unknown FE options: {unknown}")
    cfg = {**DEFAULT_CONFIG_V2, **options}
    if not isinstance(cfg["drop_features"], (list, tuple)) or not all(isinstance(f, str) for f in cfg["drop_features"]):
        raise ValueError("drop_features must be a list of feature names")
    cfg["drop_features"] = sorted(set(cfg["drop_features"]))
    return cfg

def valid_config(branch, cfg):
    dropped = set(cfg["drop_features"])
    if branch not in DROP_CANDIDATES or not dropped.issubset(DROP_CANDIDATES[branch]):
        return False
    boolean_options = ["log_impedance", "add_bandwidth", "add_reviews", "add_brand",
                       "log_target", "codec_multi", "relative_weight", "codec_count", "product_age"]
    if any(not isinstance(cfg[k], bool) for k in boolean_options):
        return False
    weight = cfg["feature_weight"]
    if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not np.isfinite(weight) or weight <= 0:
        return False
    if cfg["scaler"] not in {"robust", "standard", "minmax"}:
        return False
    if cfg["bt_encoding"] not in {"numeric", "onehot"} or cfg["water_encoding"] not in {"numeric", "onehot"}:
        return False
    if cfg["relative_weight"] and dropped & {"weight_g", "form_factor"}:
        return False
    if cfg["codec_count"] and (branch == "Wired" or "codecs" in dropped):
        return False
    return True

def build_knn_v2(branch, options=None, n_neighbors=5, p=2, weights="uniform"):
    cfg = normalize_config(options or {})
    if not valid_config(branch, cfg):
        raise ValueError(f"Invalid {branch} config: {cfg}")
    if branch == "Wired":
        num = ["freq_low_hz", "freq_high_hz", "log_impedance" if cfg["log_impedance"] else "impedance_ohm",
               "cable_length_m", "weight_g", "warranty_yrs"]
        cat = ["driver_type", "form_factor"]
        binary = ["is_open", "foldable"]
        weighted_names = {"driver_type"}
    else:
        num = ["freq_high_hz", "weight_g", "warranty_yrs", "battery_hrs", "bt_version_num", "water_level"]
        cat = ["form_factor", "charging_port"]
        binary = ["noise_cancellation", "is_open", "has_multipoint", "has_ip_rating", "dust_rating_reported"]
        if cfg["codec_multi"]:
            binary += CODEC_COLUMNS_V2
        else:
            cat.append("codecs_category")
        if cfg["bt_encoding"] == "onehot":
            num.remove("bt_version_num")
            cat.append("bt_version_category")
        if cfg["water_encoding"] == "onehot":
            num.remove("water_level")
            binary.remove("has_ip_rating")
            binary.remove("dust_rating_reported")
            cat.append("water_rating_category")
        weighted_names = {"noise_cancellation", "codecs_category", *CODEC_COLUMNS_V2}
    if cfg["add_bandwidth"]:
        num.remove("freq_high_hz")
        num.append("freq_bandwidth_hz")
    for flag, col in [("add_reviews", "log_review_count"), ("relative_weight", "relative_weight"), ("product_age", "product_age"), ("codec_count", "codec_count")]:
        if cfg[flag]:
            num.append(col)
    if cfg["add_brand"]:
        cat.append("brand")
    removed = {col for feature in cfg["drop_features"] for col in DROP_GROUPS.get(feature, [feature])}
    num = [c for c in num if c not in removed]
    cat = [c for c in cat if c not in removed]
    binary = [c for c in binary if c not in removed]
    scaler = {"robust": RobustScaler, "standard": StandardScaler, "minmax": MinMaxScaler}[cfg["scaler"]]()
    numeric_pipe = Pipeline([("imputer", SimpleImputer(strategy="median", keep_empty_features=True)), ("scaler", scaler)])
    def cat_pipe():
        return Pipeline([("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
                         ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    def bin_pipe():
        return SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    groups = [("num", numeric_pipe, num),
              ("weighted_cat", cat_pipe(), [c for c in cat if c in weighted_names]),
              ("cat", cat_pipe(), [c for c in cat if c not in weighted_names]),
              ("bin", bin_pipe(), [c for c in binary if c not in weighted_names]),
              ("weighted_bin", bin_pipe(), [c for c in binary if c in weighted_names])]
    transformers = [g for g in groups if g[2]]
    assert transformers
    tw = {name: cfg["feature_weight"] for name, _, _ in transformers if name.startswith("weighted_")}
    preprocessor = Pipeline([
        ("create", FeatureCreatorV2(branch, relative_weight=cfg["relative_weight"], reference_year=REFERENCE_YEAR)),
        ("encode_scale", ColumnTransformer(transformers, transformer_weights=tw, remainder="drop", sparse_threshold=0))
    ])
    knn = KNeighborsRegressor(n_neighbors=n_neighbors, p=p, metric="minkowski", weights=weights)
    regressor = TransformedTargetRegressor(regressor=knn, func=np.log1p, inverse_func=np.expm1) if cfg["log_target"] else knn
    return Pipeline([("features", preprocessor), ("knn", regressor)])


def build_selected_model(branch, selection, knn_params=None):
    params = dict(FIXED_KNN if knn_params is None else knn_params)
    if selection["builder"] == "v2":
        return build_knn_v2(branch, selection["options"], **params)
    if selection["builder"] == "legacy":
        return build_knn(branch, **params, **selection["options"])
    raise ValueError(f"Unknown builder: {selection['builder']}")
