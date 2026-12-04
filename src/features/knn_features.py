"""Type-specific preprocessing factories for KNN regression."""

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    RobustScaler,
    StandardScaler,
    MinMaxScaler,
    OneHotEncoder,
    FunctionTransformer,
)

CODECS = [
    "LDAC", "LHDC", "aptX Adaptive", "aptX HD", "aptX", "AAC"
]
CODEC_COLUMNS = [
    "has_" + codec.lower().replace(" ", "_") for codec in CODECS
]


def binary_to_int(series):
    """Handle actual bools and common CSV strings without bool('False')."""
    values = series.astype("string").str.strip().str.lower()
    result = values.map({"true": 1, "false": 0, "1": 1, "0": 0,
                         "1.0": 1, "0.0": 0})
    if result.isna().any():
        raise ValueError(f"Invalid binary values in {series.name}")
    return result.astype(int)


def wired_features(X):
    X = X.copy()
    X["log_impedance"] = np.log1p(X["impedance_ohm"])
    X["is_open"] = (X["open_closed"] == "Open").astype(int)
    X["foldable"] = binary_to_int(X["foldable"])
    return X


def wireless_features(X):
    X = X.copy()
    X["is_open"] = (X["open_closed"] == "Open").astype(int)
    X["noise_cancellation"] = binary_to_int(X["noise_cancellation"])

    # Exact token matching: aptX is different from aptX HD / Adaptive.
    parsed_codecs = (
        X["codecs"].astype("string").fillna("").str.split(",")
        .map(lambda values: {v.strip() for v in values})
    )
    for codec, col in zip(CODECS, CODEC_COLUMNS):
        X[col] = parsed_codecs.map(lambda values: int(codec in values))

    bt = X["bt_version"].astype("string")
    X["bt_version_num"] = pd.to_numeric(
        bt.str.extract(r"(\d+\.\d+)")[0], errors="coerce"
    ).astype(float)
    X["has_multipoint"] = bt.str.contains(
        "Multipoint", case=False, na=False
    ).astype(int)

    # Missing IP information is not proof of no water/dust protection.
    ip = X["water_rating"].astype("string").str.extract(
        r"^IP([0-6X])([0-9])$"
    )
    X["has_ip_rating"] = ip[1].notna().astype(int)
    X["water_level"] = pd.to_numeric(ip[1], errors="coerce").fillna(0).astype(float)
    X["dust_rating_reported"] = ip[0].isin(list("0123456")).astype(int)
    return X


def create_features(X, branch, add_bandwidth=False, add_reviews=False):
    if branch == "Wired":
        X = wired_features(X)
    elif branch == "Wireless":
        X = wireless_features(X)
    else:
        raise ValueError(f"Invalid branch: {branch}")

    if add_bandwidth:
        X["freq_bandwidth_hz"] = X["freq_high_hz"] - X["freq_low_hz"]
    if add_reviews:
        X["log_review_count"] = np.log1p(X["review_count"])
    return X


def build_preprocessor(
    branch,
    scaler="robust",
    log_impedance=True,
    codec_multi=True,
    add_bandwidth=False,
    add_reviews=False,
    add_brand=False,
    feature_weight=1.0,
):
    scalers = {
        "robust": RobustScaler(),
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
    }
    if scaler not in scalers:
        raise ValueError(f"Unknown scaler: {scaler}")
    if not np.isfinite(feature_weight) or feature_weight < 0:
        raise ValueError("feature_weight must be finite and nonnegative")

    focus_cat = []
    focus_bin = []

    if branch == "Wired":
        numeric = [
            "freq_low_hz", "freq_high_hz",
            "log_impedance" if log_impedance else "impedance_ohm",
            "cable_length_m", "weight_g", "warranty_yrs",
        ]
        categorical = ["form_factor"]
        binary = ["is_open", "foldable"]
        focus_cat = ["driver_type"]
    elif branch == "Wireless":
        numeric = [
            "freq_high_hz", "weight_g", "warranty_yrs", "battery_hrs",
            "bt_version_num", "water_level",
        ]
        categorical = ["form_factor", "charging_port"]
        binary = ["is_open", "has_multipoint", "has_ip_rating", "dust_rating_reported"]
        focus_bin = ["noise_cancellation"]
        if codec_multi:
            focus_bin += CODEC_COLUMNS
        else:
            focus_cat = ["codecs"]
    else:
        raise ValueError(f"Invalid branch: {branch}")

    # Optional switches for future experiments; off by default.
    if add_bandwidth:
        numeric.remove("freq_high_hz")
        numeric.append("freq_bandwidth_hz")
    if add_reviews:
        numeric.append("log_review_count")
    if add_brand:
        categorical.append("brand")

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", scalers[scaler]),
    ])

    def make_encoder():
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    transformers = [
        ("num", numeric_pipeline, numeric),
        ("cat", make_encoder(), categorical),
        ("bin", "passthrough", binary),
    ]
    weights = {}
    if focus_cat:
        transformers.append(("focus_cat", make_encoder(), focus_cat))
        weights["focus_cat"] = feature_weight
    if focus_bin:
        transformers.append(("focus_bin", "passthrough", focus_bin))
        weights["focus_bin"] = feature_weight

    return Pipeline([
        ("create", FunctionTransformer(
            create_features,
            validate=False,
            kw_args={
                "branch": branch,
                "add_bandwidth": add_bandwidth,
                "add_reviews": add_reviews,
            },
        )),
        ("encode_scale", ColumnTransformer(
            transformers,
            remainder="drop",
            transformer_weights=weights,
        )),
    ])
