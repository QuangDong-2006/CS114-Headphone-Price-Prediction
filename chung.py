"""Đọc dữ liệu, phân hoạch, tiền xử lý và đánh giá dùng chung cho các notebook.

Các phép làm sạch trước khi chia chỉ dùng quy tắc cố định theo từng dòng.
Thống kê điền thiếu, chuẩn hóa và mã hóa chỉ được học trong pipeline của fold.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
import json
import platform
import re
import time
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
RAW_DATA_PATH = RAW_DATA_DIR / "earbuds_raw.csv"
CLEAN_DATA_PATH = DATA_DIR / "earbuds_clean.csv"
ABT_DATA_PATH = DATA_DIR / "abt_gia.csv"
SPLIT_MANIFEST_PATH = DATA_DIR / "split_manifest.json"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "bao_cao"

TARGET_COLUMN = "Price (USD)"
GROUP_COLUMN = "product_group_id"
RANDOM_STATE = 42
RAW_COLUMNS = [
    "ID", "Brand", "Model", "Type", "Connectivity", "Driver Type",
    "Freq Low (Hz)", "Freq High (Hz)", "Impedance (Ω)", "Sensitivity (dB)",
    "THD (%)", "Cable Length (m)", "Weight (g)", "Microphone",
    "Noise Cancellation", "Foldable", "Battery (hrs)", "BT Version",
    "Codecs", "Charging Port", "Water Rating", "Color", "Price (USD)",
    "Release Year", "Warranty (yrs)", "Avg Rating", "Review Count",
    "Primary Use", "Form Factor", "Open/Closed",
]
BOOLEAN_COLUMNS = ["Microphone", "Noise Cancellation", "Foldable"]
NUMERIC_COLUMNS = [
    "Freq Low (Hz)", "Freq High (Hz)", "Impedance (Ω)", "Sensitivity (dB)",
    "THD (%)", "Cable Length (m)", "Weight (g)", "Battery (hrs)",
    TARGET_COLUMN, "Release Year", "Warranty (yrs)", "Avg Rating", "Review Count",
]
EXCLUDED_COLUMNS = [
    "ID", "Model", "Connectivity", TARGET_COLUMN, "Avg Rating", "Review Count",
    "Primary Use", GROUP_COLUMN, "split", "fold",
]
CORE_FEATURE_COLUMNS = [c for c in RAW_COLUMNS if c not in EXCLUDED_COLUMNS]
MODEL_NUMERIC_FEATURES = [
    c for c in NUMERIC_COLUMNS if c in CORE_FEATURE_COLUMNS
] + ["bt_version_num"]
MODEL_CATEGORICAL_FEATURES = [
    "Brand", "Type", "Driver Type", "Charging Port", "Water Rating", "Color",
    "Form Factor", "Open/Closed",
]
# Danh mục cố định theo ý nghĩa giao thức, không học từ toàn bộ CSV.
CODEC_TOKENS = ["SBC", "AAC", "aptX", "aptX HD", "aptX Adaptive", "LDAC", "LHDC"]
CODEC_FEATURES = ["codec_" + re.sub(r"\s+", "_", c.casefold()) for c in CODEC_TOKENS]
MODEL_BINARY_FEATURES = BOOLEAN_COLUMNS + ["has_multipoint"] + CODEC_FEATURES + [
    "codec_unknown", "codecs_missing",
]
GROUP_NORMALIZATION = "Unicode NFC + strip + collapse whitespace + casefold; JSON [Brand, Model]"


def _text(value, *, casefold=False):
    if pd.isna(value):
        return np.nan
    cleaned = unicodedata.normalize("NFC", str(value))
    cleaned = re.sub(r"[\ufeff\u200b\u200c\u200d]", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if not cleaned:
        return np.nan
    return cleaned.casefold() if casefold else cleaned


def _boolean(value):
    if pd.isna(value):
        return np.nan
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    key = str(value).strip().casefold()
    return {"true": 1.0, "false": 0.0, "1": 1.0, "0": 0.0,
            "1.0": 1.0, "0.0": 0.0}.get(key, np.nan)


def _apply_fixed_numeric_rules(frame, record=None):
    """Dùng cùng luật theo dòng cho dữ liệu sạch và đầu vào dự đoán."""
    nonnegative = [c for c in NUMERIC_COLUMNS
                   if c in frame and c not in [TARGET_COLUMN, "Sensitivity (dB)"]]
    for column in nonnegative:
        invalid = frame[column].lt(0)
        frame.loc[invalid, column] = np.nan
        if record is not None:
            record(f"negative:{column}", "sai_gia_tri_thanh_thieu", invalid.sum(), invalid.sum())
    if {"Freq Low (Hz)", "Freq High (Hz)"} <= set(frame.columns):
        invalid = frame["Freq Low (Hz)"].ge(frame["Freq High (Hz)"])
        frame.loc[invalid, ["Freq Low (Hz)", "Freq High (Hz)"]] = np.nan
        if record is not None:
            record("frequency_order", "sai_gia_tri_thanh_thieu", invalid.sum(), invalid.sum() * 2)
    for column in ["Release Year", "Review Count"]:
        if column in frame:
            invalid = frame[column].notna() & frame[column].mod(1).ne(0)
            frame.loc[invalid, column] = np.nan
            if record is not None:
                record(f"integer:{column}", "sai_gia_tri_thanh_thieu", invalid.sum(), invalid.sum())
    return frame


def sha256_file(path):
    """Hash byte của file; dùng kiểm tra CSV gốc không bị thay đổi."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_dataframe(frame):
    """Hash nội dung, cột và thứ tự dòng với cách ghi CSV cố định."""
    content = frame.to_csv(index=False, lineterminator="\n", float_format="%.12g")
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def environment_versions():
    packages = ["numpy", "pandas", "scikit-learn", "scipy", "joblib", "matplotlib",
                "seaborn", "nbformat", "nbclient", "ipykernel", "jupyterlab", "streamlit"]
    return {"python": platform.python_version(), **{name: version(name) for name in packages}}


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records")
    raise TypeError(f"Không thể ghi JSON cho kiểu {type(value).__name__}")


def luu_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2,
                               default=_json_default, allow_nan=False) + "\n", encoding="utf-8")
    return path


def doc_du_lieu_tho(path=RAW_DATA_PATH):
    """Ô rỗng là thiếu; chuỗi 'None' của Water Rating vẫn là danh mục."""
    frame = pd.read_csv(path, keep_default_na=False, na_values=[""], dtype={"ID": "string"})
    missing = set(RAW_COLUMNS) - set(frame.columns)
    extra = set(frame.columns) - set(RAW_COLUMNS)
    if missing or extra:
        raise ValueError(f"Schema không khớp. Thiếu: {sorted(missing)}; thừa: {sorted(extra)}")
    return frame.loc[:, RAW_COLUMNS]


def lam_sach(raw):
    """Trả (dữ liệu sạch, nhật ký quy tắc, dòng thuộc nhóm cần xác minh).

    Không điền median, lọc IQR, scale hoặc mã hóa bằng thống kê toàn bộ dữ liệu.
    """
    missing = set(RAW_COLUMNS) - set(raw.columns)
    if missing:
        raise ValueError(f"Thiếu cột thô: {sorted(missing)}")
    data = raw.loc[:, RAW_COLUMNS].copy(deep=True)
    audit = []

    def record(rule, action, rows=0, cells=0, detail=""):
        audit.append({"rule": rule, "action": action, "affected_rows": int(rows),
                      "affected_cells": int(cells), "detail": detail})

    record("input", "ghi_nhan", len(data), 0, f"{len(data)} dòng, {len(RAW_COLUMNS)} cột")
    for column in data.columns:
        if column not in NUMERIC_COLUMNS + BOOLEAN_COLUMNS:
            before = data[column].astype("string").fillna("<MISSING>")
            after = data[column].map(_text)
            changed = before.ne(after.astype("string").fillna("<MISSING>"))
            data[column] = after
            record(f"text:{column}", "chuan_hoa", changed.sum(), changed.sum())

    # Cùng phép chuẩn hóa sẽ được dùng trong FeatureBuilder khi dự đoán.
    before = data["Brand"].astype("string")
    data["Brand"] = data["Brand"].map(lambda value: _text(value, casefold=True))
    changed = before.fillna("<MISSING>").ne(data["Brand"].astype("string").fillna("<MISSING>"))
    record("brand_casefold", "chuan_hoa", changed.sum(), changed.sum(), "Tên chuẩn giữ dạng chữ thường")

    data["ID"] = data["ID"].astype("string")
    if data["ID"].isna().any() or data["ID"].duplicated().any():
        raise ValueError("ID phải có giá trị và duy nhất để truy vết/phân hoạch.")

    for column in NUMERIC_COLUMNS:
        before = data[column]
        converted = pd.to_numeric(before, errors="coerce").astype(float)
        converted = converted.where(np.isfinite(converted), np.nan)
        invalid = before.notna() & converted.isna()
        data[column] = converted
        record(f"numeric:{column}", "sai_dinh_dang_thanh_thieu", invalid.sum(), invalid.sum())
    for column in BOOLEAN_COLUMNS:
        invalid = data[column].notna() & data[column].map(_boolean).isna()
        data[column] = data[column].map(_boolean).astype(float)
        record(f"boolean:{column}", "sai_dinh_dang_thanh_thieu", invalid.sum(), invalid.sum())

    bad_target = data[TARGET_COLUMN].isna() | data[TARGET_COLUMN].le(0)
    record("target_invalid", "bo_dong", bad_target.sum(), 0, "Không điền khuyết giá")
    data = data.loc[~bad_target].copy()

    _apply_fixed_numeric_rules(data, record=record)

    duplicate = data.drop(columns="ID").duplicated(keep="first")
    record("exact_duplicate_except_id", "bo_dong", duplicate.sum(), 0)
    data = data.loc[~duplicate].copy()
    keys = []
    for brand, model, row_id in data[["Brand", "Model", "ID"]].itertuples(index=False, name=None):
        pair = [_text(brand, casefold=True), _text(model, casefold=True)]
        # Không gom các bản ghi thiếu định danh thành một nhóm khổng lồ.
        key = ["missing_identifier", str(row_id), "row"] if any(pd.isna(v) for v in pair) else pair
        keys.append(json.dumps(key, ensure_ascii=False, separators=(",", ":")))
    data[GROUP_COLUMN] = keys
    data = data.sort_values("ID", kind="stable").reset_index(drop=True)
    sizes = data.groupby(GROUP_COLUMN, sort=False).size()
    repeated = sizes[sizes.gt(1)].index
    suspicious = data.loc[data[GROUP_COLUMN].isin(repeated)].copy()
    suspicious["group_size"] = suspicious[GROUP_COLUMN].map(sizes).astype(int)
    price_levels = data.groupby(GROUP_COLUMN, sort=False)[TARGET_COLUMN].nunique()
    suspicious["n_distinct_prices"] = suspicious[GROUP_COLUMN].map(price_levels).astype(int)
    record("same_brand_model", "giu_de_xac_minh", len(suspicious), 0,
           f"{len(repeated)} nhóm lặp; không tự gộp/xóa")
    record("output", "ghi_nhan", len(data), 0, f"{len(data)} dòng sau làm sạch")
    return data, pd.DataFrame(audit), suspicious.reset_index(drop=True)


def tao_phan_hoach(clean, *, test_size=0.2, n_splits=5, random_state=RANDOM_STATE):
    """Chia theo nhóm, khóa fold; không đọc giá để chọn phân hoạch."""
    data = clean.sort_values("ID", kind="stable").reset_index(drop=True).copy()
    if data["ID"].isna().any() or data["ID"].duplicated().any():
        raise ValueError("ID phải duy nhất và đầy đủ.")
    if data[GROUP_COLUMN].isna().any():
        raise ValueError("Khóa nhóm không được thiếu.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(data, groups=data[GROUP_COLUMN]))
    data["split"] = "test"
    data.loc[train_idx, "split"] = "train"
    data["fold"] = -1
    train = data.loc[train_idx].copy()
    folds = GroupKFold(n_splits=n_splits)
    for fold, (_, validation_idx) in enumerate(folds.split(train, groups=train[GROUP_COLUMN])):
        data.loc[train.index[validation_idx], "fold"] = fold
    data["fold"] = data["fold"].astype(int)
    parts = doc_phan_hoach(data)
    manifest = {
        "protocol_version": 1, "random_state": random_state,
        "holdout_method": "GroupShuffleSplit", "test_size_groups": test_size,
        "cv_method": "GroupKFold", "n_splits": n_splits,
        "group_column": GROUP_COLUMN, "group_normalization": GROUP_NORMALIZATION,
        "target_column": TARGET_COLUMN, "target_unit": "USD",
        "input_columns": CORE_FEATURE_COLUMNS, "excluded_columns": EXCLUDED_COLUMNS,
        "n_rows": len(data), "n_groups": data[GROUP_COLUMN].nunique(),
        "n_train": len(train_idx), "n_test": len(test_idx),
        "test_row_fraction": len(test_idx) / len(data),
        "n_train_groups": parts["groups_train"].nunique(),
        "n_test_groups": parts["groups_test"].nunique(),
        "folds": [{"fold": fold, "n_train": len(tr), "n_valid": len(va),
                   "n_train_groups": parts["groups_train"].iloc[tr].nunique(),
                   "n_valid_groups": parts["groups_train"].iloc[va].nunique()}
                  for fold, (tr, va) in enumerate(parts["cv"])],
        "clean_data_sha256": sha256_dataframe(clean),
        "abt_data_sha256": sha256_dataframe(data),
        "raw_file_sha256": sha256_file(RAW_DATA_PATH) if RAW_DATA_PATH.exists() else None,
        "environment": environment_versions(),
        "assignments": data[["ID", GROUP_COLUMN, "split", "fold"]].to_dict("records"),
    }
    return data, manifest


def doc_phan_hoach(abt):
    """Dựng X/y/CV theo đúng ID đã lưu; kiểm tra giao nhóm trước khi trả."""
    required = set(CORE_FEATURE_COLUMNS + ["ID", TARGET_COLUMN, GROUP_COLUMN, "split", "fold"])
    missing = required - set(abt.columns)
    if missing:
        raise ValueError(f"ABT thiếu cột: {sorted(missing)}")
    data = abt.copy().sort_values("ID", kind="stable").reset_index(drop=True)
    if data["ID"].isna().any() or data["ID"].duplicated().any():
        raise ValueError("ID của ABT phải có giá trị và duy nhất.")
    if data[GROUP_COLUMN].isna().any() or not set(data["split"].unique()) <= {"train", "test"}:
        raise ValueError("Khóa nhóm hoặc nhãn split không hợp lệ.")
    if data.groupby(GROUP_COLUMN)["split"].nunique().gt(1).any():
        raise ValueError("Một nhóm xuất hiện ở cả train và test.")
    folds = pd.to_numeric(data["fold"], errors="coerce")
    if folds.isna().any() or folds.mod(1).ne(0).any():
        raise ValueError("Fold phải là số nguyên.")
    data["fold"] = folds.astype(int)
    train = data.loc[data["split"].eq("train")].reset_index(drop=True)
    test = data.loc[data["split"].eq("test")].reset_index(drop=True)
    if train.empty or test.empty or test["fold"].ne(-1).any():
        raise ValueError("Cần train/test không rỗng và fold test = -1.")
    levels = sorted(train["fold"].unique().tolist())
    if len(levels) < 2 or levels != list(range(len(levels))):
        raise ValueError("Fold train phải liên tiếp từ 0, có ít nhất hai fold.")
    if train.groupby(GROUP_COLUMN)["fold"].nunique().gt(1).any():
        raise ValueError("Một nhóm train xuất hiện ở nhiều fold validation.")
    cv = []
    for fold in levels:
        tr = np.flatnonzero(train["fold"].ne(fold).to_numpy())
        va = np.flatnonzero(train["fold"].eq(fold).to_numpy())
        if set(train.iloc[tr][GROUP_COLUMN]) & set(train.iloc[va][GROUP_COLUMN]):
            raise ValueError("Giao nhóm train/validation.")
        cv.append((tr, va))
    return {
        "train": train, "test": test,
        "X_train": train[CORE_FEATURE_COLUMNS].copy(), "y_train": train[TARGET_COLUMN].copy(),
        "groups_train": train[GROUP_COLUMN].copy(),
        "X_test": test[CORE_FEATURE_COLUMNS].copy(), "y_test": test[TARGET_COLUMN].copy(),
        "groups_test": test[GROUP_COLUMN].copy(), "cv": cv,
    }


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Biến đổi cố định theo dòng; không học thống kê hoặc nhìn vào y."""

    def fit(self, X, y=None):
        self._validate_frame(X)
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.is_fitted_ = True
        return self

    @staticmethod
    def _validate_frame(X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Đầu vào phải là DataFrame có tên cột gốc.")
        missing = set(CORE_FEATURE_COLUMNS) - set(X.columns)
        if missing:
            raise ValueError(f"Thiếu đầu vào mô hình: {sorted(missing)}")

    def transform(self, X):
        check_is_fitted(self, "is_fitted_")
        self._validate_frame(X)
        result = pd.DataFrame(index=X.index)
        for column in MODEL_NUMERIC_FEATURES:
            if column == "bt_version_num":
                continue
            numeric = pd.to_numeric(X[column], errors="coerce").astype(float)
            result[column] = numeric.where(np.isfinite(numeric), np.nan)
        _apply_fixed_numeric_rules(result)
        for column in MODEL_CATEGORICAL_FEATURES:
            result[column] = X[column].map(_text).astype(object)
        result["Brand"] = X["Brand"].map(lambda value: _text(value, casefold=True)).astype(object)
        kind = X["Type"].map(lambda value: _text(value, casefold=True))
        result["Type"] = kind.map({"wired": "Wired", "wireless": "Wireless"}).where(
            kind.isin(["wired", "wireless"]), result["Type"])
        wired = kind.eq("wired")
        wireless = kind.eq("wireless")
        result.loc[wired, "Battery (hrs)"] = 0.0
        result.loc[wireless, "Cable Length (m)"] = 0.0
        result.loc[wired, "Charging Port"] = "not_applicable"
        for column in BOOLEAN_COLUMNS:
            result[column] = X[column].map(_boolean).astype(float)

        bt_text = X["BT Version"].map(_text).astype("string")
        bt_number = bt_text.str.extract(r"(?<![\d.])(\d+\.\d+)(?![\d.])", expand=False)
        result["bt_version_num"] = pd.to_numeric(bt_number, errors="coerce").astype(float)
        result["has_multipoint"] = bt_text.str.contains("multipoint", case=False, na=False).astype(float)
        result.loc[result["bt_version_num"].isna(), "has_multipoint"] = np.nan
        result.loc[wired, ["bt_version_num", "has_multipoint"]] = 0.0

        lookup = {token.casefold(): feature for token, feature in zip(CODEC_TOKENS, CODEC_FEATURES)}
        codec_values = {feature: [] for feature in CODEC_FEATURES + ["codec_unknown", "codecs_missing"]}
        for value, is_wired in zip(X["Codecs"], wired):
            row = dict.fromkeys(codec_values, 0.0)
            if not is_wired:
                text = _text(value)
                if pd.isna(text):
                    row["codecs_missing"] = 1.0
                else:
                    for token in text.split(","):
                        key = str(_text(token, casefold=True))
                        if key in lookup:
                            row[lookup[key]] = 1.0
                        elif key != "nan":
                            row["codec_unknown"] = 1.0
            for feature in codec_values:
                codec_values[feature].append(row[feature])
        for column, values in codec_values.items():
            result[column] = values
        return result.loc[:, self.get_feature_names_out()]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(MODEL_NUMERIC_FEATURES + MODEL_BINARY_FEATURES + MODEL_CATEGORICAL_FEATURES,
                          dtype=object)


def tao_preprocessor(scale_numeric=True):
    """Pipeline nhận schema gốc; mọi thống kê được fit trong fold train."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median", add_indicator=False,
                                               keep_empty_features=True))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    columns = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), MODEL_NUMERIC_FEATURES),
        ("binary", SimpleImputer(strategy="constant", fill_value=0, add_indicator=False,
                                 keep_empty_features=True), MODEL_BINARY_FEATURES),
        # Tạo cờ cho mọi cột: vẫn nhận biết thiếu mới xuất hiện ở inference.
        ("missing", MissingIndicator(features="all", error_on_new=False),
         MODEL_NUMERIC_FEATURES + MODEL_BINARY_FEATURES),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown",
                                      keep_empty_features=True)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), MODEL_CATEGORICAL_FEATURES),
    ], remainder="drop", verbose_feature_names_out=True)
    return Pipeline([("build_features", FeatureBuilder()), ("columns", columns)])


class BrandMedianRegressor(RegressorMixin, BaseEstimator):
    """Trung vị theo Brand; hãng chưa gặp dùng trung vị train của fold."""

    def fit(self, X, y):
        if not isinstance(X, pd.DataFrame) or "Brand" not in X:
            raise ValueError("Cần DataFrame có cột Brand.")
        target = np.asarray(y, dtype=float).reshape(-1)
        if len(X) != len(target) or not np.isfinite(target).all():
            raise ValueError("X/y không khớp hoặc y không hữu hạn.")
        self.global_median_ = float(np.median(target))
        brands = X["Brand"].map(lambda value: _text(value, casefold=True))
        local = pd.DataFrame({"Brand": brands.to_numpy(), "y": target})
        self.brand_medians_ = local.groupby("Brand")["y"].median().to_dict()
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def predict(self, X):
        check_is_fitted(self, "brand_medians_")
        return X["Brand"].map(lambda value: _text(value, casefold=True)).map(
            self.brand_medians_).fillna(self.global_median_).to_numpy(dtype=float)


def tinh_thang_do(y, y_pred):
    true = np.asarray(y, dtype=float).reshape(-1)
    predicted = np.asarray(y_pred, dtype=float).reshape(-1)
    if len(true) != len(predicted) or len(true) == 0:
        raise ValueError("Giá thật và dự đoán phải cùng số mẫu, không rỗng.")
    if not np.isfinite(true).all() or not np.isfinite(predicted).all():
        raise ValueError("Thang đo yêu cầu giá thật và dự đoán hữu hạn.")
    return {"rmse_usd": float(np.sqrt(mean_squared_error(true, predicted))),
            "mae_usd": float(mean_absolute_error(true, predicted)),
            "r2": float(r2_score(true, predicted)) if len(true) > 1 else np.nan}


def danh_gia_cv(estimator, X, y, cv, *, model_name=None, experiment_id=None,
                ids=None, groups=None):
    """Clone, fit trong từng fold; trả (bảng fold, dự đoán OOF), không mở test."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X cần là DataFrame.")
    target = np.asarray(y, dtype=float).reshape(-1)
    if len(X) != len(target) or not np.isfinite(target).all():
        raise ValueError("X/y không khớp hoặc y không hữu hạn.")
    row_ids = np.asarray(X.index.astype(str) if ids is None else ids)
    group_values = None if groups is None else np.asarray(groups)
    if len(row_ids) != len(X) or (group_values is not None and len(group_values) != len(X)):
        raise ValueError("ID/nhóm không khớp số dòng X.")
    splits = list(cv)
    counts = np.zeros(len(X), dtype=int)
    prediction = np.full(len(X), np.nan)
    assignments = np.full(len(X), -1, dtype=int)
    results = []
    for fold, (train_indices, valid_indices) in enumerate(splits):
        train_indices = np.asarray(train_indices, dtype=int)
        valid_indices = np.asarray(valid_indices, dtype=int)
        if not len(train_indices) or not len(valid_indices):
            raise ValueError("Mỗi fold phải có train và validation.")
        if np.intersect1d(train_indices, valid_indices).size:
            raise ValueError("Chỉ số train và validation giao nhau.")
        if min(train_indices.min(), valid_indices.min()) < 0 or max(train_indices.max(), valid_indices.max()) >= len(X):
            raise ValueError("Chỉ số CV ngoài phạm vi.")
        if group_values is not None and set(group_values[train_indices]) & set(group_values[valid_indices]):
            raise ValueError("Có nhóm chung giữa train và validation.")
        fitted = clone(estimator)
        start = time.perf_counter()
        fitted.fit(X.iloc[train_indices], target[train_indices])
        fit_seconds = time.perf_counter() - start
        train_pred = fitted.predict(X.iloc[train_indices])
        start = time.perf_counter()
        valid_pred = fitted.predict(X.iloc[valid_indices])
        predict_seconds = time.perf_counter() - start
        train_metrics = tinh_thang_do(target[train_indices], train_pred)
        valid_metrics = tinh_thang_do(target[valid_indices], valid_pred)
        results.append({
            "experiment_id": experiment_id or model_name or type(estimator).__name__,
            "model": model_name or type(estimator).__name__, "fold": fold,
            "n_train": len(train_indices), "n_valid": len(valid_indices),
            "rmse_train_usd": train_metrics["rmse_usd"],
            "rmse_valid_usd": valid_metrics["rmse_usd"],
            "mae_valid_usd": valid_metrics["mae_usd"], "r2_valid": valid_metrics["r2"],
            "fit_seconds": fit_seconds, "predict_seconds": predict_seconds,
        })
        prediction[valid_indices] = valid_pred
        assignments[valid_indices] = fold
        np.add.at(counts, valid_indices, 1)
    if not np.all(counts == 1):
        raise ValueError("CV phải cho mỗi dòng đúng một lần validation để tạo OOF.")
    oof = pd.DataFrame({"ID": row_ids, "fold": assignments, "y_true": target, "y_pred": prediction})
    if group_values is not None:
        oof.insert(1, GROUP_COLUMN, group_values)
    oof["model"] = model_name or type(estimator).__name__
    oof["experiment_id"] = experiment_id or model_name or type(estimator).__name__
    return pd.DataFrame(results), oof


def luu_ket_qua(name, estimator, metadata, *, models_dir=MODELS_DIR):
    """Lưu đối tượng đã fit cùng metadata; không tự fit thêm dữ liệu."""
    if Path(name).name != name or not name:
        raise ValueError("Tên artifact không được chứa đường dẫn.")
    directory = Path(models_dir)
    directory.mkdir(parents=True, exist_ok=True)
    model_path = directory / f"{name}.joblib"
    json_path = directory / f"{name}.json"
    joblib.dump(estimator, model_path)
    payload = dict(metadata)
    payload.setdefault("environment", environment_versions())
    payload["artifact"] = model_path.name
    luu_json(json_path, payload)
    return model_path, json_path
