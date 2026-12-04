from __future__ import annotations
import warnings
from typing import Any
import numpy as np
import pandas as pd
from category_encoders import BinaryEncoder, CountEncoder
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (wajib sebelum import IterativeImputer)
from sklearn.feature_selection import (
    RFE, RFECV, SelectFromModel, SelectKBest, f_classif, f_regression,
)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer, MaxAbsScaler, MinMaxScaler, Normalizer, OneHotEncoder,
    OrdinalEncoder, PowerTransformer, QuantileTransformer, RobustScaler,
    StandardScaler, TargetEncoder,
)

from .config import WorkflowType, get_config
from .split import get_cv_splitter


# --------------------------------------------------------------------------
# Helper internal
# --------------------------------------------------------------------------
def _norm(value: Any) -> str:
    """Normalisasi nilai opsi: None -> 'none', selain itu huruf kecil."""
    return "none" if value is None else str(value).lower()


def _unknown_option(name: str, value: Any, options: Any) -> ValueError:
    return ValueError(f"{name}={value!r} tidak valid. Pilihan: {sorted(options)}.")


def _to_object(X: Any) -> pd.DataFrame:
    """Ubah kolom kategorikal ke dtype object dan samakan penanda missing menjadi np.nan.

    Didefinisikan di level modul (bukan lambda) agar pipeline dapat disimpan dengan joblib.
    """
    X = pd.DataFrame(X)
    return X.astype(object).where(X.notna(), np.nan)


def _check_encoding_vs_workflow(cfg: dict[str, Any], workflow: str | None) -> None:
    if _norm(cfg["encoding_method"]) != "target":
        return
    if workflow == "multilabel":
        raise ValueError("TargetEncoder tidak mendukung target multilabel. Gunakan encoding lain.")
    if workflow == "timeseries":
        warnings.warn(
            "TargetEncoder melakukan cross-fitting dengan shuffle, sehingga urutan waktu tidak dijaga "
            "di dalam training set. Pertimbangkan ordinal/count/onehot untuk time series.",
            UserWarning, stacklevel=3,
        )


# --------------------------------------------------------------------------
# Deteksi kolom
# --------------------------------------------------------------------------
def split_columns(
    X: pd.DataFrame, config: dict[str, Any] | None = None
) -> tuple[list[str], list[str]]:
    """Tentukan kolom numerik dan kategorikal.

    Deteksi otomatis: numerik = dtype number; kategorikal = object/category/bool/string.
    Dapat ditimpa lewat config["numeric_columns"] dan config["categorical_columns"].
    Kolom lain (mis. datetime) tidak diproses dan diberi peringatan.
    """
    cfg = get_config(config)
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X harus berupa pandas DataFrame agar kolom dapat dikenali berdasarkan nama.")

    num_o, cat_o = cfg["numeric_columns"], cfg["categorical_columns"]
    auto_num = X.select_dtypes(include="number").columns.tolist()
    auto_cat = X.select_dtypes(include=["object", "category", "bool", "string"]).columns.tolist()

    numeric = list(num_o) if num_o is not None else [c for c in auto_num if c not in set(cat_o or [])]
    categorical = list(cat_o) if cat_o is not None else [c for c in auto_cat if c not in set(num_o or [])]

    missing = (set(numeric) | set(categorical)) - set(X.columns)
    if missing:
        raise KeyError(f"Kolom tidak ada di X: {sorted(missing, key=str)}")
    overlap = set(numeric) & set(categorical)
    if overlap:
        raise ValueError(f"Kolom tidak boleh numerik sekaligus kategorikal: {sorted(overlap, key=str)}")

    ignored = [c for c in X.columns if c not in set(numeric) | set(categorical)]
    if ignored:
        warnings.warn(f"Kolom berikut tidak diproses dan dibuang: {ignored}", UserWarning, stacklevel=2)
    return numeric, categorical


# --------------------------------------------------------------------------
# Komponen: imputer, scaler, encoder
# --------------------------------------------------------------------------
def build_numeric_imputer(config: dict[str, Any] | None = None) -> Any:
    """Buat imputer numerik: mean, median, constant, knn, atau iterative."""
    cfg = get_config(config)
    method = _norm(cfg["numeric_imputer"])
    if method in ("mean", "median"):
        return SimpleImputer(strategy=method, keep_empty_features=True)
    if method == "constant":
        return SimpleImputer(strategy="constant", fill_value=cfg["numeric_fill_value"],
                             keep_empty_features=True)
    if method == "knn":
        return KNNImputer(n_neighbors=cfg["knn_neighbors"], keep_empty_features=True)
    if method == "iterative":
        return IterativeImputer(max_iter=cfg["iterative_max_iter"],
                                random_state=cfg["random_state"], keep_empty_features=True)
    raise _unknown_option("numeric_imputer", method,
                          ["mean", "median", "constant", "knn", "iterative"])


def build_categorical_imputer(config: dict[str, Any] | None = None) -> SimpleImputer:
    """Buat imputer kategorikal: most_frequent atau constant."""
    cfg = get_config(config)
    method = _norm(cfg["categorical_imputer"])
    if method == "most_frequent":
        return SimpleImputer(strategy="most_frequent", keep_empty_features=True)
    if method == "constant":
        return SimpleImputer(strategy="constant", fill_value=cfg["categorical_fill_value"],
                             keep_empty_features=True)
    raise _unknown_option("categorical_imputer", method, ["most_frequent", "constant"])


def build_scaler(config: dict[str, Any] | None = None) -> Any | None:
    """Buat scaler/transformer numerik. Mengembalikan None jika scaling nonaktif.

    Catatan: Normalizer bekerja per BARIS (menormalkan norma vektor sampel),
    bukan per kolom seperti scaler lain.
    """
    cfg = get_config(config)
    if not cfg["scaling_enabled"]:
        return None
    method = _norm(cfg["scaling_method"])
    factories = {
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
        "maxabs": MaxAbsScaler,
        "normalizer": Normalizer,
        "quantile": lambda: QuantileTransformer(
            n_quantiles=cfg["quantile_n_quantiles"],
            output_distribution=cfg["quantile_output"],
            random_state=cfg["random_state"]),
        "power": lambda: PowerTransformer(method=cfg["power_method"]),
        "none": lambda: None,
    }
    if method not in factories:
        raise _unknown_option("scaling_method", method, factories)
    return factories[method]()


def build_encoder(config: dict[str, Any] | None = None) -> Any | None:
    """Buat encoder kategorikal. Mengembalikan None jika encoding_method='none'.

    Catatan:
        - TargetEncoder (sklearn >= 1.3) memakai cross-fitting internal pada fit_transform,
          sehingga aman dari target leakage.
        - category-encoders tidak punya FrequencyEncoder; 'frequency' dibuat dengan
          CountEncoder(normalize=True).
        - handle_unknown='ignore' dipetakan ke padanan masing-masing library.
    """
    cfg = get_config(config)
    method, unknown = _norm(cfg["encoding_method"]), _norm(cfg["handle_unknown"])
    if unknown not in ("ignore", "error"):
        raise _unknown_option("handle_unknown", unknown, ["ignore", "error"])
    ce_unknown = "value" if unknown == "ignore" else "error"

    def _ordinal() -> OrdinalEncoder:
        if unknown == "ignore":
            return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        return OrdinalEncoder(handle_unknown="error")

    factories = {
        "onehot": lambda: OneHotEncoder(handle_unknown=unknown, drop=cfg["drop"], sparse_output=False),
        "ordinal": _ordinal,
        "target": lambda: TargetEncoder(cv=cfg["target_encoding_cv"], shuffle=True,
                                        random_state=cfg["random_state"]),
        "binary": lambda: BinaryEncoder(handle_unknown=ce_unknown, return_df=False),
        "count": lambda: CountEncoder(handle_unknown=ce_unknown, return_df=False),
        "frequency": lambda: CountEncoder(normalize=True, handle_unknown=ce_unknown, return_df=False),
        "none": lambda: None,
    }
    if method not in factories:
        raise _unknown_option("encoding_method", method, factories)
    return factories[method]()


# --------------------------------------------------------------------------
# Preprocessor utama
# --------------------------------------------------------------------------
def build_preprocessor(
    X: pd.DataFrame,
    config: dict[str, Any] | None = None,
    workflow: WorkflowType | None = None,
) -> ColumnTransformer:
    """Bangun ColumnTransformer: cabang 'num' (imputer -> scaler) dan 'cat' (imputer -> encoder).

    Args:
        X: DataFrame fitur (hanya dipakai untuk mendeteksi kolom, tidak di-fit).
        config: konfigurasi (lihat DEFAULT_CONFIG).
        workflow: opsional; dipakai untuk validasi (mis. TargetEncoder vs multilabel).

    Catatan:
        - Urutan output selalu [numerik, kategorikal]. Ini penting untuk SMOTENC (Tahap 4):
          jika encoding_method='ordinal', indeks kolom kategorikal = range(n_num, n_num + n_cat).
        - Jika imputer_enabled=False, tidak ada imputasi; NaN diteruskan apa adanya
          (hanya cocok untuk estimator yang menangani NaN, mis. HistGradientBoosting/XGBoost/LightGBM).
        - Output selalu dense (numpy array).
    """
    cfg = get_config(config)
    _check_encoding_vs_workflow(cfg, workflow)
    numeric, categorical = split_columns(X, cfg)
    if not numeric and not categorical:
        raise ValueError("Tidak ada kolom fitur yang dapat diproses.")

    transformers: list[tuple[str, Any, list[str]]] = []

    if numeric:
        steps = []
        if cfg["imputer_enabled"]:
            steps.append(("imputer", build_numeric_imputer(cfg)))
        scaler = build_scaler(cfg)
        if scaler is not None:
            steps.append(("scaler", scaler))
        transformers.append(("num", Pipeline(steps) if steps else "passthrough", numeric))

    if categorical:
        steps = [("to_object", FunctionTransformer(_to_object, feature_names_out="one-to-one"))]
        if cfg["imputer_enabled"]:
            steps.append(("imputer", build_categorical_imputer(cfg)))
        encoder = build_encoder(cfg)
        if encoder is None:
            warnings.warn("encoding_method='none': kolom kategorikal diteruskan sebagai teks; "
                          "sebagian besar estimator akan gagal.", UserWarning, stacklevel=2)
        else:
            steps.append(("encoder", encoder))
        transformers.append(("cat", Pipeline(steps), categorical))

    return ColumnTransformer(
        transformers, remainder="drop", sparse_threshold=0, verbose_feature_names_out=False
    )


# --------------------------------------------------------------------------
# Feature selection (opsional)
# --------------------------------------------------------------------------
def build_feature_selector(
    workflow: WorkflowType, config: dict[str, Any] | None = None
) -> Any | None:
    """Buat langkah feature selection, atau None jika feature_selection_enabled=False.

    Metode:
        selectkbest     : f_classif (klasifikasi) / f_regression (regresi), k = k_features
        rfe             : n_features_to_select = k_features (None = setengah fitur)
        rfecv           : k_features = jumlah fitur minimum (None = 1); CV mengikuti workflow
        selectfrommodel : top-k_features berdasarkan importance (None = threshold default sklearn)

    Estimator default untuk rfe/rfecv/selectfrommodel adalah RandomForest.
    Multilabel tidak didukung karena metode ini membutuhkan target 1 dimensi.
    """
    cfg = get_config(config)
    if not cfg["feature_selection_enabled"]:
        return None
    if workflow == "multilabel":
        raise ValueError("Feature selection tidak mendukung target multilabel. "
                         "Set feature_selection_enabled=False.")

    method, k = _norm(cfg["selection_method"]), cfg["k_features"]
    is_clf = workflow in ("binary", "multiclass")

    if method == "selectkbest":
        return SelectKBest(score_func=f_classif if is_clf else f_regression,
                           k="all" if k is None else k)

    estimator = cfg["selection_estimator"]
    if estimator is None:
        rf = RandomForestClassifier if is_clf else RandomForestRegressor
        estimator = rf(n_estimators=100, random_state=cfg["random_state"], n_jobs=1)

    if method == "rfe":
        return RFE(estimator, n_features_to_select=k, step=cfg["selection_step"])
    if method == "rfecv":
        cv = get_cv_splitter(workflow, {**cfg, "cv_method": None, "n_splits": cfg["selection_cv_splits"]})
        return RFECV(estimator, step=cfg["selection_step"], cv=cv,
                     scoring=cfg["selection_scoring"], min_features_to_select=k or 1)
    if method == "selectfrommodel":
        return SelectFromModel(estimator, max_features=k,
                               threshold=-np.inf if k is not None else None)
    raise _unknown_option("selection_method", method,
                          ["selectkbest", "rfe", "rfecv", "selectfrommodel"])