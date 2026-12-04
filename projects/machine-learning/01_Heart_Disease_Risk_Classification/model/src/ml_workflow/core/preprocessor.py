"""
src/core/preprocessor.py
Modul Preprocessing Pipeline modular untuk fitur numerik, kategorikal, dan feature selection.
"""

from typing import Any, Dict, List, Optional, Tuple
from category_encoders import BinaryEncoder, CountEncoder
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.feature_selection import (
    RFE,
    RFECV,
    SelectFromModel,
    SelectKBest,
    f_classif,
    f_regression,
)
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MaxAbsScaler,
    MinMaxScaler,
    Normalizer,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)


def _build_numeric_imputer(method: str, cfg: Dict[str, Any]) -> BaseEstimator:
    random_state = cfg.get("random_state", 42)
    if method == "mean":
        return SimpleImputer(strategy="mean")
    if method == "median":
        return SimpleImputer(strategy="median")
    if method == "constant":
        return SimpleImputer(strategy="constant", fill_value=cfg.get("numeric_fill_value", 0))
    if method == "knn":
        return KNNImputer(n_neighbors=cfg.get("knn_neighbors", 5))
    if method == "iterative":
        return IterativeImputer(
            max_iter=cfg.get("iterative_max_iter", 10),
            random_state=random_state,
        )
    raise ValueError(f"numeric_imputer '{method}' tidak valid.")


def _build_categorical_imputer(method: str, cfg: Dict[str, Any]) -> BaseEstimator:
    if method == "most_frequent":
        return SimpleImputer(strategy="most_frequent")
    if method == "constant":
        return SimpleImputer(
            strategy="constant",
            fill_value=cfg.get("categorical_fill_value", "missing"),
        )
    raise ValueError(f"categorical_imputer '{method}' tidak valid.")


def _build_scaler(method: Optional[str], cfg: Dict[str, Any]) -> Optional[BaseEstimator]:
    if method is None or method == "None":
        return None
    random_state = cfg.get("random_state", 42)
    scalers: Dict[str, BaseEstimator] = {
        "StandardScaler": StandardScaler(),
        "MinMaxScaler": MinMaxScaler(),
        "RobustScaler": RobustScaler(),
        "MaxAbsScaler": MaxAbsScaler(),
        "Normalizer": Normalizer(norm=cfg.get("normalizer_norm", "l2")),
        "QuantileTransformer": QuantileTransformer(
            n_quantiles=cfg.get("n_quantiles", 1000),
            output_distribution=cfg.get("quantile_distribution", "uniform"),
            random_state=random_state,
        ),
        "PowerTransformer": PowerTransformer(
            method=cfg.get("power_method", "yeo-johnson"),
            standardize=True,
        ),
    }
    if method not in scalers:
        raise ValueError(f"scaling_method '{method}' tidak valid.")
    return scalers[method]


def _build_encoder(method: Optional[str], cfg: Dict[str, Any]) -> Optional[BaseEstimator]:
    if method is None or method == "None":
        return None

    handle_unknown = cfg.get("handle_unknown", "ignore")
    drop = cfg.get("drop", None)
    target_encoding_cv = cfg.get("target_encoding_cv", 5)
    random_state = cfg.get("random_state", 42)

    if method == "OneHotEncoder":
        return OneHotEncoder(
            drop=drop,
            handle_unknown=handle_unknown,
            sparse_output=False,
        )
    if method == "OrdinalEncoder":
        if handle_unknown == "ignore":
            return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        return OrdinalEncoder(handle_unknown="error")
    if method == "TargetEncoder":
        return TargetEncoder(
            cv=target_encoding_cv,
            smooth="auto",
            random_state=random_state,
        )
    if method == "BinaryEncoder":
        ce_unknown = "value" if handle_unknown == "ignore" else "error"
        return BinaryEncoder(handle_unknown=ce_unknown, handle_missing="value")
    if method == "CountEncoder":
        ce_unknown = "value" if handle_unknown == "ignore" else "error"
        return CountEncoder(normalize=False, handle_unknown=ce_unknown, handle_missing="value")
    if method == "FrequencyEncoder":
        ce_unknown = "value" if handle_unknown == "ignore" else "error"
        return CountEncoder(normalize=True, handle_unknown=ce_unknown, handle_missing="value")

    raise ValueError(f"encoding_method '{method}' tidak valid.")


def _build_feature_selector(
    method: str,
    cfg: Dict[str, Any],
    task_type: str,
    estimator: Optional[BaseEstimator] = None,
) -> BaseEstimator:
    k_features = cfg.get("k_features", 10)
    random_state = cfg.get("random_state", 42)
    is_regression = task_type in {"regression", "timeseries"}

    if method == "SelectKBest":
        score_func = f_regression if is_regression else f_classif
        return SelectKBest(score_func=score_func, k=k_features)

    base_est = estimator or (
        RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
        if is_regression
        else RandomForestClassifier(n_estimators=100, random_state=random_state, n_jobs=-1)
    )

    if method == "RFE":
        return RFE(
            estimator=base_est,
            n_features_to_select=k_features,
            step=cfg.get("rfe_step", 1),
        )
    if method == "RFECV":
        return RFECV(
            estimator=base_est,
            min_features_to_select=cfg.get("min_features_to_select", 1),
            step=cfg.get("rfe_step", 1),
            cv=cfg.get("selection_cv", 5),
            n_jobs=-1,
        )
    if method == "SelectFromModel":
        return SelectFromModel(
            estimator=base_est,
            max_features=k_features if isinstance(k_features, int) else None,
            threshold=cfg.get("selection_threshold", "median"),
        )

    raise ValueError(f"selection_method '{method}' tidak valid.")


def build_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    preprocess_config: Optional[Dict[str, Any]] = None,
    task_type: str = "regression",
    estimator_for_selection: Optional[BaseEstimator] = None,
) -> Pipeline:
    """
    Membangun preprocessing pipeline lengkap (Imputer, Scaler, Encoder, Feature Selection).

    Parameters
    ----------
    numeric_cols : list of str
        Daftar nama kolom numerik.
    categorical_cols : list of str
        Daftar nama kolom kategorikal.
    preprocess_config : dict, optional
        Konfigurasi imputer, scaling, encoding, dan feature selection.
    task_type : str, default="regression"
        Jenis masalah ML untuk menentukan score_func / estimator default pada feature selection.
    estimator_for_selection : BaseEstimator, optional
        Estimator kustom untuk RFE, RFECV, atau SelectFromModel.

    Returns
    -------
    Pipeline
        Objek Scikit-Learn Pipeline berisi ColumnTransformer dan Feature Selector opsional.
    """
    cfg = preprocess_config or {}
    transformers: List[Tuple[str, Any, List[str]]] = []

    # 1. Pipeline Numerik (Imputer -> Scaler)
    if numeric_cols:
        num_steps: List[Tuple[str, BaseEstimator]] = []
        if cfg.get("imputer_enabled", True):
            num_imp = _build_numeric_imputer(cfg.get("numeric_imputer", "median"), cfg)
            num_steps.append(("imputer", num_imp))

        if cfg.get("scaling_enabled", True):
            scaler = _build_scaler(cfg.get("scaling_method", "StandardScaler"), cfg)
            if scaler is not None:
                num_steps.append(("scaler", scaler))

        num_transformer: Any = Pipeline(num_steps) if num_steps else "passthrough"
        transformers.append(("num", num_transformer, numeric_cols))

    # 2. Pipeline Kategorikal (Imputer -> Encoder)
    if categorical_cols:
        cat_steps: List[Tuple[str, BaseEstimator]] = []
        if cfg.get("imputer_enabled", True):
            cat_imp = _build_categorical_imputer(
                cfg.get("categorical_imputer", "most_frequent"), cfg
            )
            cat_steps.append(("imputer", cat_imp))

        if cfg.get("encode_categorical", True):
            encoder = _build_encoder(cfg.get("encoding_method", "OneHotEncoder"), cfg)
            if encoder is not None:
                cat_steps.append(("encoder", encoder))

        cat_transformer: Any = Pipeline(cat_steps) if cat_steps else "passthrough"
        transformers.append(("cat", cat_transformer, categorical_cols))

    column_transformer = ColumnTransformer(
        transformers=transformers,
        remainder=cfg.get("remainder", "drop"),
        verbose_feature_names_out=False,
    )

    pipeline_steps: List[Tuple[str, Any]] = [("transformer", column_transformer)]

    # 3. Feature Selection (Opsional)
    if cfg.get("feature_selection_enabled", False):
        selector = _build_feature_selector(
            method=cfg.get("selection_method", "SelectKBest"),
            cfg=cfg,
            task_type=task_type,
            estimator=estimator_for_selection,
        )
        pipeline_steps.append(("feature_selection", selector))

    return Pipeline(steps=pipeline_steps)