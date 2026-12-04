from __future__ import annotations
import inspect
import re
import warnings
from typing import Any
import numpy as np
import pandas as pd
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import (
    ADASYN, SMOTE, SMOTEN, SMOTENC, BorderlineSMOTE, RandomOverSampler, SVMSMOTE,
)
from imblearn.under_sampling import (
    ClusterCentroids, NearMiss, RandomUnderSampler, TomekLinks,
)
from sklearn.base import clone

from .config import WorkflowType, get_config
from .preprocessing import split_columns

_METHODS: dict[str, Any] = {
    "none": None,
    "classweight": None,  # bukan sampler; lihat apply_class_weight()
    "randomundersampler": RandomUnderSampler,
    "randomoversampler": RandomOverSampler,
    "smote": SMOTE,
    "borderlinesmote": BorderlineSMOTE,
    "adasyn": ADASYN,
    "svmsmote": SVMSMOTE,
    "smotenc": SMOTENC,
    "smoten": SMOTEN,
    "smoteenn": SMOTEENN,
    "smotetomek": SMOTETomek,
    "nearmiss": NearMiss,
    "tomeklinks": TomekLinks,
    "clustercentroids": ClusterCentroids,
}
_ALIASES = {
    "randomunder": "randomundersampler",
    "randomover": "randomoversampler",
    "tomek": "tomeklinks",
    "cluster": "clustercentroids",
}
# Metode yang memakai jarak antar sampel (butuh fitur numerik, tanpa NaN, skala seragam)
_DISTANCE_BASED = {
    "smote", "borderlinesmote", "adasyn", "svmsmote", "smoteenn", "smotetomek",
    "nearmiss", "tomeklinks", "clustercentroids",
}
_USES_K = {"smote", "borderlinesmote", "adasyn", "svmsmote", "smotenc", "smoten",
           "smoteenn", "smotetomek"}
_STRING_STRATEGIES = {"auto", "minority", "majority", "not minority", "not majority", "all"}


# --------------------------------------------------------------------------
# Helper internal
# --------------------------------------------------------------------------
def _canonical(method: Any) -> str:
    """Normalisasi nama metode: 'SMOTE-ENN', 'smote_enn', 'SMOTEENN' -> 'smoteenn'."""
    if method is None:
        return "none"
    key = re.sub(r"[\s_\-]", "", str(method).lower())
    return _ALIASES.get(key, key)


def _instantiate(cls: Any, **kwargs: Any) -> Any:
    """Buat objek dengan hanya argumen yang diterima konstruktornya (tahan beda versi imblearn)."""
    accepted = inspect.signature(cls.__init__).parameters
    return cls(**{k: v for k, v in kwargs.items() if k in accepted})


def _validate_sampling_strategy(strategy: Any, key: str, workflow: str) -> None:
    if isinstance(strategy, str):
        if strategy not in _STRING_STRATEGIES:
            raise ValueError(f"sampling_strategy={strategy!r} tidak valid. Pilihan string: {sorted(_STRING_STRATEGIES)}.")
        return
    if key == "tomeklinks":
        raise ValueError("TomekLinks (cleaning) hanya menerima sampling_strategy berupa string, bukan float/dict.")
    if isinstance(strategy, float):
        if workflow != "binary":
            raise ValueError("sampling_strategy float hanya valid untuk binary. Untuk multiclass gunakan string atau dict.")
        if not 0 < strategy <= 1:
            raise ValueError(f"sampling_strategy float harus dalam (0, 1], bukan {strategy}.")
        return
    if isinstance(strategy, dict):
        return
    raise TypeError(f"sampling_strategy harus str, float (0-1), atau dict; bukan {type(strategy).__name__}.")


def _categorical_indices(X: pd.DataFrame | None, cfg: dict[str, Any]) -> list[int]:
    """Indeks kolom kategorikal pada matriks keluaran preprocessor (urutan: [numerik, kategorikal])."""
    if cfg["smote_categorical_indices"] is not None:
        return list(cfg["smote_categorical_indices"])
    if X is None:
        raise ValueError("SMOTENC membutuhkan X (untuk menghitung indeks kolom) "
                         "atau config['smote_categorical_indices'].")
    numeric, categorical = split_columns(X, cfg)
    return list(range(len(numeric), len(numeric) + len(categorical)))


def _check_categorical_aware(key: str, cfg: dict[str, Any], X: pd.DataFrame | None) -> None:
    """Validasi prasyarat SMOTENC dan SMOTEN."""
    if str(cfg["encoding_method"]).lower() != "ordinal":
        raise ValueError(f"{key.upper()} membutuhkan encoding_method='ordinal' agar kolom kategorikal "
                         "tetap berupa kode kategori (bukan one-hot atau statistik).")
    if cfg["feature_selection_enabled"]:
        raise ValueError(f"{key.upper()} tidak kompatibel dengan feature_selection_enabled=True: "
                         "seleksi fitur menggeser indeks kolom kategorikal.")
    if X is None:
        return
    numeric, categorical = split_columns(X, cfg)
    if key == "smotenc" and not categorical:
        raise ValueError("SMOTENC butuh minimal 1 kolom kategorikal. Gunakan SMOTE untuk data numerik.")
    if key == "smoten" and numeric:
        raise ValueError("SMOTEN hanya untuk data yang seluruh fiturnya kategorikal. "
                         "Gunakan SMOTENC untuk data campuran.")


def _warn_data_requirements(key: str, cfg: dict[str, Any], X: pd.DataFrame | None) -> None:
    """Peringatan (bukan error) untuk metode berbasis jarak."""
    if key not in _DISTANCE_BASED:
        return
    if not cfg["imputer_enabled"] or str(cfg["numeric_imputer"]).lower() == "none":
        warnings.warn(f"{key.upper()} tidak menerima NaN. Pastikan tidak ada nilai kosong setelah preprocessing.",
                      UserWarning, stacklevel=3)
    if not cfg["scaling_enabled"] or str(cfg["scaling_method"]).lower() == "none":
        warnings.warn(f"{key.upper()} berbasis jarak, tetapi scaling nonaktif. "
                      "Fitur berskala besar akan mendominasi.", UserWarning, stacklevel=3)
    if X is not None:
        _, categorical = split_columns(X, cfg)
        enc = str(cfg["encoding_method"]).lower()
        if categorical and enc == "none":
            raise ValueError(f"{key.upper()} membutuhkan fitur numerik, tetapi encoding_method='none'.")
        if categorical and enc in ("onehot", "ordinal"):
            warnings.warn(f"{key.upper()} menginterpolasi kolom hasil {enc} encoding sehingga dapat "
                          "menghasilkan nilai kategori yang tidak valid. Pertimbangkan SMOTENC.",
                          UserWarning, stacklevel=3)


def _warn_small_minority(y: Any, cfg: dict[str, Any], key: str) -> None:
    """Peringatan jika k_neighbors terlalu besar untuk kelas minoritas di training fold."""
    if key not in _USES_K or y is None:
        return
    min_count = pd.Series(np.asarray(y)).value_counts().min()
    approx_train_min = min_count * (1 - 1 / max(cfg["n_splits"], 2))
    if cfg["k_neighbors"] >= approx_train_min:
        warnings.warn(f"Kelas minoritas hanya ~{approx_train_min:.0f} sampel per training fold, "
                      f"sedangkan k_neighbors={cfg['k_neighbors']}. Turunkan k_neighbors agar tidak error saat fit.",
                      UserWarning, stacklevel=3)


# --------------------------------------------------------------------------
# Fungsi publik
# --------------------------------------------------------------------------
def build_balancer(
    workflow: WorkflowType,
    config: dict[str, Any] | None = None,
    X: pd.DataFrame | None = None,
    y: Any = None,
) -> Any | None:
    """Buat sampler imblearn untuk langkah 'bal', atau None jika tidak ada resampling.

    Mengembalikan None jika: balancing_enabled=False, balancing_method='none',
    atau balancing_method='class_weight' (gunakan apply_class_weight()).

    Args:
        workflow: harus 'binary' atau 'multiclass' jika balancing aktif.
        config: konfigurasi (lihat DEFAULT_CONFIG).
        X: opsional, DataFrame fitur. Dipakai untuk menghitung indeks SMOTENC dan validasi.
        y: opsional, target. Dipakai untuk peringatan k_neighbors vs ukuran kelas minoritas.

    Raises:
        ValueError: metode tidak dikenal, workflow tidak didukung, atau prasyarat tidak terpenuhi.
    """
    cfg = get_config(config)
    if not cfg["balancing_enabled"]:
        return None

    key = _canonical(cfg["balancing_method"])
    if key not in _METHODS:
        raise ValueError(f"balancing_method={cfg['balancing_method']!r} tidak dikenal. Pilihan: {sorted(_METHODS)}.")
    if key == "none":
        return None

    if workflow == "multilabel":
        raise ValueError("Sampler imblearn tidak mendukung target multilabel. "
                         "Balancing multilabel ditangani terpisah (Tahap 5).")
    if workflow not in ("binary", "multiclass"):
        raise ValueError(f"Balancing hanya untuk binary/multiclass, bukan '{workflow}'. "
                         "Set balancing_enabled=False.")
    if key == "classweight":
        return None

    strategy, k, rs = cfg["sampling_strategy"], cfg["k_neighbors"], cfg["random_state"]
    _validate_sampling_strategy(strategy, key, workflow)
    _warn_data_requirements(key, cfg, X)
    _warn_small_minority(y, cfg, key)

    kwargs: dict[str, Any] = {"sampling_strategy": strategy, "random_state": rs}
    if key in ("smote", "borderlinesmote", "svmsmote", "smoten"):
        kwargs["k_neighbors"] = k
    elif key == "smotenc":
        _check_categorical_aware(key, cfg, X)
        kwargs.update(k_neighbors=k, categorical_features=_categorical_indices(X, cfg))
    elif key == "adasyn":
        kwargs["n_neighbors"] = k
    elif key == "nearmiss":
        kwargs["version"] = cfg["nearmiss_version"]
    elif key in ("smoteenn", "smotetomek"):
        kwargs["smote"] = SMOTE(sampling_strategy=strategy, k_neighbors=k, random_state=rs)

    if key == "smoten":
        _check_categorical_aware(key, cfg, X)

    return _instantiate(_METHODS[key], **kwargs)


def uses_class_weight(config: dict[str, Any] | None = None) -> bool:
    """True jika balancing aktif dengan metode 'class_weight' (perlu apply_class_weight)."""
    cfg = get_config(config)
    return bool(cfg["balancing_enabled"]) and _canonical(cfg["balancing_method"]) == "classweight"


def apply_class_weight(estimator: Any, config: dict[str, Any] | None = None) -> Any:
    """Kembalikan SALINAN estimator dengan class weight terpasang.

    Mendukung estimator dengan parameter `class_weight` (LogisticRegression, SVC, RandomForest,
    LightGBM, dll.), CatBoost (`auto_class_weights`), dan wrapper seperti OneVsRestClassifier
    (parameter diterapkan ke estimator di dalamnya).

    Raises:
        ValueError: estimator tidak mendukung class weight (mis. KNN, GaussianNB, XGBoost,
            GradientBoosting, AdaBoost). Gunakan sampler sebagai gantinya.
    """
    cfg = get_config(config)
    weight = cfg["class_weight"]

    targets: dict[str, Any] = {"": estimator}
    for name, value in estimator.get_params(deep=True).items():
        if hasattr(value, "get_params"):
            targets[f"{name}__"] = value

    updates: dict[str, Any] = {}
    for prefix, obj in targets.items():
        params = obj.get_params(deep=False)
        if "class_weight" in params:
            updates[f"{prefix}class_weight"] = weight
        elif type(obj).__name__.startswith("CatBoost") and isinstance(weight, str) \
                and weight.lower() == "balanced":
            updates[f"{prefix}auto_class_weights"] = "Balanced"

    if not updates:
        raise ValueError(f"{type(estimator).__name__} tidak mendukung class_weight. "
                         "Gunakan sampler (mis. balancing_method='smote') atau estimator lain.")
    return clone(estimator).set_params(**updates)