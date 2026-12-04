from __future__ import annotations
from typing import Any, Literal
WorkflowType = Literal["regression", "binary", "multiclass", "timeseries", "multilabel"]
VALID_WORKFLOWS: tuple[str, ...] = (
    "regression", "binary", "multiclass", "timeseries", "multilabel"
)

DEFAULT_CONFIG: dict[str, Any] = {
    # ---- umum ----
    "random_state": 42,
    # ---- split (Tahap 2) ----
    "test_size": 0.2,        # float = proporsi, int = jumlah baris (timeseries: horizon)
    "shuffle": True,         # hanya untuk regression; klasifikasi selalu stratified
    "cv_method": None,       # None -> default per workflow (lihat split.DEFAULT_CV)
    "n_splits": 5,
    "n_repeats": 3,          # untuk repeated_* CV
    "cv_test_size": 0.2,     # untuk *_shuffle_split CV
    "ts_gap": 0,             # jumlah baris pemisah antara train dan test (timeseries)
    "ts_window_size": None,  # ukuran train window untuk sliding_window
    "ts_test_size": None,    # ukuran test per fold TimeSeriesSplit (None = otomatis)
        # ---- preprocessing (Tahap 3) ----
    "numeric_columns": None,         # None = deteksi otomatis dari dtype
    "categorical_columns": None,     # None = deteksi otomatis dari dtype
    "imputer_enabled": True,
    "numeric_imputer": "median",     # mean | median | constant | knn | iterative
    "categorical_imputer": "most_frequent",  # most_frequent | constant
    "numeric_fill_value": 0,
    "categorical_fill_value": "missing",
    "knn_neighbors": 5,
    "iterative_max_iter": 10,
    "scaling_enabled": True,
    "scaling_method": "standard",    # standard | minmax | robust | maxabs | normalizer | quantile | power | none
    "quantile_n_quantiles": 100,
    "quantile_output": "uniform",    # uniform | normal
    "power_method": "yeo-johnson",   # yeo-johnson | box-cox
    "encoding_method": "onehot",     # onehot | ordinal | target | binary | count | frequency | none
    "handle_unknown": "ignore",      # ignore | error
    "drop": None,                    # khusus onehot: None | "first" | "if_binary"
    "target_encoding_cv": 5,
    "feature_selection_enabled": False,
    "selection_method": "selectkbest",  # selectkbest | rfe | rfecv | selectfrommodel
    "k_features": 10,
    "selection_estimator": None,     # None = RandomForest; atau instance estimator
    "selection_scoring": None,       # untuk RFECV
    "selection_step": 1,             # untuk RFE / RFECV
    "selection_cv_splits": 3,        # untuk RFECV
     # ---- balancing (Tahap 4) ----
    "balancing_enabled": False,
    "balancing_method": "none",      # none | random_under | random_over | smote | borderline_smote | adasyn |
                                     # svm_smote | smotenc | smoten | smote_enn | smote_tomek | nearmiss |
                                     # tomek | cluster_centroids | class_weight
    "sampling_strategy": "auto",     # str | float (0-1, hanya binary) | dict {kelas: jumlah}
    "k_neighbors": 5,                # SMOTE family, ADASYN (n_neighbors)
    "nearmiss_version": 1,           # 1 | 2 | 3
    "class_weight": "balanced",      # "balanced" atau dict {kelas: bobot}
    "smote_categorical_indices": None,  # override manual indeks kolom kategorikal untuk SMOTENC
}


def get_config(user_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Gabungkan konfigurasi user dengan default (mengembalikan salinan baru)."""
    cfg = dict(DEFAULT_CONFIG)
    if user_config:
        cfg.update(user_config)
    return cfg