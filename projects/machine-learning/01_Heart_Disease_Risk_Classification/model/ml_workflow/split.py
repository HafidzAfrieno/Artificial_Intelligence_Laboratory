from __future__ import annotations
import math
from typing import Any, Callable
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import (
    MultilabelStratifiedKFold,
    MultilabelStratifiedShuffleSplit,
    RepeatedMultilabelStratifiedKFold,
)
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    TimeSeriesSplit,
    train_test_split,
)

from .config import VALID_WORKFLOWS, WorkflowType, get_config

DEFAULT_CV: dict[str, str] = {
    "regression": "kfold",
    "binary": "stratified_kfold",
    "multiclass": "stratified_kfold",
    "timeseries": "timeseries_split",
    "multilabel": "multilabel_stratified_kfold",
}


# --------------------------------------------------------------------------
# Helper internal
# --------------------------------------------------------------------------
def _take(obj: Any, idx: np.ndarray) -> Any:
    """Ambil baris berdasarkan posisi, mempertahankan tipe pandas."""
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        return obj.iloc[idx]
    return np.asarray(obj)[idx]


def _validate_inputs(X: Any, y: Any, workflow: str) -> None:
    if workflow not in VALID_WORKFLOWS:
        raise ValueError(f"workflow harus salah satu dari {VALID_WORKFLOWS}, bukan {workflow!r}.")
    if len(X) != len(y):
        raise ValueError(f"Panjang X ({len(X)}) dan y ({len(y)}) tidak sama.")
    if len(X) == 0:
        raise ValueError("Data kosong.")
    if pd.isna(np.asarray(y, dtype=object)).any():
        raise ValueError("Target y mengandung nilai kosong (NaN). Tangani sebelum split.")


def _check_classification_target(y: Any, workflow: str) -> None:
    y_arr = np.asarray(y)
    if y_arr.ndim != 1:
        raise ValueError(f"Workflow '{workflow}' membutuhkan y 1 dimensi, bentuk saat ini {y_arr.shape}.")
    counts = pd.Series(y_arr).value_counts()
    if workflow == "binary" and len(counts) != 2:
        raise ValueError(f"Binary butuh tepat 2 kelas, ditemukan {len(counts)}.")
    if workflow == "multiclass" and len(counts) < 3:
        raise ValueError(f"Multiclass butuh minimal 3 kelas, ditemukan {len(counts)}.")
    if counts.min() < 2:
        raise ValueError(
            f"Kelas {counts.idxmin()!r} hanya punya {counts.min()} sampel; "
            "stratified split butuh minimal 2 sampel per kelas."
        )


def _check_multilabel_target(y: Any) -> np.ndarray:
    y_arr = np.asarray(y)
    if y_arr.ndim != 2 or y_arr.shape[1] < 2:
        raise ValueError(f"Multilabel butuh y 2 dimensi (n_samples, n_labels>=2), bentuk saat ini {y_arr.shape}.")
    if not np.isin(y_arr, [0, 1]).all():
        raise ValueError("Target multilabel harus matriks biner (hanya 0 dan 1).")
    return y_arr


def _chronological_split(X: Any, y: Any, cfg: dict[str, Any]) -> tuple:
    """Split berdasarkan urutan baris: data awal = train, data akhir = test."""
    n = len(X)
    index = X.index if isinstance(X, (pd.DataFrame, pd.Series)) else None
    if isinstance(index, pd.DatetimeIndex) and not index.is_monotonic_increasing:
        raise ValueError("Index waktu belum terurut menaik. Urutkan data terlebih dahulu.")

    test_size, gap = cfg["test_size"], int(cfg["ts_gap"])
    n_test = test_size if isinstance(test_size, int) else math.ceil(n * test_size)
    n_train = n - n_test - gap
    if n_test <= 0 or n_train <= 0:
        raise ValueError(f"Ukuran split tidak valid: n={n}, n_test={n_test}, gap={gap}, n_train={n_train}.")

    train_idx = np.arange(n_train)
    test_idx = np.arange(n - n_test, n)
    return _take(X, train_idx), _take(X, test_idx), _take(y, train_idx), _take(y, test_idx)


def _multilabel_split(X: Any, y: Any, cfg: dict[str, Any]) -> tuple:
    y_arr = _check_multilabel_target(y)
    splitter = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=cfg["test_size"], random_state=cfg["random_state"]
    )
    train_idx, test_idx = next(splitter.split(np.zeros(len(y_arr)), y_arr))
    return _take(X, train_idx), _take(X, test_idx), _take(y, train_idx), _take(y, test_idx)


# --------------------------------------------------------------------------
# Fungsi publik
# --------------------------------------------------------------------------
def split_data(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | pd.DataFrame | np.ndarray,
    workflow: WorkflowType,
    config: dict[str, Any] | None = None,
) -> tuple[Any, Any, Any, Any]:
    """Pisahkan data menjadi train dan test (holdout).

    Strategi per workflow:
        regression : train_test_split (shuffle diatur lewat config["shuffle"])
        binary     : train_test_split dengan stratify=y
        multiclass : train_test_split dengan stratify=y
        timeseries : split kronologis (tanpa shuffle), opsional gap
        multilabel : MultilabelStratifiedShuffleSplit (iterative stratification)

    Returns:
        (X_train, X_test, y_train, y_test). Tipe pandas dipertahankan.
    """
    cfg = get_config(config)
    _validate_inputs(X, y, workflow)

    if workflow == "regression":
        return train_test_split(
            X, y, test_size=cfg["test_size"],
            shuffle=cfg["shuffle"], random_state=cfg["random_state"],
        )
    if workflow in ("binary", "multiclass"):
        _check_classification_target(y, workflow)
        return train_test_split(
            X, y, test_size=cfg["test_size"],
            stratify=y, random_state=cfg["random_state"],
        )
    if workflow == "timeseries":
        return _chronological_split(X, y, cfg)
    return _multilabel_split(X, y, cfg)  # multilabel


def get_cv_splitter(
    workflow: WorkflowType,
    config: dict[str, Any] | None = None,
) -> Any:
    """Buat objek cross-validation untuk workflow tertentu.

    Pilihan cv_method:
        regression : kfold, repeated_kfold
        binary /
        multiclass : stratified_kfold, repeated_stratified_kfold, stratified_shuffle_split
        timeseries : timeseries_split, expanding_window, sliding_window
        multilabel : multilabel_stratified_kfold, repeated_multilabel_stratified_kfold,
                     multilabel_stratified_shuffle_split

    Catatan timeseries:
        expanding_window -> train window membesar (max_train_size=None)
        sliding_window   -> train window tetap sebesar config["ts_window_size"]
        Gunakan ts_test_size sebagai horizon per fold dan ts_gap untuk mencegah leakage.

    Returns:
        Objek splitter yang kompatibel dengan parameter `cv` di sklearn.
    """
    cfg = get_config(config)
    if workflow not in VALID_WORKFLOWS:
        raise ValueError(f"workflow harus salah satu dari {VALID_WORKFLOWS}, bukan {workflow!r}.")

    n, rs = cfg["n_splits"], cfg["random_state"]
    rep, cv_ts = cfg["n_repeats"], cfg["cv_test_size"]

    def _timeseries(window: int | None) -> TimeSeriesSplit:
        return TimeSeriesSplit(
            n_splits=n, max_train_size=window,
            test_size=cfg["ts_test_size"], gap=int(cfg["ts_gap"]),
        )

    def _sliding() -> TimeSeriesSplit:
        if not cfg["ts_window_size"]:
            raise ValueError("sliding_window membutuhkan config['ts_window_size'].")
        return _timeseries(int(cfg["ts_window_size"]))

    classification: dict[str, Callable[[], Any]] = {
        "stratified_kfold": lambda: StratifiedKFold(n, shuffle=True, random_state=rs),
        "repeated_stratified_kfold": lambda: RepeatedStratifiedKFold(
            n_splits=n, n_repeats=rep, random_state=rs),
        "stratified_shuffle_split": lambda: StratifiedShuffleSplit(
            n_splits=n, test_size=cv_ts, random_state=rs),
    }
    options: dict[str, dict[str, Callable[[], Any]]] = {
        "regression": {
            "kfold": lambda: KFold(n, shuffle=True, random_state=rs),
            "repeated_kfold": lambda: RepeatedKFold(n_splits=n, n_repeats=rep, random_state=rs),
        },
        "binary": classification,
        "multiclass": classification,
        "timeseries": {
            "timeseries_split": lambda: _timeseries(None),
            "expanding_window": lambda: _timeseries(None),
            "sliding_window": _sliding,
        },
        "multilabel": {
            "multilabel_stratified_kfold": lambda: MultilabelStratifiedKFold(
                n_splits=n, shuffle=True, random_state=rs),
            "repeated_multilabel_stratified_kfold": lambda: RepeatedMultilabelStratifiedKFold(
                n_splits=n, n_repeats=rep, random_state=rs),
            "multilabel_stratified_shuffle_split": lambda: MultilabelStratifiedShuffleSplit(
                n_splits=n, test_size=cv_ts, random_state=rs),
        },
    }[workflow]

    method = cfg["cv_method"] or DEFAULT_CV[workflow]
    if method not in options:
        raise ValueError(f"cv_method {method!r} tidak valid untuk '{workflow}'. Pilihan: {sorted(options)}.")
    return options[method]()