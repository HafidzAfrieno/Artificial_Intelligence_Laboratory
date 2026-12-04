from typing import Any, Dict, Iterator, Optional, Tuple, Union
import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import (
    MultilabelStratifiedKFold,
    MultilabelStratifiedShuffleSplit,
)
from sklearn.model_selection import (
    BaseCrossValidator,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    StratifiedShuffleSplit,
    TimeSeriesSplit,
    train_test_split,
)


class RollingWindowCV(BaseCrossValidator):
    """Cross-Validator Time Series menggunakan Sliding/Rolling Window."""

    def __init__(
        self,
        n_splits: int = 5,
        train_size: Optional[int] = None,
        test_size: Optional[int] = None,
        gap: int = 0,
    ) -> None:
        self.n_splits = n_splits
        self.train_size = train_size
        self.test_size = test_size
        self.gap = gap

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        n_samples = len(X)
        test_size = self.test_size or (n_samples // (self.n_splits + 1))
        max_train_end = n_samples - (self.n_splits * test_size) - self.gap
        train_size = self.train_size or max_train_end

        if test_size <= 0 or max_train_end <= 0 or train_size > max_train_end:
            raise ValueError("Konfigurasi RollingWindowCV tidak sesuai dengan jumlah sampel.")

        indices = np.arange(n_samples)
        for i in range(self.n_splits):
            test_start = n_samples - (self.n_splits - i) * test_size
            test_end = test_start + test_size
            train_end = test_start - self.gap
            train_start = max(0, train_end - train_size)
            yield indices[train_start:train_end], indices[test_start:test_end]


class ExpandingWindowCV(BaseCrossValidator):
    """Cross-Validator Time Series menggunakan Expanding Window."""

    def __init__(
        self,
        n_splits: int = 5,
        min_train_size: Optional[int] = None,
        test_size: Optional[int] = None,
        gap: int = 0,
    ) -> None:
        self.n_splits = n_splits
        self.min_train_size = min_train_size
        self.test_size = test_size
        self.gap = gap

    def get_n_splits(self, X: Any = None, y: Any = None, groups: Any = None) -> int:
        return self.n_splits

    def split(
        self, X: Any, y: Any = None, groups: Any = None
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        n_samples = len(X)
        test_size = self.test_size or (n_samples // (self.n_splits + 1))
        first_test_start = n_samples - (self.n_splits * test_size)
        first_train_end = first_test_start - self.gap

        if first_train_end <= 0 or (
            self.min_train_size is not None and first_train_end < self.min_train_size
        ):
            raise ValueError("Konfigurasi ExpandingWindowCV tidak sesuai dengan jumlah sampel.")

        indices = np.arange(n_samples)
        for i in range(self.n_splits):
            test_start = first_test_start + i * test_size
            test_end = test_start + test_size
            train_end = test_start - self.gap
            yield indices[0:train_end], indices[test_start:test_end]


def _slice_data(
    data: Union[pd.DataFrame, pd.Series, np.ndarray], indices: np.ndarray
) -> Union[pd.DataFrame, pd.Series, np.ndarray]:
    return data.iloc[indices] if isinstance(data, (pd.DataFrame, pd.Series)) else data[indices]


def build_cv_splitter(
    task_type: str, split_config: Optional[Dict[str, Any]] = None
) -> BaseCrossValidator:
    """Membuat objek Cross-Validator sesuai jenis masalah dan konfigurasi."""
    cfg = split_config or {}
    n_splits = cfg.get("n_splits", 5)
    n_repeats = cfg.get("n_repeats", 3)
    test_size = cfg.get("cv_test_size", 0.2)
    shuffle = cfg.get("shuffle", True)
    random_state = cfg.get("random_state", 42)

    if task_type == "regression":
        cv_method = cfg.get("cv_method", "KFold")
        if cv_method == "KFold":
            return KFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state if shuffle else None)
        if cv_method == "RepeatedKFold":
            return RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)

    elif task_type in {"binary_classification", "multiclass_classification"}:
        cv_method = cfg.get("cv_method", "StratifiedKFold")
        if cv_method == "StratifiedKFold":
            return StratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state if shuffle else None)
        if cv_method == "RepeatedStratifiedKFold":
            return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
        if cv_method == "StratifiedShuffleSplit":
            return StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)

    elif task_type == "timeseries":
        cv_method = cfg.get("cv_method", "TimeSeriesSplit")
        gap = cfg.get("gap", 0)
        ts_test_size = cfg.get("cv_horizon", None)
        max_train_size = cfg.get("train_window_size", None)

        if cv_method == "TimeSeriesSplit":
            return TimeSeriesSplit(n_splits=n_splits, max_train_size=max_train_size, test_size=ts_test_size, gap=gap)
        if cv_method == "RollingWindowCV":
            return RollingWindowCV(n_splits=n_splits, train_size=max_train_size, test_size=ts_test_size, gap=gap)
        if cv_method == "ExpandingWindowCV":
            return ExpandingWindowCV(n_splits=n_splits, min_train_size=cfg.get("min_train_size", None), test_size=ts_test_size, gap=gap)

    elif task_type == "multilabel_classification":
        cv_method = cfg.get("cv_method", "MultilabelStratifiedKFold")
        if cv_method == "MultilabelStratifiedKFold":
            return MultilabelStratifiedKFold(n_splits=n_splits, shuffle=shuffle, random_state=random_state if shuffle else None)
        if cv_method == "MultilabelStratifiedShuffleSplit":
            return MultilabelStratifiedShuffleSplit(n_splits=n_splits, test_size=test_size, random_state=random_state)

    raise ValueError(f"Kombinasi task_type='{task_type}' dan cv_method tidak valid.")


def split_data(
    X: Union[pd.DataFrame, np.ndarray],
    y: Union[pd.Series, pd.DataFrame, np.ndarray],
    task_type: str,
    split_config: Optional[Dict[str, Any]] = None,
) -> Tuple[Any, Any, Any, Any, BaseCrossValidator]:
    """Membagi dataset menjadi (X_train, X_test, y_train, y_test, cv_splitter)."""
    if len(X) != len(y):
        raise ValueError(f"Panjang X ({len(X)}) dan y ({len(y)}) tidak sama.")

    cfg = split_config or {}
    test_size = cfg.get("test_size", 0.2)
    random_state = cfg.get("random_state", 42)
    cv_splitter = build_cv_splitter(task_type=task_type, split_config=cfg)

    if task_type == "regression":
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, shuffle=cfg.get("shuffle", True), random_state=random_state
        )
        return X_train, X_test, y_train, y_test, cv_splitter

    if task_type in {"binary_classification", "multiclass_classification"}:
        stratify_target = y if cfg.get("stratify", True) else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, stratify=stratify_target, shuffle=True, random_state=random_state
        )
        return X_train, X_test, y_train, y_test, cv_splitter

    if task_type == "timeseries":
        split_method = cfg.get("split_method", "chronological")
        n_samples = len(X)
        n_test = int(n_samples * test_size) if isinstance(test_size, float) else int(test_size)
        if n_test <= 0 or n_test >= n_samples:
            raise ValueError("test_size menghasilkan jumlah sampel uji yang tidak valid.")

        split_idx = n_samples - n_test
        if split_method in {"chronological", "expanding_window"}:
            start_idx = 0
        elif split_method == "sliding_window":
            window_size = cfg.get("train_window_size")
            if not window_size or window_size <= 0 or window_size > split_idx:
                raise ValueError("Tentukan 'train_window_size' yang valid untuk sliding_window.")
            start_idx = split_idx - window_size
        else:
            raise ValueError(f"split_method '{split_method}' tidak valid untuk timeseries.")

        return (
            _slice_data(X, np.arange(start_idx, split_idx)),
            _slice_data(X, np.arange(split_idx, n_samples)),
            _slice_data(y, np.arange(start_idx, split_idx)),
            _slice_data(y, np.arange(split_idx, n_samples)),
            cv_splitter,
        )

    if task_type == "multilabel_classification":
        y_array = y.values if isinstance(y, pd.DataFrame) else np.asarray(y)
        if y_array.ndim != 2:
            raise ValueError("Target 'y' untuk multilabel_classification harus 2D.")

        msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(msss.split(X, y_array))
        return (
            _slice_data(X, train_idx),
            _slice_data(X, test_idx),
            _slice_data(y, train_idx),
            _slice_data(y, test_idx),
            cv_splitter,
        )

    raise ValueError(f"task_type '{task_type}' tidak didukung.")