"""
src/core/balancer.py
Modul Imbalance Handling untuk Binary, Multiclass, dan Multilabel Classification.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from imblearn.base import BaseSampler
from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import (
    ADASYN,
    BorderlineSMOTE,
    RandomOverSampler,
    SMOTE,
    SMOTEN,
    SMOTENC,
    SVMSMOTE,
)
from imblearn.under_sampling import (
    ClusterCentroids,
    NearMiss,
    RandomUnderSampler,
    TomekLinks,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state, check_X_y


class _MultilabelBaseSampler(BaseSampler):
    """Base sampler kustom agar imblearn Pipeline menerima target y 2D (multilabel)."""

    def _check_X_y(self, X: Any, y: Any, accept_sparse: bool = True) -> Tuple[Any, Any, bool]:
        X_checked, y_checked = check_X_y(
            X, y, accept_sparse=accept_sparse, multi_output=True
        )
        return X_checked, y_checked, False


class MultilabelRandomOverSampler(_MultilabelBaseSampler):
    """Random Oversampling untuk label minoritas (IRLbl > mean IR) pada multilabel."""

    _sampling_type = "over-sampling"

    def __init__(self, random_state: int = 42) -> None:
        super().__init__()
        self.random_state = random_state

    def _fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rng = check_random_state(self.random_state)
        label_counts = y.sum(axis=0)
        max_count = label_counts.max()
        mean_ir = np.mean(max_count / np.maximum(label_counts, 1))

        extra_indices: List[int] = []
        for label_idx, count in enumerate(label_counts):
            ir = max_count / max(count, 1)
            if ir > mean_ir and count > 0:
                pos_idx = np.where(y[:, label_idx] == 1)[0]
                n_to_sample = int(min(count, (max_count / mean_ir) - count))
                if n_to_sample > 0:
                    sampled = rng.choice(pos_idx, size=n_to_sample, replace=True)
                    extra_indices.extend(sampled.tolist())

        if not extra_indices:
            return X, y

        X_res = np.vstack([X, X[extra_indices]])
        y_res = np.vstack([y, y[extra_indices]])
        return X_res, y_res


class MultilabelRandomUnderSampler(_MultilabelBaseSampler):
    """Random Undersampling untuk sampel yang hanya memiliki label mayoritas."""

    _sampling_type = "under-sampling"

    def __init__(self, random_state: int = 42) -> None:
        super().__init__()
        self.random_state = random_state

    def _fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rng = check_random_state(self.random_state)
        label_counts = y.sum(axis=0)
        max_count = label_counts.max()
        mean_ir = np.mean(max_count / np.maximum(label_counts, 1))

        minority_labels = np.where((max_count / np.maximum(label_counts, 1)) > mean_ir)[0]
        if len(minority_labels) == 0:
            return X, y

        has_minority = y[:, minority_labels].sum(axis=1) > 0
        minority_idx = np.where(has_minority)[0]
        majority_only_idx = np.where(~has_minority)[0]

        target_maj = min(len(majority_only_idx), max(len(minority_idx), 1))
        kept_maj = rng.choice(majority_only_idx, size=target_maj, replace=False)
        keep_idx = np.sort(np.concatenate([minority_idx, kept_maj]))
        return X[keep_idx], y[keep_idx]


class MLSMOTE(_MultilabelBaseSampler):
    """Multilabel SMOTE untuk membangkitkan sampel sintetis pada label minoritas."""

    _sampling_type = "over-sampling"

    def __init__(self, k_neighbors: int = 5, random_state: int = 42) -> None:
        super().__init__()
        self.k_neighbors = k_neighbors
        self.random_state = random_state

    def _fit_resample(self, X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        rng = check_random_state(self.random_state)
        label_counts = y.sum(axis=0)
        max_count = label_counts.max()
        mean_ir = np.mean(max_count / np.maximum(label_counts, 1))

        synth_X: List[np.ndarray] = []
        synth_y: List[np.ndarray] = []

        for label_idx, count in enumerate(label_counts):
            ir = max_count / max(count, 1)
            if ir <= mean_ir or count < 2:
                continue

            pos_idx = np.where(y[:, label_idx] == 1)[0]
            k = min(self.k_neighbors, len(pos_idx) - 1)
            nn = NearestNeighbors(n_neighbors=k + 1).fit(X[pos_idx])
            _, neighbors = nn.kneighbors(X[pos_idx])

            for i, sample_idx in enumerate(pos_idx):
                ref_local = rng.choice(neighbors[i, 1:])
                ref_idx = pos_idx[ref_local]
                alpha = rng.rand()
                new_x = X[sample_idx] + alpha * (X[ref_idx] - X[sample_idx])

                # Label sintetis ditentukan dari voting tetangga terdekat
                neighbor_labels = y[pos_idx[neighbors[i]]]
                new_y = (neighbor_labels.mean(axis=0) >= 0.5).astype(y.dtype)
                new_y[label_idx] = 1

                synth_X.append(new_x)
                synth_y.append(new_y)

        if not synth_X:
            return X, y

        return np.vstack([X, np.array(synth_X)]), np.vstack([y, np.array(synth_y)])


def resolve_class_weight(balancing_config: Optional[Dict[str, Any]] = None) -> Optional[Any]:
    """
    Mengembalikan konfigurasi class_weight jika balancing menggunakan 'Class Weight'.
    Digunakan oleh build_model() pada Tahap 5.
    """
    cfg = balancing_config or {}
    if not cfg.get("balancing_enabled", False):
        return None
    if cfg.get("balancing_method") == "Class Weight":
        return cfg.get("class_weight", "balanced")
    return None


def build_balancer(
    balancing_config: Optional[Dict[str, Any]] = None,
    task_type: str = "binary_classification",
    categorical_features: Optional[List[Union[int, bool]]] = None,
) -> Optional[BaseSampler]:
    """
    Membangun objek sampler imbalance handling untuk imblearn.pipeline.Pipeline.

    Parameters
    ----------
    balancing_config : dict, optional
        Konfigurasi balancing_enabled, balancing_method, sampling_strategy, dan random_state.
    task_type : str, default="binary_classification"
        Jenis masalah ML.
    categorical_features : list of int or bool, optional
        Indeks atau boolean mask fitur kategorikal khusus untuk SMOTENC.

    Returns
    -------
    BaseSampler or None
        Objek sampler imblearn, atau None jika dinonaktifkan / menggunakan Class Weight.
    """
    if task_type in {"regression", "timeseries"}:
        return None

    cfg = balancing_config or {}
    if not cfg.get("balancing_enabled", False):
        return None

    method = cfg.get("balancing_method", "None")
    if method is None or method in {"None", "Class Weight"}:
        return None

    sampling_strategy = cfg.get("sampling_strategy", "auto")
    random_state = cfg.get("random_state", 42)
    k_neighbors = cfg.get("k_neighbors", 5)

    # Jalur khusus Multilabel Classification
    if task_type == "multilabel_classification":
        if method == "RandomOverSampler":
            return MultilabelRandomOverSampler(random_state=random_state)
        if method == "RandomUnderSampler":
            return MultilabelRandomUnderSampler(random_state=random_state)
        if method == "MLSMOTE":
            return MLSMOTE(k_neighbors=k_neighbors, random_state=random_state)
        raise ValueError(
            f"balancing_method '{method}' tidak didukung untuk multilabel_classification. "
            "Gunakan: 'None', 'Class Weight', 'RandomOverSampler', 'RandomUnderSampler', atau 'MLSMOTE'."
        )

    # Jalur Binary & Multiclass Classification
    if method == "RandomUnderSampler":
        return RandomUnderSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
    if method == "RandomOverSampler":
        return RandomOverSampler(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
    if method == "SMOTE":
        return SMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
    if method == "BorderlineSMOTE":
        return BorderlineSMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            kind=cfg.get("borderline_kind", "borderline-1"),
            random_state=random_state,
        )
    if method == "ADASYN":
        return ADASYN(
            sampling_strategy=sampling_strategy,
            n_neighbors=k_neighbors,
            random_state=random_state,
        )
    if method == "SVMSMOTE":
        return SVMSMOTE(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
    if method == "SMOTENC":
        if not categorical_features:
            raise ValueError(
                "SMOTENC memerlukan parameter 'categorical_features' (indeks atau boolean mask kolom kategorikal)."
            )
        return SMOTENC(
            categorical_features=categorical_features,
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
    if method == "SMOTEN":
        return SMOTEN(
            sampling_strategy=sampling_strategy,
            k_neighbors=k_neighbors,
            random_state=random_state,
        )
    if method == "SMOTEENN":
        return SMOTEENN(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
    if method == "SMOTETomek":
        return SMOTETomek(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )
    if method == "NearMiss":
        return NearMiss(
            sampling_strategy=sampling_strategy,
            version=cfg.get("nearmiss_version", 1),
            n_neighbors=cfg.get("nearmiss_neighbors", 3),
        )
    if method == "TomekLinks":
        return TomekLinks(sampling_strategy=sampling_strategy)
    if method == "ClusterCentroids":
        return ClusterCentroids(
            sampling_strategy=sampling_strategy,
            random_state=random_state,
        )

    raise ValueError(f"balancing_method '{method}' tidak valid.")