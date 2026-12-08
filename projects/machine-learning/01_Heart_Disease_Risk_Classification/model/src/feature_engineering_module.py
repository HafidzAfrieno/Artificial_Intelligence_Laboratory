import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from matplotlib.patches import Patch
from sklearn.model_selection import train_test_split
from pathlib import Path
from typing import Optional,Dict

def detect_feature_types(
    df: pd.DataFrame,
    cat_threshold: int = 15,
    ignore_cols: list = None,
    force_categorical: list = None,
    force_numeric: list = None,
    verbose: bool = True
) -> tuple[list, list]:
    """
    Memisahkan kolom DataFrame menjadi list numerik dan kategorik,
    termasuk mendeteksi data kategorik yang sudah di-encode menjadi angka.

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset yang akan dianalisis.
    cat_threshold : int, default=15
        Batas maksimal nilai unik agar kolom angka dianggap sebagai kategorik ter-encoding.
    ignore_cols : list, optional
        Kolom yang diabaikan (misalnya kolom ID atau kolom Target).
    force_categorical : list, optional
        Daftar kolom yang dipaksa masuk ke kategorik (override manual).
    force_numeric : list, optional
        Daftar kolom yang dipaksa masuk ke numerik (misalnya data hitungan/diskrit seperti jumlah_anak).
    verbose : bool, default=True
        Menampilkan ringkasan hasil deteksi beserta alasannya.

    Returns:
    --------
    tuple[list, list] : (numeric_cols, categorical_cols)
    """
    ignore_cols = set(ignore_cols or [])
    force_categorical = set(force_categorical or [])
    force_numeric = set(force_numeric or [])
    
    numeric_cols = []
    categorical_cols = []
    detection_logs = []

    for col in df.columns:
        if col in ignore_cols:
            continue

        # 1. Cek Manual Override terlebih dahulu
        if col in force_categorical:
            categorical_cols.append(col)
            detection_logs.append((col, "Kategorik", "Force Categorical (Manual)"))
            continue
        if col in force_numeric:
            numeric_cols.append(col)
            detection_logs.append((col, "Numerik", "Force Numeric (Manual)"))
            continue

        series = df[col].dropna()
        n_unique = series.nunique()

        # 2. Jika tipe data memang teks / boolean / category
        if not pd.api.types.is_numeric_dtype(series):
            categorical_cols.append(col)
            detection_logs.append((col, "Kategorik", f"Tipe Native ({df[col].dtype})"))
            continue

        # 3. Jika tipe data numerik (int atau float)
        # Cek apakah seluruh nilainya bilangan bulat (menangkap encoded int yang jadi float karena NaN)
        is_whole_number = (series % 1 == 0).all() if len(series) > 0 else False

        if is_whole_number and n_unique <= cat_threshold:
            categorical_cols.append(col)
            detection_logs.append((col, "Kategorik", f"Encoded Numeric (Unique: {n_unique})"))
        else:
            numeric_cols.append(col)
            detection_logs.append((col, "Numerik", f"Kontinu / High Cardinality (Unique: {n_unique})"))

    if verbose:
        summary = pd.DataFrame(detection_logs, columns=["Kolom", "Hasil Deteksi", "Alasan"])
        print(summary.to_string(index=False))
        print("-" * 60)
        print(f"Total Numerik   ({len(numeric_cols)}): {numeric_cols}")
        print(f"Total Kategorik ({len(categorical_cols)}): {categorical_cols}\n")

    return numeric_cols, categorical_cols

def save_processed_data(
    df: pd.DataFrame,
    filename: str = "data_clean",
    file_format: str = "csv",
    output_dir: str = "dataset/processed",
    train_subdir: str = "data_train",
    test_subdir: str = "data_test",
    test_size: float = 0.2,
    random_state: Optional[int] = 42,
    stratify_col: Optional[str] = None,
    return_path: bool = False,
    **kwargs
) -> Optional[Dict[str, Path]]:
    """
    Membagi DataFrame menjadi train dan test menggunakan train_test_split(),
    lalu menyimpannya ke sub-direktori terpisah dengan format nama <filename>_train dan <filename>_test.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame yang sudah dibersihkan.
    filename : str, default="data_clean"
        Nama dasar file output (akan otomatis menjadi <filename>_train dan <filename>_test).
    file_format : str, default="csv"
        Format file tujuan: 'csv', 'json', atau 'excel' (bisa juga 'xlsx').
    output_dir : str, default="dataset/processed"
        Path direktori induk penyimpanan.
    train_subdir : str, default="train"
        Nama sub-folder khusus untuk menyimpan data train.
    test_subdir : str, default="test"
        Nama sub-folder khusus untuk menyimpan data test.
    test_size : float, default=0.2
        Proporsi data test (antara 0.0 hingga 1.0).
    random_state : Optional[int], default=42
        Seed pengacakan agar hasil split konsisten (reproducible).
    stratify_col : Optional[str], default=None
        Nama kolom target untuk stratified split (direkomendasikan untuk klasifikasi).
    return_path : bool, default=False
        Jika True, mengembalikan dictionary berisi objek Path {'train': Path, 'test': Path}.
    **kwargs :
        Argumen tambahan untuk fungsi pandas (misal: sep=';', orient='records').

    Returns:
    --------
    Optional[Dict[str, Path]]
        Dictionary berisi Path file train dan test jika return_path=True, selain itu None.
    """
    # 1. Validasi input DataFrame & parameter split
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' harus berupa pandas DataFrame.")
    if df.empty:
        raise ValueError("DataFrame kosong! Proses train_test_split tidak dapat dilakukan.")
    if stratify_col is not None and stratify_col not in df.columns:
        raise ValueError(f"Kolom stratify '{stratify_col}' tidak ditemukan di dalam DataFrame.")

    # 2. Normalisasi format & pemetaan ekstensi
    fmt = file_format.lower().strip().lstrip(".")
    ext_map = {
        "csv": ".csv",
        "json": ".json",
        "excel": ".xlsx",
        "xlsx": ".xlsx"
    }

    if fmt not in ext_map:
        raise ValueError(f"Format '{file_format}' tidak didukung. Pilih antara: 'csv', 'json', atau 'excel'.")

    # 3. Pemisahan data train dan test
    stratify_data = df[stratify_col] if stratify_col else None
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_data
    )

    clean_stem = Path(filename).stem
    base_dir = Path(output_dir)

    # Fungsi internal agar logika penyimpanan & logging tetap DRY (tidak berulang)
    def _save_split(split_df: pd.DataFrame, split_name: str, subdir: str) -> Path:
        # 4. Buat direktori spesifik (train / test) dan susun nama file <namafile>_<split>
        target_dir = base_dir / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / f"{clean_stem}_{split_name}{ext_map[fmt]}"

        # 5. Proses penyimpanan berdasarkan format
        try:
            if fmt == "csv":
                csv_params = {"index": False, "encoding": "utf-8"}
                csv_params.update(kwargs)
                split_df.to_csv(file_path, **csv_params)

            elif fmt == "json":
                json_params = {"orient": "records", "indent": 4, "force_ascii": False}
                json_params.update(kwargs)
                split_df.to_json(file_path, **json_params)

            elif fmt in ("excel", "xlsx"):
                excel_params = {"index": False, "engine": "openpyxl"}
                excel_params.update(kwargs)
                split_df.to_excel(file_path, **excel_params)

        except ImportError as e:
            raise ImportError(
                "Library 'openpyxl' diperlukan untuk menyimpan ke Excel. "
                "Instal dengan perintah: pip install openpyxl"
            ) from e

        # 6. Ringkasan log penyimpanan
        file_size_kb = file_path.stat().st_size / 1024
        print(f"[SUCCESS] Data {split_name.upper()} berhasil disimpan!")
        print(f"  -> Lokasi  : {file_path.resolve()}")
        print(f"  -> Dimensi : {split_df.shape[0]} baris x {split_df.shape[1]} kolom")
        print(f"  -> Ukuran  : {file_size_kb:.2f} KB\n")

        return file_path

    # Eksekusi penyimpanan ke folder masing-masing
    train_path = _save_split(train_df, "train", train_subdir)
    test_path = _save_split(test_df, "test", test_subdir)

    # 7. Kembalikan path hanya jika diminta
    if return_path:
        return {"train": train_path, "test": test_path}
    return None


def save_splitClean_datasets(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    filename: str = "data_fe",
    file_format: str = "csv",
    output_dir: str = "dataset/features",
    train_subdir: str = "data_train",
    test_subdir: str = "data_test",
    return_path: bool = False,
    **kwargs
) -> Optional[Dict[str, Path]]:
    """
    Menyimpan DataFrame train dan test yang sudah terpisah ke sub-direktori berbeda
    dengan format nama <filename>_train dan <filename>_test.

    Parameters:
    -----------
    train_df : pd.DataFrame
        DataFrame untuk data latih (train).
    test_df : pd.DataFrame
        DataFrame untuk data uji (test).
    filename : str, default="data_fe"
        Nama dasar file output (akan menjadi <filename>_train dan <filename>_test).
    file_format : str, default="csv"
        Format file tujuan: 'csv', 'json', atau 'excel' (bisa juga 'xlsx').
    output_dir : str, default="dataset/features"
        Path direktori induk penyimpanan.
    train_subdir : str, default="data_train"
        Nama sub-folder khusus untuk menyimpan data train.
    test_subdir : str, default="data_test"
        Nama sub-folder khusus untuk menyimpan data test.
    return_path : bool, default=False
        Jika True, mengembalikan dictionary berisi objek Path {'train': Path, 'test': Path}.
    **kwargs :
        Argumen tambahan untuk fungsi pandas (misal: sep=';', orient='records').

    Returns:
    --------
    Optional[Dict[str, Path]]
        Dictionary berisi Path file train dan test jika return_path=True, selain itu None.
    """
    # 1. Validasi tipe input DataFrame
    if not isinstance(train_df, pd.DataFrame) or not isinstance(test_df, pd.DataFrame):
        raise TypeError("Input 'train_df' dan 'test_df' harus berupa pandas DataFrame.")

    # 2. Normalisasi format & pemetaan ekstensi
    fmt = file_format.lower().strip().lstrip(".")
    ext_map = {
        "csv": ".csv",
        "json": ".json",
        "excel": ".xlsx",
        "xlsx": ".xlsx"
    }

    if fmt not in ext_map:
        raise ValueError(f"Format '{file_format}' tidak didukung. Pilih antara: 'csv', 'json', atau 'excel'.")

    clean_stem = Path(filename).stem
    base_dir = Path(output_dir)

    # Fungsi internal agar logika penyimpanan & logging tetap DRY (tidak berulang)
    def _save_split(split_df: pd.DataFrame, split_name: str, subdir: str) -> Path:
        if split_df.empty:
            print(f"[WARNING] DataFrame {split_name} kosong! File tetap akan disimpan tanpa baris data.")

        # 3. Buat direktori spesifik (data_train / data_test) dan susun nama file
        target_dir = base_dir / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        file_path = target_dir / f"{clean_stem}_{split_name}{ext_map[fmt]}"

        # 4. Proses penyimpanan berdasarkan format
        try:
            if fmt == "csv":
                csv_params = {"index": False, "encoding": "utf-8"}
                csv_params.update(kwargs)
                split_df.to_csv(file_path, **csv_params)

            elif fmt == "json":
                json_params = {"orient": "records", "indent": 4, "force_ascii": False}
                json_params.update(kwargs)
                split_df.to_json(file_path, **json_params)

            elif fmt in ("excel", "xlsx"):
                excel_params = {"index": False, "engine": "openpyxl"}
                excel_params.update(kwargs)
                split_df.to_excel(file_path, **excel_params)

        except ImportError as e:
            raise ImportError(
                "Library 'openpyxl' diperlukan untuk menyimpan ke Excel. "
                "Instal dengan perintah: pip install openpyxl"
            ) from e

        # 5. Ringkasan log penyimpanan
        file_size_kb = file_path.stat().st_size / 1024
        print(f"[SUCCESS] Data {split_name.upper()} berhasil disimpan!")
        print(f"  -> Lokasi  : {file_path.resolve()}")
        print(f"  -> Dimensi : {split_df.shape[0]} baris x {split_df.shape[1]} kolom")
        print(f"  -> Ukuran  : {file_size_kb:.2f} KB\n")

        return file_path

    # 6. Eksekusi penyimpanan ke masing-masing sub-direktori
    train_path = _save_split(train_df, "train", train_subdir)
    test_path = _save_split(test_df, "test", test_subdir)

    # 7. Kembalikan path hanya jika diminta
    if return_path:
        return {"train": train_path, "test": test_path}
    return None