import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from matplotlib.patches import Patch
from pathlib import Path
from typing import Optional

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
    return_path: bool = False,
    **kwargs
) -> Optional[Path]:
    """
    Menyimpan DataFrame bersih ke direktori tujuan dalam format CSV, JSON, atau Excel.

    Parameters:
    -----------
    df : pd.DataFrame
        DataFrame yang sudah dibersihkan.
    filename : str, default="data_clean"
        Nama file output (dengan atau tanpa ekstensi).
    file_format : str, default="csv"
        Format file tujuan: 'csv', 'json', atau 'excel' (bisa juga 'xlsx').
    output_dir : str, default="dataset/processed"
        Path direktori penyimpanan.
    return_path : bool, default=False
        Jika True, mengembalikan objek Path lokasi file yang disimpan.
    **kwargs :
        Argumen tambahan untuk fungsi pandas (misal: sep=';', orient='records').

    Returns:
    --------
    Optional[Path]
        Objek Path lokasi file jika return_path=True, selain itu None.
    """
    # 1. Validasi input DataFrame
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input 'df' harus berupa pandas DataFrame.")
    if df.empty:
        print("[WARNING] DataFrame kosong! File tetap akan disimpan tanpa baris data.")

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

    # 3. Buat direktori secara otomatis jika belum ada
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    # 4. Pastikan ekstensi file bersih
    clean_stem = Path(filename).stem
    file_path = target_dir / f"{clean_stem}{ext_map[fmt]}"

    # 5. Proses penyimpanan berdasarkan format
    try:
        if fmt == "csv":
            csv_params = {"index": False, "encoding": "utf-8"}
            csv_params.update(kwargs)
            df.to_csv(file_path, **csv_params)

        elif fmt == "json":
            json_params = {"orient": "records", "indent": 4, "force_ascii": False}
            json_params.update(kwargs)
            df.to_json(file_path, **json_params)

        elif fmt in ("excel", "xlsx"):
            excel_params = {"index": False, "engine": "openpyxl"}
            excel_params.update(kwargs)
            df.to_excel(file_path, **excel_params)

    except ImportError as e:
        raise ImportError(
            "Library 'openpyxl' diperlukan untuk menyimpan ke Excel. "
            "Instal dengan perintah: pip install openpyxl"
        ) from e

    # 6. Ringkasan log penyimpanan
    file_size_kb = file_path.stat().st_size / 1024
    print(f"[SUCCESS] Data berhasil disimpan!")
    print(f"  -> Lokasi  : {file_path.resolve()}")
    print(f"  -> Dimensi : {df.shape[0]} baris x {df.shape[1]} kolom")
    print(f"  -> Ukuran  : {file_size_kb:.2f} KB\n")

    # 7. Kembalikan path hanya jika diminta
    if return_path:
        return file_path
    return None