import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display
from matplotlib.patches import Patch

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

