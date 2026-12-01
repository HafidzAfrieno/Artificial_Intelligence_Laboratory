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

def missing_value_analyze(
    df: pd.DataFrame,
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    only_missing: bool = True,
    figsize: tuple = (11, 5.5)
) -> pd.DataFrame:
    """
    Mendeteksi data kosong (missing values) dengan menampilkan ringkasan DataFrame
    dan visualisasi Horizontal Bar Chart yang dilengkapi informasi:
    - Jumlah & persentase data kosong
    - Nilai Skewness (untuk data numerik)
    - Label 'categori' (untuk data kategori)

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset yang akan diperiksa.
    ignore_cols : list, optional
        Kolom yang diabaikan dari pemeriksaan (misal: kolom ID).
    cat_threshold : int, default=15
        Batas nilai unik maksimal agar kolom angka dianggap kategorik ter-encoding.
    force_categorical : list, optional
        Daftar kolom yang dipaksa masuk ke kategori.
    force_numeric : list, optional
        Daftar kolom yang dipaksa masuk ke numerik.
    only_missing : bool, default=True
        Jika True, hanya menampilkan kolom yang memiliki data kosong.
        Jika False, menampilkan seluruh kolom.
    figsize : tuple, default=(11, 5.5)
        Ukuran dasar figure visualisasi.

    Returns:
    --------
    pd.DataFrame : Tabel ringkasan missing values.
    """
    num_cols, cat_cols = detect_feature_types(
        df=df,
        cat_threshold=cat_threshold,
        ignore_cols=ignore_cols,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    total_rows = len(df)
    records = []

    for col in num_cols + cat_cols:
        missing_count = int(df[col].isna().sum())
        missing_pct = (missing_count / total_rows * 100) if total_rows > 0 else 0.0

        if col in num_cols:
            s = df[col].dropna()
            skew_val = round(float(s.skew()), 2) if len(s) > 2 else np.nan
            tipe_label = "Numerik"
            keterangan = f"Skew: {skew_val:.2f}" if pd.notna(skew_val) else "Skew: NaN"
        else:
            skew_val = np.nan
            tipe_label = "categori"
            keterangan = "categori"

        records.append({
            "Fitur": col,
            "Tipe Data": tipe_label,
            "Jumlah Kosong": missing_count,
            "Persentase (%)": round(missing_pct, 2),
            "Skewness": skew_val,
            "Label Visual": keterangan
        })

    summary_df = pd.DataFrame(records)

    # Cek apakah ada nilai kosong sebelum menampilkan tabel & grafik
    if summary_df.empty or summary_df["Jumlah Kosong"].sum() == 0:
        print("Tidak terdeteksi nilai kosong")
        return None

    if only_missing:
        summary_df = summary_df[summary_df["Jumlah Kosong"] > 0]

    summary_df = summary_df.sort_values(
        by=["Jumlah Kosong", "Fitur"], ascending=[False, True]
    ).reset_index(drop=True)

    # Tampilkan ringkasan DataFrame
    display_df = summary_df.drop(columns=["Label Visual"])
    print(f"=== RINGKASAN DETEKSI DATA KOSONG (Total Baris: {total_rows:,}) ===")
    display(display_df)

    # Visualisasi Horizontal Bar Chart
    plot_df = summary_df.iloc[::-1].copy()
    sns.set_theme(style="whitegrid")

    fig_height = max(figsize[1], len(plot_df) * 0.48)
    fig, ax = plt.subplots(figsize=(figsize[0], fig_height))

    colors = ["#2563EB" if t == "Numerik" else "#0D9488" for t in plot_df["Tipe Data"]]
    bars = ax.barh(
        plot_df["Fitur"],
        plot_df["Jumlah Kosong"],
        color=colors,
        edgecolor="white",
        height=0.62
    )

    max_val = plot_df["Jumlah Kosong"].max()
    ax.set_xlim(0, max_val * 1.35)
    ax.set_title(
        "Deteksi Data Kosong (Jumlah Missing, Skewness & Kategori)",
        fontsize=13.5, fontweight="bold", pad=14
    )
    ax.set_xlabel("Jumlah Data Kosong (Baris)", fontsize=11)
    ax.set_ylabel("Fitur", fontsize=11)

    legend_handles = [
        Patch(facecolor="#2563EB", label="Numerik (menampilkan nilai Skew)"),
        Patch(facecolor="#0D9488", label="Kategori (label 'categori')")
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="#F8FAFC")

    offset = max_val * 0.018
    for bar, (_, row) in zip(bars, plot_df.iterrows()):
        count = int(row["Jumlah Kosong"])
        pct = row["Persentase (%)"]
        info_tag = row["Label Visual"]

        ax.text(
            count + offset,
            bar.get_y() + bar.get_height() / 2,
            f"{count:,} ({pct:.1f}%)  |  {info_tag}",
            va="center",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            color="#0F172A"
        )

    plt.tight_layout()
    plt.show()

    return display_df