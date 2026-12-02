import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from IPython.display import display
from matplotlib.patches import Patch
from src.feature_engineering_module import detect_feature_types

def missing_value_analyze(
    df: pd.DataFrame,
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    only_missing: bool = True,
    figsize: tuple = (11, 5.5)
) -> None:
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

    if summary_df.empty:
        print("Tidak ada fitur yang dianalisis.")
        return

    is_clean = (summary_df["Jumlah Kosong"].sum() == 0)

    # Jika ada missing value dan only_missing=True, filter hanya kolom yang kosong;
    # Jika data bersih (0 missing), tampilkan seluruh fitur agar grafik tetap informatif.
    if only_missing and not is_clean:
        summary_df = summary_df[summary_df["Jumlah Kosong"] > 0]

    summary_df = summary_df.sort_values(
        by=["Jumlah Kosong", "Fitur"], ascending=[False, True]
    ).reset_index(drop=True)

    # Tampilkan ringkasan DataFrame (1 kali via display)
    display_df = summary_df.drop(columns=["Label Visual"])
    status_header = "DATA BERSIH (0 Missing Values)" if is_clean else "TERDETEKSI DATA KOSONG"

    print(f"RINGKASAN DETEKSI DATA KOSONG: {status_header} (Total Baris: {total_rows:,})")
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

    if is_clean:
        max_val = max(total_rows, 10)
        ax.set_xlim(0, max_val * 1.25)
        ax.set_title(
            "Deteksi Data Kosong — DATA BERSIH (0 Missing Values)",
            fontsize=13.5, fontweight="bold", color="#15803D", pad=14
        )
        # Banner informasi di area grafik bahwa dataset bersih
        ax.text(
            0.68, 0.5,
            f"DATA BERSIH\nTidak ditemukan missing values\n(0 dari {total_rows:,} baris)",
            transform=ax.transAxes,
            ha="center", va="center",
            fontsize=11, fontweight="bold", color="#15803D",
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#DCFCE7", edgecolor="#22C55E", linewidth=1.5)
        )
    else:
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

def duplicate_analysis(
    df: pd.DataFrame,
    target_col: str = None,
    id_col: str = None,
    plot: bool = True,
    max_preview: int = 10
) -> None:
    """
    Menganalisis 3 jenis duplikasi data, menampilkannya dalam bentuk DataFrame
    serta visualisasi, dan mengembalikan None.
    """
    n_total = len(df)
    exact_dup_mask = df.duplicated(keep='first')
    exact_dup_count = int(exact_dup_mask.sum())

    # 1. Cek duplikasi berdasarkan ID
    if id_col and id_col in df.columns:
        id_dup_mask = df.duplicated(subset=[id_col], keep='first')
        id_dup_count = int(id_dup_mask.sum())
    else:
        id_dup_count = 0

    # 2. Cek konflik fitur X sama tapi target Y berbeda
    conflict_count = 0
    conflict_mask = pd.Series(False, index=df.index)
    if target_col and target_col in df.columns:
        ignore = [target_col] + ([id_col] if id_col and id_col in df.columns else [])
        feature_cols = [c for c in df.columns if c not in ignore]
        if feature_cols:
            target_nunique_per_x = df.groupby(feature_cols, dropna=False)[target_col].transform('nunique')
            conflict_mask = target_nunique_per_x > 1
            conflict_count = int(conflict_mask.sum())

    clean_rows = n_total - exact_dup_count

    summary_df = pd.DataFrame([
        {"Kategori Pengecekan": "Total Baris Dataset", "Jumlah": n_total, "Persentase (%)": 100.0},
        {"Kategori Pengecekan": "Baris Unik (Clean)", "Jumlah": clean_rows, "Persentase (%)": round((clean_rows / n_total) * 100, 2) if n_total else 0},
        {"Kategori Pengecekan": "Exact Duplicates (Semua Kolom)", "Jumlah": exact_dup_count, "Persentase (%)": round((exact_dup_count / n_total) * 100, 2) if n_total else 0},
        {"Kategori Pengecekan": f"ID Duplicates ({id_col or 'N/A'})", "Jumlah": id_dup_count, "Persentase (%)": round((id_dup_count / n_total) * 100, 2) if n_total else 0},
        {"Kategori Pengecekan": "Feature-Target Conflict (Noise)", "Jumlah": conflict_count, "Persentase (%)": round((conflict_count / n_total) * 100, 2) if n_total else 0},
    ])

    print("DUPLICATE ANALYSIS REPORT")
    display(summary_df)

    # Tampilkan preview DataFrame jika ditemukan baris duplikat atau konflik
    if exact_dup_count > 0:
        print(f"\nPreview Exact Duplicates (Menampilkan maks. {max_preview} baris):")
        display(df[exact_dup_mask].head(max_preview))

    if conflict_count > 0:
        print(f"\nPreview Feature-Target Conflict (Menampilkan maks. {max_preview} baris):")
        display(df[conflict_mask].head(max_preview))

    if plot and n_total > 0:
        sns.set_theme(style="whitegrid")
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={'width_ratios': [1.4, 1]})
        fig.suptitle("Data Quality: Duplicate Analysis", fontsize=15, fontweight='bold', y=1.02)

        # Plot Kiri: Horizontal Bar Chart Rincian Jenis Duplikat
        categories = [
            "Exact Duplicates\n(100% Identik)",
            f"ID Duplicates\n({id_col if id_col else 'Tidak Diset'})",
            "Feature-Target\nConflict (Noise)"
        ]
        values = [exact_dup_count, id_dup_count, conflict_count]
        colors = ["#DC2626", "#D97706", "#7C3AED"]

        bars = axes[0].barh(categories[::-1], values[::-1], color=colors[::-1], height=0.55, edgecolor="white")
        max_val = max(values) if max(values) > 0 else 10
        axes[0].set_xlim(0, max_val * 1.25)
        axes[0].set_title("Rincian Temuan Duplikasi & Konflik", fontsize=12, fontweight='bold')
        axes[0].set_xlabel("Jumlah Baris", fontsize=10.5)

        for bar, val in zip(bars, values[::-1]):
            pct = (val / n_total) * 100
            axes[0].text(
                val + (max_val * 0.02),
                bar.get_y() + bar.get_height() / 2,
                f"{val:,} baris ({pct:.2f}%)",
                va='center', ha='left', fontsize=9.5, fontweight='bold', color="#0F172A"
            )

        # Plot Kanan: Donut Chart Proporsi Baris Bersih vs Exact Duplicates
        donut_labels = ["Baris Unik (Clean)", "Exact Duplicates"]
        donut_vals = [clean_rows, exact_dup_count]
        donut_colors = ["#2563EB", "#EF4444"]

        _, _, autotexts = axes[1].pie(
            donut_vals,
            labels=donut_labels,
            autopct='%1.1f%%',
            startangle=140,
            colors=donut_colors,
            pctdistance=0.78,
            wedgeprops={'width': 0.42, 'edgecolor': 'white', 'linewidth': 2},
            textprops={'fontsize': 10, 'fontweight': 'bold'}
        )
        for autotext in autotexts:
            autotext.set_color("white")

        axes[1].text(0, 0, f"Total\n{n_total:,}", ha='center', va='center', fontsize=11, fontweight='bold', color="#1E293B")
        axes[1].set_title("Proporsi Kebersihan Baris", fontsize=12, fontweight='bold')

        plt.tight_layout()
        plt.show()

def outlier_analysis(
    df: pd.DataFrame,
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    method: str = 'iqr',
    z_threshold: float = 3.0,
    plot: bool = True,
    n_cols: int = 3
) -> None:
    """
    Mendeteksi nilai ekstrem pada fitur numerik murni (hasil filter detect_feature_types),
    menampilkan laporan DataFrame & visualisasinya, dan mengembalikan None.
    """
    num_cols, _ = detect_feature_types(
        df=df,
        cat_threshold=cat_threshold,
        ignore_cols=ignore_cols,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    records = []
    bounds_map = {}

    for col in num_cols:
        s = df[col].dropna()
        if s.empty:
            continue

        if method.lower() == 'iqr':
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outlier_mask = (s < lower) | (s > upper)
        elif method.lower() == 'zscore':
            mean, std = s.mean(), s.std()
            lower = mean - z_threshold * std
            upper = mean + z_threshold * std
            outlier_mask = np.abs((s - mean) / std) > z_threshold if std > 0 else pd.Series(False, index=s.index)
        else:
            raise ValueError("Parameter 'method' harus bernilai 'iqr' atau 'zscore'.")

        n_out = int(outlier_mask.sum())
        pct_out = round((n_out / len(s)) * 100, 2)

        bounds_map[col] = (lower, upper, n_out, pct_out)
        records.append({
            "Fitur Numerik": col,
            "Jumlah Outlier": n_out,
            "Persentase (%)": pct_out,
            "Min": round(s.min(), 3),
            "Lower Bound": round(lower, 3),
            "Upper Bound": round(upper, 3),
            "Max": round(s.max(), 3)
        })

    outlier_df = pd.DataFrame(records).sort_values(by="Persentase (%)", ascending=False).reset_index(drop=True) if records else pd.DataFrame()

    print(f"OUTLIER ANALYSIS REPORT (Metode: {method.upper()})")
    if not outlier_df.empty:
        display(outlier_df)
    else:
        print("Tidak ada fitur numerik untuk dianalisis.")
        return

    if plot and not outlier_df.empty:
        sns.set_theme(style="whitegrid")

        # Visualisasi 1: Horizontal Bar Chart Persentase Outlier per Fitur
        plot_rank = outlier_df.sort_values(by="Persentase (%)", ascending=True)
        fig, ax = plt.subplots(figsize=(10, max(4, len(plot_rank) * 0.45)))

        bar_colors = [
            "#DC2626" if pct > 5.0 else ("#F59E0B" if pct > 0 else "#10B981")
            for pct in plot_rank["Persentase (%)"]
        ]
        bars = ax.barh(plot_rank["Fitur Numerik"], plot_rank["Persentase (%)"], color=bar_colors, height=0.6, edgecolor="white")

        ax.axvline(5.0, color="#DC2626", linestyle="--", linewidth=1.2, label="Batas Perhatian (5%)")
        max_pct = max(plot_rank["Persentase (%)"].max(), 6.0)
        ax.set_xlim(0, max_pct * 1.25)
        ax.set_title(f"Persentase Outlier per Fitur Numerik (Metode: {method.upper()})", fontsize=13, fontweight='bold', pad=12)
        ax.set_xlabel("Persentase Outlier (%)", fontsize=10.5)
        ax.set_ylabel("Fitur Numerik", fontsize=10.5)
        ax.legend(loc="lower right", frameon=True, facecolor="#F8FAFC")

        for bar, (_, row) in zip(bars, plot_rank.iterrows()):
            val = row["Persentase (%)"]
            cnt = int(row["Jumlah Outlier"])
            ax.text(
                val + (max_pct * 0.015),
                bar.get_y() + bar.get_height() / 2,
                f"{val:.2f}% ({cnt:,})",
                va='center', ha='left', fontsize=9, fontweight='bold', color="#0F172A"
            )

        plt.tight_layout()
        plt.show()

        # Visualisasi 2: Grid Boxplot dengan Garis Batas Lower & Upper Bound
        ordered_cols = outlier_df["Fitur Numerik"].tolist()
        n_features = len(ordered_cols)
        n_rows = math.ceil(n_features / n_cols)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 3.8 * n_rows))
        axes = np.array(axes).flatten()
        fig.suptitle(
            f"Sebaran Boxplot & Garis Batas Outlier ({method.upper()})",
            fontsize=15, fontweight='bold', y=1.02
        )

        for idx, col in enumerate(ordered_cols):
            ax = axes[idx]
            series = df[col].dropna()
            lower, upper, n_out, pct_out = bounds_map[col]

            sns.boxplot(
                x=series,
                ax=ax,
                color="#3B82F6",
                width=0.4,
                flierprops=dict(marker='o', markerfacecolor='#DC2626', markeredgecolor='white', markersize=5.5)
            )

            ax.axvline(lower, color='#DC2626', linestyle='--', linewidth=1.3, label=f"Lower: {lower:.2f}")
            ax.axvline(upper, color='#D97706', linestyle='--', linewidth=1.3, label=f"Upper: {upper:.2f}")

            title_color = "#DC2626" if n_out > 0 else "#1E293B"
            ax.set_title(
                f"{col}\nOutlier: {n_out:,} ({pct_out:.2f}%)",
                fontsize=11, fontweight='bold', color=title_color
            )
            ax.set_xlabel("")
            ax.legend(fontsize=8, loc="upper right", frameon=True, facecolor="#F8FAFC")

        for j in range(idx + 1, len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        plt.show()

def inconsistency_analysis(
    df: pd.DataFrame,
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    domain_rules: dict = None,
    suspicious_values: list = None
) -> None:
    """
    Mendeteksi inkonsistensi format teks, placeholder tersembunyi, pelanggaran aturan domain,
    dan kolom zero-variance, menampilkannya dalam DataFrame, dan mengembalikan None.
    """
    ignore_set = set(ignore_cols or [])
    default_suspicious = {'?', '-', '--', 'n/a', 'na', 'null', 'none', 'unknown', ''}
    if suspicious_values is not None:
        default_suspicious.update(str(v).strip().lower() for v in suspicious_values)

    _, cat_cols = detect_feature_types(
        df=df,
        cat_threshold=cat_threshold,
        ignore_cols=list(ignore_set),
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    findings = []
    for col in df.columns:
        if col in ignore_set:
            continue

        s = df[col].dropna()

        # 1. Cek Zero-Variance / Constant Column
        if s.nunique() <= 1:
            findings.append({
                "Kolom": col,
                "Jenis Masalah": "Constant / Zero-Variance",
                "Jumlah Baris": len(df),
                "Detail": f"Hanya memiliki {s.nunique()} nilai unik"
            })

        # 2. Cek Inkonsistensi Teks pada Fitur Kategori Non-Numerik
        if col in cat_cols and not pd.api.types.is_numeric_dtype(s):
            str_s = s.astype(str)
            normalized = str_s.str.strip().str.lower()
            if str_s.nunique() != normalized.nunique():
                diff = str_s.nunique() - normalized.nunique()
                findings.append({
                    "Kolom": col,
                    "Jenis Masalah": "Inkonsistensi Kapitalisasi / Spasi",
                    "Jumlah Baris": int((str_s != str_s.str.strip()).sum()),
                    "Detail": f"{diff} variasi kategori duplikat karena huruf besar/spasi"
                })

        # 3. Cek Placeholder Missing Value Tersembunyi
        str_lower = s.astype(str).str.strip().str.lower()
        susp_mask = str_lower.isin(default_suspicious)
        if susp_mask.any():
            found_vals = s[susp_mask].unique().tolist()[:5]
            findings.append({
                "Kolom": col,
                "Jenis Masalah": "Placeholder / Nilai Mencurigakan",
                "Jumlah Baris": int(susp_mask.sum()),
                "Detail": f"Ditemukan karakter/nilai: {found_vals}"
            })

        # 4. Cek Pelanggaran Aturan Domain
        if domain_rules and col in domain_rules and pd.api.types.is_numeric_dtype(s):
            min_valid, max_valid = domain_rules[col]
            invalid_mask = (s < min_valid) | (s > max_valid)
            if invalid_mask.any():
                findings.append({
                    "Kolom": col,
                    "Jenis Masalah": "Pelanggaran Aturan Domain",
                    "Jumlah Baris": int(invalid_mask.sum()),
                    "Detail": f"Nilai di luar rentang [{min_valid}, {max_valid}] (Min={s.min()}, Max={s.max()})"
                })

    inconsistency_df = pd.DataFrame(findings)

    print("DATA INCONSISTENCY REPORT")
    if not inconsistency_df.empty:
        display(inconsistency_df)
    else:
        display(pd.DataFrame([{"Status": "Clean", "Keterangan": "Tidak ditemukan inkonsistensi format, placeholder, maupun aturan domain."}]))