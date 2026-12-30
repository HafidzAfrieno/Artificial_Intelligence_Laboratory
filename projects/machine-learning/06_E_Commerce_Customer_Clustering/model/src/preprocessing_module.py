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

def handle_missing_values(
    df: pd.DataFrame,
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    strategy: str = 'auto',
    custom_strategy: dict = None,
    col_drop_thresh: float = 0.5,
    fill_cat_value: str = 'Unknown',
    reference_df: pd.DataFrame = None
) -> pd.DataFrame:
    """
    Menangani missing values pada fitur numerik dan kategori secara otomatis:
    - Menghapus kolom jika rasio kosong melebihi col_drop_thresh.
    - Numerik ('auto')  : Median jika |skewness| > 0.5, Mean jika simetris.
    - Kategori ('auto') : Modus (most_frequent), atau fill_cat_value jika seluruhnya kosong.
    - Mendukung reference_df (misal X_train) untuk mencegah data leakage saat transformasi X_test.
    """
    clean_df = df.copy()
    ref = reference_df if reference_df is not None else clean_df
    ignore_set = set(ignore_cols or [])
    custom_strategy = custom_strategy or {}

    total_rows = len(clean_df)
    records = []

    # 1. Cek kolom dengan rasio missing melebihi batas col_drop_thresh
    cols_to_drop = []
    for col in clean_df.columns:
        if col in ignore_set:
            continue
        missing_before = int(clean_df[col].isna().sum())
        missing_ratio = (ref[col].isna().sum() / len(ref)) if len(ref) > 0 else 0.0

        if missing_ratio > col_drop_thresh:
            cols_to_drop.append(col)
            records.append({
                "Fitur": col,
                "Tipe Data": "-",
                "Metode": f"Drop Kolom (> {col_drop_thresh*100:.0f}% kosong)",
                "Nilai Imputasi": "Dropped",
                "Kosong Sebelum": missing_before,
                "Kosong Sesudah": 0
            })

    if cols_to_drop:
        clean_df = clean_df.drop(columns=cols_to_drop)

    # 2. Deteksi tipe fitur pada kolom yang tersisa
    num_cols, cat_cols = detect_feature_types(
        df=clean_df,
        cat_threshold=cat_threshold,
        ignore_cols=list(ignore_set),
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    # 3. Imputasi Fitur Numerik
    for col in num_cols:
        missing_before = int(clean_df[col].isna().sum())
        ref_s = ref[col].dropna()
        col_method = custom_strategy.get(col, strategy)

        if col_method == 'auto':
            skew_val = abs(float(ref_s.skew())) if len(ref_s) > 2 else 0.0
            chosen_method = 'median' if skew_val > 0.5 else 'mean'
        else:
            chosen_method = col_method

        if chosen_method == 'median':
            fill_val = float(ref_s.median()) if not ref_s.empty else 0.0
            method_label = "Median (Skewed)" if col_method == 'auto' else "Median"
        elif chosen_method == 'mean':
            fill_val = float(ref_s.mean()) if not ref_s.empty else 0.0
            method_label = "Mean (Simetris)" if col_method == 'auto' else "Mean"
        elif chosen_method == 'mode':
            fill_val = float(ref_s.mode().iloc[0]) if not ref_s.mode().empty else 0.0
            method_label = "Modus"
        else:
            fill_val = chosen_method
            method_label = "Constant Custom"

        if missing_before > 0:
            clean_df[col] = clean_df[col].fillna(fill_val)

        records.append({
            "Fitur": col,
            "Tipe Data": "Numerik",
            "Metode": method_label,
            "Nilai Imputasi": round(fill_val, 4) if isinstance(fill_val, (int, float)) else fill_val,
            "Kosong Sebelum": missing_before,
            "Kosong Sesudah": int(clean_df[col].isna().sum())
        })

    # 4. Imputasi Fitur Kategori
    for col in cat_cols:
        missing_before = int(clean_df[col].isna().sum())
        ref_s = ref[col].dropna()
        col_method = custom_strategy.get(col, strategy)

        if col_method in ('auto', 'mode'):
            if not ref_s.mode().empty:
                fill_val = ref_s.mode().iloc[0]
                method_label = "Modus (Most Frequent)"
            else:
                fill_val = fill_cat_value
                method_label = "Fallback Label"
        elif col_method == 'unknown':
            fill_val = fill_cat_value
            method_label = "Kategori Baru"
        else:
            fill_val = col_method
            method_label = "Constant Custom"

        if missing_before > 0:
            clean_df[col] = clean_df[col].fillna(fill_val)

        records.append({
            "Fitur": col,
            "Tipe Data": "Kategori",
            "Metode": method_label,
            "Nilai Imputasi": fill_val,
            "Kosong Sebelum": missing_before,
            "Kosong Sesudah": int(clean_df[col].isna().sum())
        })

    report_df = pd.DataFrame(records)

    print(f"MISSING VALUE HANDLING REPORT (Total Baris: {total_rows:,})")
    if not report_df.empty:
        display(report_df)
    else:
        display(pd.DataFrame([{"Status": "Clean", "Keterangan": "Tidak ada fitur yang diproses."}]))

    return clean_df


def handle_duplicates(
    df: pd.DataFrame,
    target_col: str = None,
    id_col: str = None,
    keep: str = 'first',
    handle_conflict: str = 'drop_all'
) -> pd.DataFrame:
    """
    Menangani data duplikat secara bertingkat:
    1. Exact Duplicates        : Menghapus baris yang 100% identik di semua kolom.
    2. ID Duplicates           : Menghapus duplikasi pada kolom pengenal unik (jika id_col diisi).
    3. Feature-Target Conflict : Menangani baris dengan fitur X identik tetapi target Y berbeda:
       - 'drop_all'      : Menghapus seluruh baris konflik agar bebas label noise.
       - 'keep_majority' : Mempertahankan kelas target mayoritas pada kelompok fitur tersebut.
       - 'ignore'        : Membiarkan baris konflik apa adanya.
    """
    clean_df = df.copy()
    n_initial = len(clean_df)

    # 1. Hapus Exact Duplicates
    before_exact = len(clean_df)
    clean_df = clean_df.drop_duplicates(keep=keep)
    removed_exact = before_exact - len(clean_df)

    # 2. Hapus ID Duplicates
    removed_id = 0
    if id_col and id_col in clean_df.columns:
        before_id = len(clean_df)
        clean_df = clean_df.drop_duplicates(subset=[id_col], keep=keep)
        removed_id = before_id - len(clean_df)

    # 3. Tangani Feature-Target Conflict
    removed_conflict = 0
    if target_col and target_col in clean_df.columns and handle_conflict != 'ignore':
        ignore = [target_col] + ([id_col] if id_col and id_col in clean_df.columns else [])
        feature_cols = [c for c in clean_df.columns if c not in ignore]

        if feature_cols:
            before_conflict = len(clean_df)
            target_nunique = clean_df.groupby(feature_cols, dropna=False)[target_col].transform('nunique')
            conflict_mask = target_nunique > 1

            if conflict_mask.any():
                if handle_conflict == 'drop_all':
                    clean_df = clean_df[~conflict_mask]
                elif handle_conflict == 'keep_majority':
                    majority_target = clean_df.groupby(feature_cols, dropna=False)[target_col].transform(
                        lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]
                    )
                    clean_df = clean_df[clean_df[target_col] == majority_target]
                    clean_df = clean_df.drop_duplicates(subset=feature_cols, keep=keep)
                else:
                    raise ValueError("Parameter 'handle_conflict' harus 'drop_all', 'keep_majority', atau 'ignore'.")

            removed_conflict = before_conflict - len(clean_df)

    clean_df = clean_df.reset_index(drop=True)
    n_final = len(clean_df)
    total_removed = n_initial - n_final

    report_df = pd.DataFrame([
        {
            "Tahap Pembersihan": "Dataset Awal",
            "Baris Dihapus": 0,
            "Sisa Baris": n_initial,
            "Persentase Tersisa (%)": 100.0
        },
        {
            "Tahap Pembersihan": "1. Hapus Exact Duplicates",
            "Baris Dihapus": removed_exact,
            "Sisa Baris": n_initial - removed_exact,
            "Persentase Tersisa (%)": round(((n_initial - removed_exact) / n_initial) * 100, 2) if n_initial else 0
        },
        {
            "Tahap Pembersihan": f"2. Hapus ID Duplicates ({id_col or 'N/A'})",
            "Baris Dihapus": removed_id,
            "Sisa Baris": n_initial - removed_exact - removed_id,
            "Persentase Tersisa (%)": round(((n_initial - removed_exact - removed_id) / n_initial) * 100, 2) if n_initial else 0
        },
        {
            "Tahap Pembersihan": f"3. Feature-Target Conflict ({handle_conflict})",
            "Baris Dihapus": removed_conflict,
            "Sisa Baris": n_final,
            "Persentase Tersisa (%)": round((n_final / n_initial) * 100, 2) if n_initial else 0
        },
        {
            "Tahap Pembersihan": "Total Setelah Pembersihan",
            "Baris Dihapus": total_removed,
            "Sisa Baris": n_final,
            "Persentase Tersisa (%)": round((n_final / n_initial) * 100, 2) if n_initial else 0
        }
    ])

    print("DUPLICATE HANDLING REPORT")
    display(report_df)

    return clean_df


def handle_outliers(
    df: pd.DataFrame,
    ignore_cols: list = None,
    exclude_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    method: str = 'iqr',
    action: str = 'clip',
    z_threshold: float = 3.0,
    custom_bounds: dict = None,
    reference_df: pd.DataFrame = None
) -> pd.DataFrame:
    """
    Menangani outlier khusus pada fitur numerik murni (hasil filter detect_feature_types):
    - action='clip' : Winsorizing / capping nilai ekstrem ke batas Lower & Upper Bound.
    - action='drop' : Menghapus baris yang mengandung outlier.
    - action='log'  : Transformasi log1p pada fitur numerik non-negatif yang memiliki outlier.
    - exclude_cols  : Fitur numerik yang sengaja dibiarkan (misal penting secara klinis).
    - custom_bounds : Kamus batas manual per kolom, contoh: {'chol': (100, 400)}.
    """
    clean_df = df.copy()
    ref = reference_df if reference_df is not None else clean_df
    custom_bounds = custom_bounds or {}

    combined_ignore = list(set((ignore_cols or []) + (exclude_cols or [])))
    num_cols, _ = detect_feature_types(
        df=clean_df,
        cat_threshold=cat_threshold,
        ignore_cols=combined_ignore,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    records = []
    drop_mask_total = pd.Series(False, index=clean_df.index)

    for col in num_cols:
        s = clean_df[col]
        ref_s = ref[col].dropna()
        if ref_s.empty:
            continue

        min_before, max_before = round(float(s.min()), 3), round(float(s.max()), 3)

        # Tentukan batas bawah & atas (dari custom_bounds atau metode statistik)
        if col in custom_bounds:
            lower, upper = custom_bounds[col]
            bound_source = "Custom Bounds"
        elif method.lower() == 'iqr':
            q1, q3 = ref_s.quantile(0.25), ref_s.quantile(0.75)
            iqr = q3 - q1
            lower = float(q1 - 1.5 * iqr)
            upper = float(q3 + 1.5 * iqr)
            bound_source = "IQR (1.5x)"
        elif method.lower() == 'zscore':
            mean, std = float(ref_s.mean()), float(ref_s.std())
            lower = mean - z_threshold * std
            upper = mean + z_threshold * std
            bound_source = f"Z-Score ({z_threshold}x)"
        else:
            raise ValueError("Parameter 'method' harus bernilai 'iqr' atau 'zscore'.")

        out_mask = (s < lower) | (s > upper)
        n_out = int(out_mask.sum())

        if action.lower() == 'clip':
            clean_df[col] = clean_df[col].clip(lower=lower, upper=upper)
            aksi_label = f"Clip / Capping ({bound_source})"
        elif action.lower() == 'drop':
            drop_mask_total = drop_mask_total | out_mask.fillna(False)
            aksi_label = f"Drop Baris ({bound_source})"
        elif action.lower() == 'log':
            if n_out > 0 and s.min() >= 0:
                clean_df[col] = np.log1p(clean_df[col])
                aksi_label = "Log1p Transform"
            else:
                aksi_label = "Dilewati (Tidak perlu/negatif)"
        else:
            raise ValueError("Parameter 'action' harus bernilai 'clip', 'drop', atau 'log'.")

        min_after = round(float(clean_df[col].min()), 3)
        max_after = round(float(clean_df[col].max()), 3)

        records.append({
            "Fitur Numerik": col,
            "Aksi": aksi_label,
            "Outlier Terdeteksi": n_out,
            "Lower Bound": round(lower, 3),
            "Upper Bound": round(upper, 3),
            "Min -> Max (Sebelum)": f"{min_before} -> {max_before}",
            "Min -> Max (Sesudah)": f"{min_after} -> {max_after}"
        })

    if action.lower() == 'drop' and drop_mask_total.any():
        clean_df = clean_df[~drop_mask_total].reset_index(drop=True)

    report_df = pd.DataFrame(records)

    print(f"OUTLIER HANDLING REPORT (Metode: {method.upper()} | Aksi: {action.upper()})")
    if not report_df.empty:
        display(report_df)
    else:
        display(pd.DataFrame([{"Status": "Info", "Keterangan": "Tidak ada fitur numerik yang diproses."}]))

    return clean_df

def convert_data_types(
    df: pd.DataFrame,
    dtype_map: dict = None,
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    datetime_cols: list = None,
    datetime_format: str = None,
    cat_as_category: bool = True
) -> pd.DataFrame:
    """
    Memperbaiki dan mengonversi tipe data kolom secara fleksibel (manual maupun otomatis):
    1. Manual Override (`dtype_map`) : Mengonversi kolom sesuai kamus tipe data yang ditentukan pengguna
       (mendukung: 'int', 'int64', 'Int64', 'float', 'float32', 'str', 'string', 'object',
       'category', 'bool', 'datetime', atau tipe Python seperti int, float, str, bool).
    2. Datetime Parsing (`datetime_cols`) : Mengonversi kolom tanggal ke datetime64.
    3. Auto Detection (`detect_feature_types`) : Merapikan sisa kolom secara otomatis
       (string angka -> numerik, float bulat -> int64, teks kategori -> category/string bersih).

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset yang akan diperbaiki tipe datanya.
    dtype_map : dict, optional
        Kamus pemetaan kolom ke tipe data target, contoh:
        {'age': 'int64', 'cp': 'category', 'oldpeak': 'float32', 'status': 'bool'}.
    ignore_cols : list, optional
        Daftar kolom yang diabaikan dari konversi otomatis.
    cat_threshold : int, default=15
        Batas nilai unik maksimal agar kolom angka dianggap kategorik pada mode otomatis.
    force_categorical : list, optional
        Daftar kolom yang dipaksa masuk ke kategori pada mode otomatis.
    force_numeric : list, optional
        Daftar kolom yang dipaksa masuk ke numerik pada mode otomatis.
    datetime_cols : list, optional
        Daftar kolom yang akan dikonversi ke datetime64.
    datetime_format : str, optional
        Format tanggal eksplisit (misal '%Y-%m-%d') jika diperlukan saat parsing datetime.
    cat_as_category : bool, default=True
        Jika True, fitur kategori teks otomatis diubah menjadi tipe 'category'.

    Returns:
    --------
    pd.DataFrame : DataFrame dengan tipe data yang sudah diperbarui.
    """
    clean_df = df.copy()
    dtype_map = dtype_map or {}
    ignore_set = set(ignore_cols or [])
    datetime_set = set(datetime_cols or [])
    force_cat_set = set(force_categorical or [])

    # Validasi nama kolom di dtype_map
    missing_cols = [col for col in dtype_map if col not in clean_df.columns]
    if missing_cols:
        raise ValueError(f"Kolom berikut pada 'dtype_map' tidak ditemukan dalam DataFrame: {missing_cols}")

    dtypes_before = clean_df.dtypes.astype(str).to_dict()
    conversion_source = {}

    # --------------------------------------------------------------------------
    # 1. KONVERSI MANUAL SESUAI PERMINTAAN PENGGUNA (dtype_map)
    # --------------------------------------------------------------------------
    for col, target_type in dtype_map.items():
        if isinstance(target_type, type):
            type_key = target_type.__name__.lower()
        else:
            type_key = str(target_type).strip()

        type_lower = type_key.lower()

        if type_lower in ('datetime', 'datetime64', 'datetime64[ns]'):
            clean_df[col] = pd.to_datetime(clean_df[col], format=datetime_format, errors='coerce')
            note = "Manual (Datetime)"

        elif type_lower in ('bool', 'boolean'):
            if pd.api.types.is_numeric_dtype(clean_df[col]):
                clean_df[col] = clean_df[col].map({1: True, 0: False, 1.0: True, 0.0: False}).astype('boolean' if clean_df[col].isna().any() else 'bool')
            else:
                bool_map = {'true': True, '1': True, 'yes': True, 'y': True, 'false': False, '0': False, 'no': False, 'n': False}
                mapped = clean_df[col].astype(str).str.strip().str.lower().map(bool_map)
                clean_df[col] = mapped.astype('boolean' if mapped.isna().any() else 'bool')
            note = "Manual (Boolean)"

        elif type_lower == 'category':
            if not pd.api.types.is_numeric_dtype(clean_df[col]):
                clean_df[col] = clean_df[col].where(clean_df[col].isna(), clean_df[col].astype(str).str.strip())
            clean_df[col] = clean_df[col].astype('category')
            note = "Manual (Category)"

        elif type_lower in ('str', 'string', 'object'):
            if type_lower == 'string':
                clean_df[col] = clean_df[col].where(clean_df[col].isna(), clean_df[col].astype(str).str.strip()).astype('string')
            else:
                clean_df[col] = clean_df[col].where(clean_df[col].isna(), clean_df[col].astype(str).str.strip()).astype('object')
            note = f"Manual ({type_key})"

        elif type_lower in ('int', 'int8', 'int16', 'int32', 'int64', 'uint8', 'uint16', 'uint32', 'uint64'):
            num_s = pd.to_numeric(clean_df[col], errors='coerce')
            if num_s.isna().any():
                nullable_type = type_key.capitalize() if type_lower.startswith('int') else 'Int64'
                clean_df[col] = num_s.round().astype(nullable_type)
                note = f"Manual ({nullable_type} - ada NaN)"
            else:
                target_int = 'int64' if type_lower == 'int' else type_key
                clean_df[col] = num_s.round().astype(target_int)
                note = f"Manual ({target_int})"

        elif type_lower in ('float', 'float16', 'float32', 'float64'):
            target_float = 'float64' if type_lower == 'float' else type_key
            clean_df[col] = pd.to_numeric(clean_df[col], errors='coerce').astype(target_float)
            note = f"Manual ({target_float})"

        else:
            clean_df[col] = clean_df[col].astype(target_type)
            note = f"Manual ({type_key})"

        conversion_source[col] = note

    manual_cols_set = set(dtype_map.keys())

    # --------------------------------------------------------------------------
    # 2. KONVERSI DATETIME TAMBAHAN (datetime_cols)
    # --------------------------------------------------------------------------
    for col in datetime_set:
        if col in clean_df.columns and col not in (ignore_set | manual_cols_set):
            clean_df[col] = pd.to_datetime(clean_df[col], format=datetime_format, errors='coerce')
            conversion_source[col] = "Datetime"

    # --------------------------------------------------------------------------
    # 3. KONVERSI OTOMATIS UNTUK SISA KOLOM LAINNYA
    # --------------------------------------------------------------------------
    locked_cols = ignore_set | datetime_set | manual_cols_set

    for col in clean_df.columns:
        if col in locked_cols or col in force_cat_set:
            continue
        if pd.api.types.is_object_dtype(clean_df[col]) or pd.api.types.is_string_dtype(clean_df[col]):
            stripped = clean_df[col].dropna().astype(str).str.strip()
            if not stripped.empty:
                converted = pd.to_numeric(stripped, errors='coerce')
                if converted.notna().all():
                    clean_df[col] = pd.to_numeric(clean_df[col].astype(str).str.strip(), errors='coerce')

    num_cols, cat_cols = detect_feature_types(
        df=clean_df,
        cat_threshold=cat_threshold,
        ignore_cols=list(locked_cols),
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    for col in num_cols:
        s = clean_df[col].dropna()
        if not s.empty and (s % 1 == 0).all() and clean_df[col].isna().sum() == 0:
            clean_df[col] = clean_df[col].astype('int64')
        else:
            clean_df[col] = clean_df[col].astype('float64')
        conversion_source[col] = "Auto (Numerik)"

    for col in cat_cols:
        if pd.api.types.is_numeric_dtype(clean_df[col]):
            s = clean_df[col].dropna()
            if not s.empty and (s % 1 == 0).all() and clean_df[col].isna().sum() == 0:
                clean_df[col] = clean_df[col].astype('int64')
        else:
            clean_df[col] = clean_df[col].where(clean_df[col].isna(), clean_df[col].astype(str).str.strip())
            if cat_as_category:
                clean_df[col] = clean_df[col].astype('category')
        conversion_source[col] = "Auto (Kategori)"

    # --------------------------------------------------------------------------
    # 4. SUSUN LAPORAN PERBANDINGAN TIPE DATA
    # --------------------------------------------------------------------------
    records = []
    for col in clean_df.columns:
        before_t = dtypes_before[col]
        after_t = str(clean_df[col].dtype)
        if col in ignore_set and col not in manual_cols_set:
            status = "Diabaikan (Ignore)"
            source = "-"
        else:
            status = "Diubah" if before_t != after_t else "Tetap"
            source = conversion_source.get(col, "Auto")

        records.append({
            "Kolom": col,
            "Tipe Sebelum": before_t,
            "Tipe Sesudah": after_t,
            "Metode / Sumber": source,
            "Status": status
        })

    report_df = pd.DataFrame(records)

    print("DATA TYPE CONVERSION REPORT")
    display(report_df)

    return clean_df