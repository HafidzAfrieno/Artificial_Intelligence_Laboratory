import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
import math
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from src.feature_engineering_module import detect_feature_types
from IPython.display import display


def analyze_target(
    df: pd.DataFrame, 
    target_col: str, 
    task: str = 'auto', 
    cat_threshold: int = 15,
    label_map: dict = None, 
    bins: int = 20
):
    """
    Melakukan Target Analysis dengan deteksi otomatis berbasis detect_feature_types().
    
    Parameters:
    -----------
    cat_threshold : int, default=15
        Batas nilai unik maksimal agar target angka tetap dianggap klasifikasi (encoded).
    label_map : dict, optional
        Kamus untuk menerjemahkan label encoded pada visualisasi (misal: {0: 'No', 1: 'Yes'}).
    """
    if target_col not in df.columns:
        raise ValueError(f"Kolom '{target_col}' tidak ditemukan dalam DataFrame.")
    
    # 1. Gunakan detect_feature_types() untuk menentukan task secara otomatis
    if task == 'auto':
        num_cols, cat_cols = detect_feature_types(
            df[[target_col]], 
            cat_threshold=cat_threshold, 
            verbose=False
        )
        task = 'classification' if target_col in cat_cols else 'regression'

    target_series = df[target_col].dropna().copy()
    missing_count = df[target_col].isna().sum()
    is_encoded_num = pd.api.types.is_numeric_dtype(df[target_col])

    # Rapikan angka float bulat (misal 1.0 -> 1) agar tampilan label bersih jika encoded
    if task == 'classification' and is_encoded_num and (target_series % 1 == 0).all():
        target_series = target_series.astype(int)

    # Terapkan mapping label jika disediakan
    if task == 'classification' and label_map is not None:
        target_series = target_series.map(label_map).fillna(target_series)

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(f"Target Analysis: '{target_col}' [{task.upper()}]", fontsize=15, fontweight='bold', y=1.02)

    # ==========================================
    # 2. VISUALISASI KLASIFIKASI (Bar & Pie)
    # ==========================================
    if task.lower() == 'classification':
        counts = target_series.value_counts()
        percentages = target_series.value_counts(normalize=True) * 100
        
        status_enc = "Sudah Encoded (Numerik)" if is_encoded_num else "Belum Encoded (Teks/Kategori)"
        summary_df = pd.DataFrame({'Count': counts, 'Percentage (%)': percentages.round(2)})
        
        print(f"=== Hasil Deteksi: KLASIFIKASI ({target_col}) ===")
        print(f"Status Data    : {status_enc}")
        print(f"Missing Values : {missing_count}\n")
        print(summary_df)
        print("=" * 50)
        
        palette = sns.color_palette("viridis", len(counts))
        
        # Bar Chart
        sns.barplot(x=counts.index.astype(str), y=counts.values, ax=axes[0], palette=palette, hue=counts.index.astype(str), legend=False)
        axes[0].set_title("Distribusi Frekuensi Kelas (Bar Chart)", fontsize=12, fontweight='bold')
        axes[0].set_xlabel("Kelas Target", fontsize=11)
        axes[0].set_ylabel("Jumlah Sampel", fontsize=11)
        
        for i, (count, pct) in enumerate(zip(counts.values, percentages.values)):
            axes[0].text(i, count + (counts.max() * 0.015), f"{count:,}\n({pct:.1f}%)", 
                         ha='center', va='bottom', fontsize=9.5, fontweight='bold')
        axes[0].set_ylim(0, counts.max() * 1.18)

        # Pie Chart
        axes[1].pie(
            counts.values, 
            labels=counts.index.astype(str), 
            autopct='%1.1f%%', 
            startangle=140, 
            colors=palette,
            wedgeprops={'edgecolor': 'white', 'linewidth': 1.5},
            textprops={'fontsize': 10, 'fontweight': 'bold'}
        )
        axes[1].set_title("Proporsi Kelas (Pie Chart)", fontsize=12, fontweight='bold')

    # ==========================================
    # 3. VISUALISASI REGRESI (Binned Bar & Boxplot)
    # ==========================================
    elif task.lower() == 'regression':
        skew_val = target_series.skew()
        print(f"=== Hasil Deteksi: REGRESI ({target_col}) ===")
        print(f"Missing Values : {missing_count}")
        print(f"Mean / Median  : {target_series.mean():.4f} / {target_series.median():.4f}")
        print(f"Std Dev        : {target_series.std():.4f}")
        print(f"Skewness       : {skew_val:.4f}")
        print("=" * 50)

        # Binned Bar Chart
        sns.histplot(target_series, bins=bins, kde=True, ax=axes[0], color="#2b5c8f", edgecolor="white")
        axes[0].axvline(target_series.mean(), color='red', linestyle='--', linewidth=1.5, label=f"Mean: {target_series.mean():.2f}")
        axes[0].axvline(target_series.median(), color='orange', linestyle='-', linewidth=1.5, label=f"Median: {target_series.median():.2f}")
        axes[0].set_title("Distribusi Nilai Kontinu (Binned Bar Chart)", fontsize=12, fontweight='bold')
        axes[0].set_xlabel(target_col, fontsize=11)
        axes[0].set_ylabel("Frekuensi", fontsize=11)
        axes[0].legend()

        # Boxplot
        sns.boxplot(x=target_series, ax=axes[1], color="#4c9be8", width=0.4, flierprops=dict(marker='o', markerfacecolor='red', markersize=5))
        axes[1].set_title("Sebaran Kuartil & Outlier (Boxplot)", fontsize=12, fontweight='bold')
        axes[1].set_xlabel(target_col, fontsize=11)

    else:
        raise ValueError("Parameter 'task' harus bernilai 'auto', 'classification', atau 'regression'.")

    plt.tight_layout()
    plt.show()


def univariate_analyze(
    df: pd.DataFrame,
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    n_cols: int = 3,
    top_n: int = 15,
    bins: int = 25
):
    """
    Melakukan Univariate Analysis pada fitur numerik (Histogram + label & legend Skewness)
    dan fitur kategorik (Bar Chart) menggunakan detect_feature_types().
    """
    # 1. Pisahkan fitur numerik dan kategorik
    num_cols, cat_cols = detect_feature_types(
        df=df,
        cat_threshold=cat_threshold,
        ignore_cols=ignore_cols,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    sns.set_theme(style="whitegrid")

    # ==========================================================
    # BAGIAN 1: FITUR NUMERIK (Histogram + Label & Legend Skewness)
    # ==========================================================
    if num_cols:
        n_num = len(num_cols)
        n_rows = math.ceil(n_num / n_cols)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.2 * n_rows))
        axes = np.array(axes).flatten()

        # Judul Utama
        fig.suptitle(
            f"Univariate Analysis - Fitur Numerik ({n_num} Kolom)",
            fontsize=15,
            fontweight='bold',
            y=1.05
        )

        # Petunjuk (Legend) Warna Judul Skewness
        skew_legend = [
            Patch(facecolor='#2e7d32', label='Judul Hijau: Simetris (-0.5 s.d. 0.5)'),
            Patch(facecolor='#d9534f', label='Judul Merah: Right-Skewed (> 0.5)'),
            Patch(facecolor='#f0ad4e', label='Judul Oranye: Left-Skewed (< -0.5)')
        ]
        fig.legend(
            handles=skew_legend,
            loc='upper center',
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            frameon=True,
            facecolor='#F8FAFC',
            edgecolor='#CBD5E1',
            fontsize=10
        )

        for idx, col in enumerate(num_cols):
            ax = axes[idx]
            series = df[col].dropna()
            skew_val = series.skew()

            # Tentukan kategori skewness untuk label judul
            if skew_val > 0.5:
                skew_status = "Right-Skewed"
                badge_color = "#d9534f"
            elif skew_val < -0.5:
                skew_status = "Left-Skewed"
                badge_color = "#f0ad4e"
            else:
                skew_status = "Simetris"
                badge_color = "#2e7d32"

            sns.histplot(series, bins=bins, kde=True, ax=ax, color="#2563EB", edgecolor="white")
            ax.axvline(series.mean(), color='#DC2626', linestyle='--', linewidth=1.2, label=f"Mean: {series.mean():.2f}")
            ax.axvline(series.median(), color='#D97706', linestyle='-', linewidth=1.2, label=f"Median: {series.median():.2f}")

            ax.set_title(
                f"{col}\nSkewness: {skew_val:.2f} ({skew_status})",
                fontsize=11,
                fontweight='bold',
                color=badge_color
            )
            ax.set_xlabel("")
            ax.set_ylabel("Frekuensi")
            ax.legend(fontsize=8.5, loc='upper right')

        for j in range(idx + 1, len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        plt.show()

    # ==========================================================
    # BAGIAN 2: FITUR KATEGORIK (Bar Chart)
    # ==========================================================
    if cat_cols:
        n_cat = len(cat_cols)
        n_rows = math.ceil(n_cat / n_cols)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.2 * n_cols, 4.2 * n_rows))
        axes = np.array(axes).flatten()
        fig.suptitle(f"Univariate Analysis - Fitur Kategorik ({n_cat} Kolom)", fontsize=15, fontweight='bold', y=1.02)

        for idx, col in enumerate(cat_cols):
            ax = axes[idx]
            series = df[col].dropna()

            if pd.api.types.is_numeric_dtype(series) and (series % 1 == 0).all():
                series = series.astype(int)

            counts = series.value_counts().head(top_n)
            total_valid = len(series)
            labels = counts.index.astype(str)

            palette = sns.color_palette("Blues_r", len(counts))
            sns.barplot(x=labels, y=counts.values, ax=ax, palette=palette, hue=labels, legend=False)

            title_suffix = f" (Top {top_n})" if series.nunique() > top_n else ""
            ax.set_title(f"{col}{title_suffix}", fontsize=11, fontweight='bold')
            ax.set_xlabel("")
            ax.set_ylabel("Jumlah Sampel")
            ax.set_ylim(0, counts.max() * 1.2)
            ax.tick_params(axis='x', rotation=25 if len(labels) > 4 else 0)

            for i, count in enumerate(counts.values):
                pct = (count / total_valid) * 100
                ax.text(
                    i, count + (counts.max() * 0.02),
                    f"{count:,}\n({pct:.1f}%)",
                    ha='center', va='bottom', fontsize=8.5, fontweight='bold'
                )

        for j in range(idx + 1, len(axes)):
            axes[j].set_visible(False)

        plt.tight_layout()
        plt.show()


def bivariate_analyze(
    df: pd.DataFrame,
    target_col: str,
    task: str = 'auto',
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    label_map: dict = None,
    n_cols: int = 3,
    top_n: int = 15
):
    """
    Melakukan Bivariate Analysis antara seluruh fitur X dengan target Y:
    - Target Kategori (Klasifikasi):
        * Fitur Numerik  -> Boxplot per kelas target
        * Fitur Kategori -> Grouped Bar Chart (jumlah sampel per kelas)
    - Target Numerik (Regresi):
        * Fitur Numerik  -> Scatter Plot (+ garis regresi & korelasi Pearson r)
        * Fitur Kategori -> Bar Chart (rata-rata target per kategori)
    """
    if target_col not in df.columns:
        raise ValueError(f"Kolom target '{target_col}' tidak ditemukan dalam DataFrame.")

    # 1. Deteksi tipe task target (Classification vs Regression)
    if task == 'auto':
        _, target_cat = detect_feature_types(
            df[[target_col]],
            cat_threshold=cat_threshold,
            verbose=False
        )
        task = 'classification' if target_col in target_cat else 'regression'

    # 2. Pisahkan fitur X numerik dan kategori (target dikecualikan dari daftar fitur X)
    excluded = list(set((ignore_cols or []) + [target_col]))
    num_cols, cat_cols = detect_feature_types(
        df=df,
        cat_threshold=cat_threshold,
        ignore_cols=excluded,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    plot_df = df.dropna(subset=[target_col]).copy()
    sns.set_theme(style="whitegrid")

    # =========================================================================
    # SKENARIO 1: TARGET KATEGORI (KLASIFIKASI)
    # =========================================================================
    if task.lower() == 'classification':
        # Rapikan label target (misal 0.0 -> 0, lalu terapkan label_map jika tersedia)
        if pd.api.types.is_numeric_dtype(plot_df[target_col]) and (plot_df[target_col] % 1 == 0).all():
            plot_df[target_col] = plot_df[target_col].astype(int)

        if label_map is not None:
            plot_df['_target_label'] = plot_df[target_col].map(label_map).fillna(plot_df[target_col]).astype(str)
        else:
            plot_df['_target_label'] = plot_df[target_col].astype(str)

        classes = sorted(plot_df['_target_label'].unique())
        palette = sns.color_palette("viridis", len(classes))

        # A. Fitur Numerik vs Target Kategori -> Boxplot
        if num_cols:
            n_num = len(num_cols)
            n_rows = math.ceil(n_num / n_cols)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.3 * n_cols, 4.2 * n_rows))
            axes = np.array(axes).flatten()
            fig.suptitle(
                f"Bivariate Analysis: Fitur Numerik vs '{target_col}' (Boxplot)",
                fontsize=15, fontweight='bold', y=1.02
            )

            for idx, col in enumerate(num_cols):
                ax = axes[idx]
                sns.boxplot(
                    data=plot_df,
                    x='_target_label',
                    y=col,
                    order=classes,
                    palette=palette,
                    hue='_target_label',
                    legend=False,
                    width=0.45,
                    flierprops=dict(marker='o', markerfacecolor='#DC2626', markersize=4),
                    ax=ax
                )
                ax.set_title(f"{col} vs {target_col}", fontsize=11, fontweight='bold')
                ax.set_xlabel(target_col, fontsize=10)
                ax.set_ylabel(col, fontsize=10)

            for j in range(idx + 1, len(axes)):
                axes[j].set_visible(False)

            plt.tight_layout()
            plt.show()

        # B. Fitur Kategori vs Target Kategori -> Grouped Bar Chart
        if cat_cols:
            n_cat = len(cat_cols)
            n_rows = math.ceil(n_cat / n_cols)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.3 * n_cols, 4.3 * n_rows))
            axes = np.array(axes).flatten()
            fig.suptitle(
                f"Bivariate Analysis: Fitur Kategori vs '{target_col}' (Grouped Bar Chart)",
                fontsize=15, fontweight='bold', y=1.02
            )

            for idx, col in enumerate(cat_cols):
                ax = axes[idx]
                sub_df = plot_df[[col, '_target_label']].dropna().copy()

                if pd.api.types.is_numeric_dtype(sub_df[col]) and (sub_df[col] % 1 == 0).all():
                    sub_df[col] = sub_df[col].astype(int)

                top_cats = sub_df[col].value_counts().head(top_n).index
                sub_df = sub_df[sub_df[col].isin(top_cats)]
                order_cats = [str(c) for c in top_cats]
                sub_df[col] = sub_df[col].astype(str)

                sns.countplot(
                    data=sub_df,
                    x=col,
                    hue='_target_label',
                    order=order_cats,
                    hue_order=classes,
                    palette=palette,
                    ax=ax
                )
                title_suffix = f" (Top {top_n})" if plot_df[col].nunique() > top_n else ""
                ax.set_title(f"{col}{title_suffix} vs {target_col}", fontsize=11, fontweight='bold')
                ax.set_xlabel(col, fontsize=10)
                ax.set_ylabel("Jumlah Sampel" if idx % n_cols == 0 else "")
                ax.tick_params(axis='x', rotation=25 if len(order_cats) > 4 else 0)
                ax.legend(title=target_col, fontsize=8.5, title_fontsize=9)

                max_h = max([p.get_height() for p in ax.patches] or [1])
                ax.set_ylim(0, max_h * 1.18)
                for p in ax.patches:
                    h = p.get_height()
                    if h > 0:
                        ax.text(
                            p.get_x() + p.get_width() / 2.,
                            h + (max_h * 0.02),
                            f"{int(h)}",
                            ha='center', va='bottom', fontsize=8, fontweight='bold'
                        )

            for j in range(idx + 1, len(axes)):
                axes[j].set_visible(False)

            plt.tight_layout()
            plt.show()

    # =========================================================================
    # SKENARIO 2: TARGET NUMERIK (REGRESI)
    # =========================================================================
    elif task.lower() == 'regression':
        # A. Fitur Numerik vs Target Numerik -> Scatter Plot
        if num_cols:
            n_num = len(num_cols)
            n_rows = math.ceil(n_num / n_cols)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.3 * n_cols, 4.2 * n_rows))
            axes = np.array(axes).flatten()
            fig.suptitle(
                f"Bivariate Analysis: Fitur Numerik vs '{target_col}' (Scatter Plot)",
                fontsize=15, fontweight='bold', y=1.02
            )

            for idx, col in enumerate(num_cols):
                ax = axes[idx]
                valid = plot_df[[col, target_col]].dropna()
                corr = valid[col].corr(valid[target_col]) if len(valid) > 1 else np.nan

                sns.scatterplot(
                    data=valid, x=col, y=target_col,
                    alpha=0.55, s=35, color="#2563EB", edgecolor="white", linewidth=0.4, ax=ax
                )
                sns.regplot(
                    data=valid, x=col, y=target_col,
                    scatter=False, color="#DC2626",
                    line_kws={"linewidth": 1.5, "linestyle": "--"}, ax=ax
                )
                ax.set_title(f"{col} vs {target_col} (r = {corr:.2f})", fontsize=11, fontweight='bold')
                ax.set_xlabel(col, fontsize=10)
                ax.set_ylabel(target_col if idx % n_cols == 0 else "")

            for j in range(idx + 1, len(axes)):
                axes[j].set_visible(False)

            plt.tight_layout()
            plt.show()

        # B. Fitur Kategori vs Target Numerik -> Bar Chart Rata-Rata Target
        if cat_cols:
            n_cat = len(cat_cols)
            n_rows = math.ceil(n_cat / n_cols)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.3 * n_cols, 4.3 * n_rows))
            axes = np.array(axes).flatten()
            fig.suptitle(
                f"Bivariate Analysis: Fitur Kategori vs '{target_col}' (Bar Chart Rata-Rata)",
                fontsize=15, fontweight='bold', y=1.02
            )

            overall_mean = plot_df[target_col].mean()

            for idx, col in enumerate(cat_cols):
                ax = axes[idx]
                sub_df = plot_df[[col, target_col]].dropna().copy()

                if pd.api.types.is_numeric_dtype(sub_df[col]) and (sub_df[col] % 1 == 0).all():
                    sub_df[col] = sub_df[col].astype(int)

                top_cats = sub_df[col].value_counts().head(top_n).index
                sub_df = sub_df[sub_df[col].isin(top_cats)]
                order_cats = [str(c) for c in top_cats]
                sub_df[col] = sub_df[col].astype(str)

                sns.barplot(
                    data=sub_df, x=col, y=target_col, order=order_cats,
                    estimator=np.mean, errorbar=None,
                    palette=sns.color_palette("Blues_r", len(order_cats)),
                    hue=col, legend=False, ax=ax
                )
                ax.axhline(overall_mean, color="#DC2626", linestyle="--", linewidth=1.2, label=f"Mean: {overall_mean:.2f}")
                ax.set_title(f"{col} vs Mean {target_col}", fontsize=11, fontweight='bold')
                ax.set_xlabel(col, fontsize=10)
                ax.set_ylabel(f"Rata-rata {target_col}" if idx % n_cols == 0 else "")
                ax.tick_params(axis='x', rotation=25 if len(order_cats) > 4 else 0)
                ax.legend(fontsize=8.5)

                max_h = max([p.get_height() for p in ax.patches] or [1])
                ax.set_ylim(0, max_h * 1.18)
                for p in ax.patches:
                    h = p.get_height()
                    ax.text(
                        p.get_x() + p.get_width() / 2.,
                        h + (max_h * 0.02),
                        f"{h:.2f}",
                        ha='center', va='bottom', fontsize=8.5, fontweight='bold'
                    )

            for j in range(idx + 1, len(axes)):
                axes[j].set_visible(False)

            plt.tight_layout()
            plt.show()

    else:
        raise ValueError("Parameter 'task' harus bernilai 'auto', 'classification', atau 'regression'.")


def _cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Menghitung Cramér's V antara dua variabel kategori (rentang 0 s.d. 1)."""
    valid = pd.DataFrame({'x': x, 'y': y}).dropna()
    if valid.empty or valid['x'].nunique() < 2 or valid['y'].nunique() < 2:
        return 0.0

    confusion_matrix = pd.crosstab(valid['x'], valid['y'])
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    r, k = confusion_matrix.shape
    min_dim = min(k - 1, r - 1)

    if min_dim == 0 or n == 0:
        return 0.0
    return float(np.sqrt((chi2 / n) / min_dim))


def multivariate_analyze(
    df: pd.DataFrame,
    target_col: str,
    task: str = 'auto',
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    label_map: dict = None,
    corr_method: str = 'pearson',
    top_interactions: int = 3,
    top_n_cats: int = 8
):
    """
    Melakukan Multivariate Analysis terpadu untuk fitur Numerik & Kategori terhadap Target:
    1. Unified Horizontal Bar Chart : Peringkat pengaruh seluruh fitur X (Numerik + Kategori)
       terhadap target Y menggunakan Mutual Information Score.
    2. Dual Association Heatmap     : Korelasi antar fitur numerik (Pearson/Spearman) &
       asosiasi antar fitur kategori (Cramér's V) untuk mendeteksi redundansi fitur.
    3. Top Interaction Plots        : Visualisasi interaksi 3 variabel (X_num + X_cat + Y):
       - Target Numerik  -> Scatter Plot (X_num vs Y, warna berdasarkan X_cat)
       - Target Kategori -> Grouped Boxplot (X_cat vs X_num, warna berdasarkan kelas Y)

    Parameters:
    -----------
    df : pd.DataFrame
        Dataset yang akan dianalisis.
    target_col : str
        Nama kolom target (Y).
    task : str, default='auto'
        Tipe target: 'classification', 'regression', atau 'auto'.
    ignore_cols : list, optional
        Kolom selain target yang diabaikan (misal: kolom ID).
    cat_threshold : int, default=15
        Batas nilai unik maksimal agar kolom angka dianggap kategorik ter-encoding.
    force_categorical : list, optional
        Daftar fitur yang dipaksa masuk ke kategorik.
    force_numeric : list, optional
        Daftar fitur yang dipaksa masuk ke numerik.
    label_map : dict, optional
        Kamus label khusus target klasifikasi yang sudah di-encode (misal: {0: 'Sehat', 1: 'Berisiko'}).
    corr_method : str, default='pearson'
        Metode korelasi untuk heatmap numerik ('pearson' atau 'spearman').
    top_interactions : int, default=3
        Jumlah kombinasi interaksi fitur teratas yang divisualisasikan pada plot interaksi.
    top_n_cats : int, default=8
        Batas kategori terbanyak yang ditampilkan pada sumbu/hue plot interaksi.
    """
    if target_col not in df.columns:
        raise ValueError(f"Kolom target '{target_col}' tidak ditemukan dalam DataFrame.")

    # 1. Deteksi tipe task target (Classification vs Regression)
    if task == 'auto':
        _, target_cat = detect_feature_types(
            df[[target_col]],
            cat_threshold=cat_threshold,
            verbose=False
        )
        task = 'classification' if target_col in target_cat else 'regression'

    # 2. Pisahkan fitur X numerik dan kategori
    excluded = list(set((ignore_cols or []) + [target_col]))
    num_cols, cat_cols = detect_feature_types(
        df=df,
        cat_threshold=cat_threshold,
        ignore_cols=excluded,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=True
    )

    all_features = num_cols + cat_cols
    if not all_features:
        print("Tidak ada fitur valid untuk dianalisis.")
        return

    work_df = df.dropna(subset=[target_col]).copy()
    sns.set_theme(style="whitegrid")

    # Rapikan format integer pada fitur kategori yang ter-encoding (misal 1.0 -> 1)
    for col in cat_cols:
        if pd.api.types.is_numeric_dtype(work_df[col]) and (work_df[col].dropna() % 1 == 0).all():
            work_df[col] = work_df[col].astype('Int64')

    # Siapkan representasi target sesuai jenis task
    is_classification = (task.lower() == 'classification')
    if is_classification:
        if pd.api.types.is_numeric_dtype(work_df[target_col]) and (work_df[target_col] % 1 == 0).all():
            work_df[target_col] = work_df[target_col].astype(int)

        target_codes, _ = pd.factorize(work_df[target_col], sort=True)
        work_df['_target_code'] = target_codes

        if label_map is not None:
            work_df['_target_display'] = work_df[target_col].map(label_map).fillna(work_df[target_col]).astype(str)
        else:
            work_df['_target_display'] = work_df[target_col].astype(str)
    else:
        work_df['_target_display'] = work_df[target_col]

    # =========================================================================
    # PLOT 1: UNIFIED FEATURE RANKING (MUTUAL INFORMATION HORIZONTAL BAR CHART)
    # =========================================================================
    X_mi = pd.DataFrame(index=work_df.index)
    discrete_mask = []

    for col in all_features:
        if col in cat_cols:
            X_mi[col] = pd.factorize(work_df[col])[0]  # NaN otomatis jadi -1
            discrete_mask.append(True)
        else:
            X_mi[col] = work_df[col].fillna(work_df[col].median())
            discrete_mask.append(False)

    if is_classification:
        mi_scores = mutual_info_classif(
            X_mi, work_df['_target_code'], discrete_features=discrete_mask, random_state=42
        )
    else:
        mi_scores = mutual_info_regression(
            X_mi, work_df[target_col], discrete_features=discrete_mask, random_state=42
        )

    mi_series = pd.Series(mi_scores, index=all_features).sort_values(ascending=True)
    bar_colors = ["#2563EB" if col in num_cols else "#0D9488" for col in mi_series.index]

    fig, ax = plt.subplots(figsize=(10.5, max(4.5, len(all_features) * 0.42)))
    bars = ax.barh(mi_series.index, mi_series.values, color=bar_colors, edgecolor="white", height=0.65)

    ax.set_xlim(0, max(mi_series.max() * 1.18, 0.05))
    ax.set_title(
        f"Multivariate Feature Ranking vs '{target_col}' (Mutual Information Score)",
        fontsize=13, fontweight='bold', pad=14
    )
    ax.set_xlabel("Mutual Information Score (Semakin tinggi = semakin informatif)", fontsize=10.5)
    ax.set_ylabel("Fitur (X)", fontsize=10.5)

    legend_handles = [
        Patch(facecolor="#2563EB", label="Fitur Numerik"),
        Patch(facecolor="#0D9488", label="Fitur Kategori")
    ]
    ax.legend(handles=legend_handles, loc="lower right", frameon=True, facecolor="#F8FAFC")

    offset = ax.get_xlim()[1] * 0.015
    for bar, val in zip(bars, mi_series.values):
        ax.text(
            val + offset, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va='center', ha='left', fontsize=9, fontweight='bold', color="#0F172A"
        )

    plt.tight_layout()
    plt.show()

    # =========================================================================
    # PLOT 2: DUAL ASSOCIATION HEATMAP (NUMERIK & KATEGORI)
    # =========================================================================
    has_num = len(num_cols) > 0
    has_cat = len(cat_cols) > 0
    n_heatmaps = int(has_num) + int(has_cat)

    if n_heatmaps > 0:
        fig, axes = plt.subplots(1, n_heatmaps, figsize=(8 * n_heatmaps, 6.5))
        if n_heatmaps == 1:
            axes = [axes]

        fig.suptitle(
            "Multivariate Redundancy & Association Heatmaps",
            fontsize=15, fontweight='bold', y=1.02
        )
        ax_idx = 0

        # Heatmap A: Korelasi Numerik
        if has_num:
            is_binary = is_classification and (work_df[target_col].nunique() == 2)
            if not is_classification:
                num_hm_cols = num_cols + [target_col]
                corr_mat = work_df[num_hm_cols].corr(method=corr_method)
                hm_title = f"Korelasi Numerik & Target ({corr_method.capitalize()})"
            elif is_binary:
                num_hm_cols = num_cols + ['_target_code']
                corr_mat = work_df[num_hm_cols].corr(method=corr_method).rename(
                    index={'_target_code': f"{target_col} (Target)"},
                    columns={'_target_code': f"{target_col} (Target)"}
                )
                hm_title = f"Korelasi Numerik & Target Binary ({corr_method.capitalize()})"
            else:
                corr_mat = work_df[num_cols].corr(method=corr_method)
                hm_title = f"Multicollinearity Fitur Numerik ({corr_method.capitalize()})"

            mask_num = np.triu(np.ones_like(corr_mat, dtype=bool), k=1)
            sns.heatmap(
                corr_mat, mask=mask_num, annot=True, fmt=".2f",
                cmap="RdBu_r", vmin=-1, vmax=1, center=0,
                linewidths=0.6, cbar_kws={"shrink": 0.8}, ax=axes[ax_idx]
            )
            axes[ax_idx].set_title(hm_title, fontsize=11.5, fontweight='bold')
            axes[ax_idx].tick_params(axis='x', rotation=35)
            axes[ax_idx].tick_params(axis='y', rotation=0)
            ax_idx += 1

        # Heatmap B: Asosiasi Kategori (Cramér's V)
        if has_cat:
            cat_hm_cols = cat_cols + ([target_col] if is_classification else [])
            n_c = len(cat_hm_cols)
            cramers_mat = pd.DataFrame(np.eye(n_c), index=cat_hm_cols, columns=cat_hm_cols)

            for i in range(n_c):
                for j in range(i + 1, n_c):
                    v = _cramers_v(work_df[cat_hm_cols[i]], work_df[cat_hm_cols[j]])
                    cramers_mat.iloc[i, j] = v
                    cramers_mat.iloc[j, i] = v

            if is_classification:
                cramers_mat = cramers_mat.rename(
                    index={target_col: f"{target_col} (Target)"},
                    columns={target_col: f"{target_col} (Target)"}
                )

            mask_cat = np.triu(np.ones_like(cramers_mat, dtype=bool), k=1)
            sns.heatmap(
                cramers_mat, mask=mask_cat, annot=True, fmt=".2f",
                cmap="YlGnBu", vmin=0, vmax=1,
                linewidths=0.6, cbar_kws={"shrink": 0.8}, ax=axes[ax_idx]
            )
            axes[ax_idx].set_title("Asosiasi Fitur Kategori (Cramér's V)", fontsize=11.5, fontweight='bold')
            axes[ax_idx].tick_params(axis='x', rotation=35)
            axes[ax_idx].tick_params(axis='y', rotation=0)

        plt.tight_layout()
        plt.show()

    # =========================================================================
    # PLOT 3: MULTIVARIATE INTERACTION PLOTS (X_num + X_cat + Target Y)
    # =========================================================================
    if has_num and has_cat and top_interactions > 0:
        # Ambil fitur numerik dan kategori terbaik berdasarkan Mutual Information
        ranked_num = [c for c in mi_series.index[::-1] if c in num_cols]
        ranked_cat = [c for c in mi_series.index[::-1] if c in cat_cols]

        pairs = []
        for n_col in ranked_num:
            for c_col in ranked_cat:
                pairs.append((n_col, c_col))
                if len(pairs) >= top_interactions:
                    break
            if len(pairs) >= top_interactions:
                break

        n_pairs = len(pairs)
        fig, axes = plt.subplots(1, n_pairs, figsize=(5.6 * n_pairs, 4.6))
        if n_pairs == 1:
            axes = [axes]

        mode_label = "Grouped Boxplot" if is_classification else "Scatter Plot + Hue"
        fig.suptitle(
            f"Top-{n_pairs} Multivariate Interaction Plots ({mode_label})",
            fontsize=14.5, fontweight='bold', y=1.03
        )

        for idx, (n_col, c_col) in enumerate(pairs):
            ax = axes[idx]
            sub = work_df[[n_col, c_col, '_target_display']].dropna().copy()
            top_cats = sub[c_col].value_counts().head(top_n_cats).index
            sub = sub[sub[c_col].isin(top_cats)]
            order_cats = [str(c) for c in top_cats]
            sub[c_col] = sub[c_col].astype(str)

            if is_classification:
                # Target Kategori: X = Fitur Kategori, Y = Fitur Numerik, Hue = Kelas Target
                classes = sorted(sub['_target_display'].unique())
                sns.boxplot(
                    data=sub,
                    x=c_col,
                    y=n_col,
                    hue='_target_display',
                    order=order_cats,
                    hue_order=classes,
                    palette=sns.color_palette("viridis", len(classes)),
                    flierprops=dict(marker='o', markerfacecolor='#DC2626', markersize=3.5),
                    ax=ax
                )
                ax.set_title(f"{c_col} × {n_col} vs {target_col}", fontsize=11, fontweight='bold')
                ax.set_xlabel(c_col, fontsize=10)
                ax.set_ylabel(n_col, fontsize=10)
                ax.tick_params(axis='x', rotation=25 if len(order_cats) > 4 else 0)
                ax.legend(title=target_col, fontsize=8.5, title_fontsize=9)
            else:
                # Target Numerik: X = Fitur Numerik, Y = Target Numerik, Hue = Fitur Kategori
                sns.scatterplot(
                    data=sub,
                    x=n_col,
                    y='_target_display',
                    hue=c_col,
                    hue_order=order_cats,
                    palette=sns.color_palette("tab10", len(order_cats)),
                    alpha=0.65,
                    s=40,
                    edgecolor="white",
                    linewidth=0.4,
                    ax=ax
                )
                ax.set_title(f"{n_col} vs {target_col} (by {c_col})", fontsize=11, fontweight='bold')
                ax.set_xlabel(n_col, fontsize=10)
                ax.set_ylabel(target_col, fontsize=10)
                ax.legend(title=c_col, fontsize=8.5, title_fontsize=9)

        plt.tight_layout()
        plt.show()

def _correlation_ratio(categories: pd.Series, values: pd.Series) -> float:
    valid = pd.DataFrame({'cat': categories, 'val': values}).dropna()
    if valid.empty or valid['cat'].nunique() < 2:
        return 0.0
    y_mean = valid['val'].mean()
    ss_total = ((valid['val'] - y_mean) ** 2).sum()
    if ss_total == 0:
        return 0.0
    ss_between = sum(
        len(group) * ((group['val'].mean() - y_mean) ** 2)
        for _, group in valid.groupby('cat')
    )
    return float(np.sqrt(ss_between / ss_total))


def analyze_linearity(
    df: pd.DataFrame,
    target_col: str,
    task: str = 'auto',
    ignore_cols: list = None,
    cat_threshold: int = 15,
    force_categorical: list = None,
    force_numeric: list = None,
    ordinal_orders: dict = None,
    n_bins: int = 10,
    n_cols: int = 3,
    return_summary: bool = False
) -> dict[str, pd.DataFrame] | None:
    """
    Mengecek linearitas fitur X (Numerik & Kategori) terhadap Target Y secara otomatis:
    - Skenario A (Target Numerik / Regresi)     : Binned Mean vs Linear Fit & Point Plot Mean
    - Skenario B (Target Kategori / Klasifikasi): Binned Log-Odds vs Linear Fit & Point Plot Log-Odds
    """
    if target_col not in df.columns:
        raise ValueError(f"Kolom target '{target_col}' tidak ditemukan dalam DataFrame.")

    ordinal_orders = ordinal_orders or {}

    # 1. Deteksi otomatis tipe target (Regresi vs Klasifikasi)
    if task == 'auto':
        _, target_cat = detect_feature_types(
            df[[target_col]],
            cat_threshold=cat_threshold,
            verbose=False
        )
        task = 'classification' if target_col in target_cat else 'regression'

    # 2. Pisahkan fitur X numerik dan kategori
    excluded = list(set((ignore_cols or []) + [target_col]))
    num_cols, cat_cols = detect_feature_types(
        df=df,
        cat_threshold=cat_threshold,
        ignore_cols=excluded,
        force_categorical=force_categorical,
        force_numeric=force_numeric,
        verbose=False
    )

    work_df = df.dropna(subset=[target_col]).copy()
    is_classification = (task.lower() == 'classification')

    if is_classification:
        target_codes, unique_classes = pd.factorize(work_df[target_col], sort=True)
        work_df['_y_num'] = target_codes
        n_classes = len(unique_classes)
        is_binary = (n_classes == 2)
        target_label_str = f"{target_col} ({'Binary' if is_binary else f'{n_classes}-Class'})"
    else:
        work_df['_y_num'] = work_df[target_col].astype(float)
        unique_classes = None
        is_binary = False
        target_label_str = f"{target_col} (Regresi)"

    sns.set_theme(style="whitegrid")
    num_summary_df = pd.DataFrame()
    cat_summary_df = pd.DataFrame()

    # =========================================================================
    # BAGIAN 1: AUDIT & VISUALISASI FITUR NUMERIK VS TARGET
    # =========================================================================
    if num_cols:
        X_mi = work_df[num_cols].fillna(work_df[num_cols].median())
        mi_scores = (
            mutual_info_classif(X_mi, work_df['_y_num'], random_state=42)
            if is_classification else
            mutual_info_regression(X_mi, work_df['_y_num'], random_state=42)
        )

        num_records = []
        for idx, col in enumerate(num_cols):
            valid = work_df[[col, '_y_num']].dropna()
            if len(valid) < 5 or valid[col].nunique() < 2:
                continue

            r_pearson = valid[col].corr(valid['_y_num'], method='pearson')
            r_spearman = valid[col].corr(valid['_y_num'], method='spearman')
            mi_val = mi_scores[idx]

            abs_p, abs_s = abs(r_pearson), abs(r_spearman)
            diff = abs_s - abs_p

            if abs_p < 0.15 and abs_s < 0.15 and mi_val > 0.12:
                indikasi = "Non-Linear (Kurva U / Non-Monotonik)"
            elif diff > 0.12 and abs_s > 0.25:
                indikasi = "Non-Linear (Monotonik Melengkung)"
            elif abs_p >= 0.25:
                indikasi = "Cenderung Linear"
            else:
                indikasi = "Hubungan Lemah / Acak"

            num_records.append({
                'Target': target_label_str,
                'Fitur Numerik': col,
                'Pearson (r)': round(r_pearson, 3),
                'Spearman (rho)': round(r_spearman, 3),
                'Mutual Info': round(mi_val, 3),
                'Indikasi Pola': indikasi
            })

        num_summary_df = pd.DataFrame(num_records)
        if not num_summary_df.empty:
            display(num_summary_df)

            n_num = len(num_summary_df)
            n_rows = math.ceil(n_num / n_cols)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.3 * n_cols, 4.2 * n_rows))
            axes = np.array(axes).flatten()
            fig.suptitle(
                f"Cek Linearitas Fitur Numerik vs '{target_col}'",
                fontsize=14.5, fontweight='bold', y=1.02
            )

            for idx, row in num_summary_df.iterrows():
                col = row['Fitur Numerik']
                ax = axes[idx]
                valid = work_df[[col, '_y_num']].dropna().copy()

                valid['_bin'] = pd.qcut(valid[col], q=min(n_bins, valid[col].nunique()), duplicates='drop')
                binned = valid.groupby('_bin', observed=True).agg(
                    x_mid=(col, 'median'),
                    y_mean=('_y_num', 'mean')
                ).dropna()

                if is_classification and is_binary:
                    prob = np.clip(binned['y_mean'], 1e-3, 1 - 1e-3)
                    binned['y_plot'] = np.log(prob / (1 - prob))
                    y_title = f"Log-Odds ({unique_classes[1]})"
                else:
                    binned['y_plot'] = binned['y_mean']
                    y_title = f"Rata-rata {target_col}"

                ax.plot(
                    binned['x_mid'], binned['y_plot'],
                    marker='o', color='#16A34A', linewidth=2, markersize=5,
                    label='Kurva Aktual (Binned)'
                )

                if len(binned) >= 2:
                    slope, intercept = np.polyfit(binned['x_mid'], binned['y_plot'], 1)
                    ax.plot(
                        binned['x_mid'], slope * binned['x_mid'] + intercept,
                        color='#DC2626', linestyle='--', linewidth=1.6,
                        label='Ekspektasi Linear'
                    )

                ax.set_title(f"{col}\n({row['Indikasi Pola']})", fontsize=10.5, fontweight='bold')
                ax.set_xlabel(col, fontsize=9.5)
                ax.set_ylabel(y_title if idx % n_cols == 0 else "", fontsize=9.5)
                ax.legend(fontsize=8)

            for j in range(idx + 1, len(axes)):
                axes[j].set_visible(False)

            plt.tight_layout()
            plt.show()

    # =========================================================================
    # BAGIAN 2: AUDIT & VISUALISASI FITUR KATEGORI VS TARGET
    # =========================================================================
    if cat_cols:
        cat_records = []
        encoded_map_info = {}

        for col in cat_cols:
            valid = work_df[[col, '_y_num']].dropna().copy()
            if valid.empty or valid[col].nunique() < 2:
                continue

            is_already_numeric = pd.api.types.is_numeric_dtype(valid[col])
            n_unique = valid[col].nunique()

            if is_already_numeric:
                if (valid[col] % 1 == 0).all():
                    valid[col] = valid[col].astype(int)
                valid['_encoded_col'] = valid[col]
                tick_labels = {val: str(val) for val in sorted(valid[col].unique())}
                status_enc = "Sudah Encoded"
            else:
                if col in ordinal_orders:
                    order_list = ordinal_orders[col]
                    cat_type = pd.CategoricalDtype(categories=order_list, ordered=True)
                    codes = valid[col].astype(cat_type).cat.codes
                    if (codes == -1).any():
                        codes, uniques = pd.factorize(valid[col], sort=True)
                        tick_labels = {i: f"{lbl} ({i})" for i, lbl in enumerate(uniques)}
                        status_enc = "Auto-Encoded (Abjad)"
                    else:
                        tick_labels = {i: f"{lbl} ({i})" for i, lbl in enumerate(order_list)}
                        status_enc = "Ordinal Custom"
                else:
                    codes, uniques = pd.factorize(valid[col], sort=True)
                    tick_labels = {i: f"{lbl} ({i})" for i, lbl in enumerate(uniques)}
                    status_enc = "Auto-Encoded (Abjad)"

                valid['_encoded_col'] = codes

            encoded_map_info[col] = (valid[['_encoded_col', '_y_num']], tick_labels)

            total_assoc = (
                _cramers_v(valid['_encoded_col'], valid['_y_num'])
                if is_classification else _correlation_ratio(valid['_encoded_col'], valid['_y_num'])
            )
            r_pearson = valid['_encoded_col'].corr(valid['_y_num'], method='pearson')
            abs_p = abs(r_pearson)
            non_linear_gap = total_assoc - abs_p

            if n_unique == 2:
                saran = "Binary (2 Kelas) -> Aman sebagai Binary Encoding (0/1)"
            elif not is_already_numeric and col not in ordinal_orders:
                saran = "Nominal (Tanpa Urutan) -> Wajib One-Hot Encoding"
            elif non_linear_gap > 0.10 or (total_assoc > 0.22 and abs_p < 0.15):
                saran = "Non-Linear (Pola U/Lompat) -> Gunakan One-Hot Encoding"
            elif abs_p >= 0.25:
                saran = "Cenderung Linear -> Aman sebagai Ordinal Encoding"
            else:
                saran = "Hubungan Lemah -> Gunakan One-Hot Encoding"

            assoc_col_name = "Cramér's V" if is_classification else "Corr Ratio (Eta)"
            cat_records.append({
                'Target': target_label_str,
                'Fitur Kategori': col,
                'Status Awal': status_enc,
                'Pearson (r)': round(r_pearson, 3),
                assoc_col_name: round(total_assoc, 3),
                'Non-Linear Gap': round(non_linear_gap, 3),
                'Indikasi & Saran': saran
            })

        cat_summary_df = pd.DataFrame(cat_records)
        if not cat_summary_df.empty:
            display(cat_summary_df)

            plot_cat_cols = list(encoded_map_info.keys())
            n_cat = len(plot_cat_cols)
            n_rows = math.ceil(n_cat / n_cols)
            fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.3 * n_cols, 4.3 * n_rows))
            axes = np.array(axes).flatten()
            fig.suptitle(
                f"Cek Linearitas Fitur Kategori vs '{target_col}'",
                fontsize=14.5, fontweight='bold', y=1.02
            )

            for idx, col in enumerate(plot_cat_cols):
                ax = axes[idx]
                sub_valid, tick_labels = encoded_map_info[col]
                grouped = sub_valid.groupby('_encoded_col')['_y_num'].mean().reset_index().sort_values('_encoded_col')

                if is_classification and is_binary:
                    prob = np.clip(grouped['_y_num'], 1e-3, 1 - 1e-3)
                    grouped['y_plot'] = np.log(prob / (1 - prob))
                    y_title = f"Log-Odds ({unique_classes[1]})"
                else:
                    grouped['y_plot'] = grouped['_y_num']
                    y_title = f"Rata-rata {target_col}"

                x_pos = np.arange(len(grouped))
                ax.plot(
                    x_pos, grouped['y_plot'],
                    marker='o', color='#2563EB', linewidth=2, markersize=6,
                    label='Nilai Aktual per Kategori'
                )

                if len(grouped) >= 2:
                    slope, intercept = np.polyfit(x_pos, grouped['y_plot'], 1)
                    ax.plot(
                        x_pos, slope * x_pos + intercept,
                        color='#DC2626', linestyle='--', linewidth=1.5,
                        label='Garis Linear Ideal'
                    )

                x_labels = [tick_labels.get(code, str(code)) for code in grouped['_encoded_col']]
                ax.set_xticks(x_pos)
                ax.set_xticklabels(x_labels, rotation=20 if len(x_labels) > 3 else 0)
                ax.set_title(f"Linearitas: {col}", fontsize=11, fontweight='bold')
                ax.set_xlabel(col, fontsize=9.5)
                ax.set_ylabel(y_title if idx % n_cols == 0 else "", fontsize=9.5)
                ax.legend(fontsize=8)

            for j in range(idx + 1, len(axes)):
                axes[j].set_visible(False)

            plt.tight_layout()
            plt.show()

    if return_summary:
        return {
            'numeric_summary': num_summary_df,
            'categorical_summary': cat_summary_df
        }
    return None