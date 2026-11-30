import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import seaborn as sns
import math
from src.feature_engineering_module import detect_feature_types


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
        verbose=True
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