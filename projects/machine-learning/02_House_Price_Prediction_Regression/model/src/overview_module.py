import pandas as pd
from pathlib import Path
from typing import Union, Any,Optional
from IPython.display import display

def data_load(file_path: Union[str, Path], **kwargs: Any) -> pd.DataFrame:
    """Memuat file CSV, JSON, atau Excel menjadi Pandas DataFrame."""
    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {path.resolve()}")

    ext = path.suffix.lower()

    if ext == ".csv":
        df = pd.read_csv(path, **kwargs)
    elif ext == ".json":
        df = pd.read_json(path, **kwargs)
    elif ext in [".xlsx", ".xls"]:
        df = pd.read_excel(path, **kwargs)
    else:
        raise ValueError(f"Format '{ext}' tidak didukung (gunakan .csv, .json, .xlsx, atau .xls).")

    print(f"[INFO] Berhasil memuat '{path.name}' ({df.shape[0]} baris, {df.shape[1]} kolom)")
    return df


def data_understanding(df: pd.DataFrame, n_rows: int = 5, return_results: bool = False) -> Optional[dict[str, pd.DataFrame]]:
    """Menampilkan struktur, tipe data, dan statistik deskriptif dalam bentuk DataFrame."""
    results = {}

    print(f"DATASET OVERVIEW ({n_rows} Baris Pertama)")
    overview_df = df.head(n_rows)
    display(overview_df)
    results["overview"] = overview_df

    print(f"\nSHAPE & DATA TYPES ({df.shape[0]} baris x {df.shape[1]} kolom)")
    dtypes_df = pd.DataFrame({
        "Tipe Data": df.dtypes.astype(str),
        "Non-Null": df.notnull().sum(),
        "Missing": df.isnull().sum(),
        "Missing (%)": (df.isnull().mean() * 100).round(2),
        "Unique": df.nunique()
    })
    display(dtypes_df)
    results["dtypes"] = dtypes_df

    print("\nSTATISTICAL SUMMARY")
    num_cols = df.select_dtypes(include="number")
    if not num_cols.empty:
        print("Fitur Numerik:")
        num_summary = num_cols.describe().T
        display(num_summary)
        results["num_summary"] = num_summary

    cat_cols = df.select_dtypes(exclude="number")
    if not cat_cols.empty:
        print("Fitur Kategorikal / Lainnya:")
        cat_summary = cat_cols.describe().T
        display(cat_summary)
        results["cat_summary"] = cat_summary

    if return_results:
        return results
    return None
