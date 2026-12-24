from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------- Konfigurasi ----------
MODEL_PATH = Path(__file__).parent / "clustering_pipeline.pkl"

NAVY, CORAL, PEACH, SAGE = "#194350", "#FF8882", "#FFC2B4", "#9DBEB8"

GENRE = "Genre"
AGE = "Age"
INCOME = "Annual Income (k$)"
SCORE = "Spending Score (1-100)"
INPUT_COLUMNS = [GENRE, AGE, INCOME, SCORE]

SAMPLE_DATA = pd.DataFrame(
    [
        ["Male", 19, 15, 39],
        ["Male", 21, 15, 81],
        ["Female", 20, 16, 6],
        ["Female", 23, 16, 77],
        ["Female", 31, 17, 40],
    ],
    columns=INPUT_COLUMNS,
)


# ---------- Model ----------
@st.cache_resource
def load_artifacts():
    return joblib.load(MODEL_PATH)


def get_label(cluster_id, cluster_labels):
    """Mendukung cluster_labels berbentuk dict maupun list."""
    default = f"Klaster {cluster_id}"
    if isinstance(cluster_labels, dict):
        return str(cluster_labels.get(cluster_id, cluster_labels.get(str(cluster_id), default)))
    if 0 <= cluster_id < len(cluster_labels):
        return str(cluster_labels[cluster_id])
    return default


def predict(data, artifacts):
    features = data.copy()
    features["Gender"] = features[GENRE]  # jika model dilatih dengan nama "Gender"
    features = features[list(artifacts["feature_columns"])]

    transformed = artifacts["preprocessor"].transform(features)
    cluster_ids = artifacts["model"].predict(transformed)

    result = data.copy()
    result["Segmen"] = [get_label(int(i), artifacts["cluster_labels"]) for i in cluster_ids]
    return result


# ---------- Data ----------
def read_csv(file):
    data = pd.read_csv(file)
    data.columns = data.columns.str.strip()
    data = data.rename(columns={"Gender": GENRE, "genre": GENRE, "gender": GENRE})

    missing = [col for col in INPUT_COLUMNS if col not in data.columns]
    if missing:
        st.error(f"Kolom berikut belum ada di CSV: {', '.join(missing)}")
        st.stop()
    return data[INPUT_COLUMNS]


def clean_data(data):
    data = data.copy()
    data[GENRE] = data[GENRE].astype("string").str.strip().str.capitalize()
    for col in [AGE, INCOME, SCORE]:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    valid = (
        data[GENRE].isin(["Male", "Female"]).fillna(False)
        & data[AGE].between(1, 100)
        & data[INCOME].ge(0)
        & data[SCORE].between(1, 100)
    )
    return data[valid].astype({GENRE: str}), int((~valid).sum())


# ---------- Strategi bisnis ----------
def get_strategy(income, score):
    """Aturan sederhana. Sesuaikan batasnya dengan kebutuhan bisnis."""
    if income >= 70 and score >= 60:
        return "Tawarkan program loyalitas premium dan akses produk eksklusif."
    if income >= 70 and score < 40:
        return "Kirim rekomendasi personal yang menonjolkan kualitas dan nilai produk."
    if income < 40 and score >= 60:
        return "Sediakan paket hemat dan poin hadiah agar tetap setia."
    if income < 40 and score < 40:
        return "Gunakan diskon musiman dan produk dengan harga terjangkau."
    return "Dorong belanja rutin lewat keanggotaan dan promo bundling."


# ---------- Tampilan ----------
def card(title, text, color):
    st.markdown(
        f"""<div style="background:{color}; color:{NAVY}; padding:1rem 1.25rem;
        border-radius:8px; margin-bottom:.75rem;">
        <strong style="font-size:1.15rem;">{escape(title)}</strong><br>{escape(text)}
        </div>""",
        unsafe_allow_html=True,
    )


def show_header():
    st.markdown(
        f"""<div style="background:{NAVY}; padding:1.75rem; border-radius:12px;
        border-bottom:8px solid {CORAL}; margin-bottom:1.5rem;">
        <h1 style="color:white; margin:0; padding:0;">Segmentasi Pelanggan</h1>
        <p style="color:{PEACH}; margin:.5rem 0 0;">
        Kenali kelompok pelanggan dan tentukan strategi pemasaran yang tepat.</p>
        </div>""",
        unsafe_allow_html=True,
    )


def show_single_tab(artifacts):
    with st.form("single_form"):
        left, right = st.columns(2)
        genre = left.selectbox("Jenis kelamin", ["Male", "Female"])
        age = right.number_input("Usia", 1, 100, 25)
        income = left.number_input("Pendapatan tahunan (k$)", 0, 500, 40)
        score = right.slider("Spending score", 1, 100, 50)
        submitted = st.form_submit_button("Cek segmen", type="primary", width="stretch")

    if submitted:
        data = pd.DataFrame([[genre, age, income, score]], columns=INPUT_COLUMNS)
        segment = predict(data, artifacts)["Segmen"].iloc[0]
        card(segment, "Segmen pelanggan ini.", SAGE)
        card("Saran strategi", get_strategy(income, score), PEACH)


def show_batch_tab(artifacts):
    file = st.file_uploader("Unggah CSV, atau edit data contoh di bawah", type="csv")
    source = read_csv(file) if file else SAMPLE_DATA

    edited = st.data_editor(
        source,
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        key=f"editor_{file.file_id if file else 'sample'}",
        column_config={
            GENRE: st.column_config.SelectboxColumn(options=["Male", "Female"]),
        },
    )

    data, invalid_count = clean_data(edited)
    if invalid_count:
        st.warning(f"{invalid_count} baris dilewati karena kosong atau tidak valid.")
    if data.empty:
        st.info("Isi minimal satu baris data yang lengkap.")
        return

    result = predict(data, artifacts)
    summary = result.groupby("Segmen").agg(
        Pelanggan=(AGE, "size"),
        Usia=(AGE, "mean"),
        Pendapatan=(INCOME, "mean"),
        Skor=(SCORE, "mean"),
    )

    st.subheader("Ringkasan segmen")
    left, right = st.columns(2)
    left.metric("Total pelanggan", len(result))
    right.metric("Segmen terbesar", summary["Pelanggan"].idxmax())
    st.bar_chart(summary["Pelanggan"], color=CORAL)
    st.dataframe(summary.round(1), width="stretch")

    st.subheader("Strategi per segmen")
    for segment, row in summary.iterrows():
        card(segment, get_strategy(row["Pendapatan"], row["Skor"]), PEACH)

    st.subheader("Hasil per pelanggan")
    st.dataframe(result, hide_index=True, width="stretch")
    st.download_button(
        "Unduh hasil (CSV)",
        result.to_csv(index=False),
        file_name="hasil_segmentasi.csv",
        mime="text/csv",
    )


def main():
    st.set_page_config(page_title="Segmentasi Pelanggan", page_icon="🛍️")
    show_header()

    try:
        artifacts = load_artifacts()
    except FileNotFoundError:
        st.error(f"Model tidak ditemukan di: {MODEL_PATH.resolve()}")
        st.stop()

    if not hasattr(artifacts["model"], "predict"):
        st.error("Model ini tidak punya metode predict, sehingga tidak bisa menilai data baru.")
        st.stop()

    single_tab, batch_tab = st.tabs(["Satu pelanggan", "Banyak pelanggan"])
    with single_tab:
        show_single_tab(artifacts)
    with batch_tab:
        show_batch_tab(artifacts)


if __name__ == "__main__":
    main()