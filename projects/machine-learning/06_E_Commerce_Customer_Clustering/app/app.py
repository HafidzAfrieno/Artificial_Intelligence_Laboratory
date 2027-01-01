from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# ---------- Konfigurasi ----------
APP_DIR = Path(__file__).parent
NAMA_FILE = "clustering_customersegmentation_pipeline.pkl"
LOKASI_MODEL = [
    APP_DIR / NAMA_FILE,
    APP_DIR / "../../model/artifacts" / NAMA_FILE,
]

NUMERIC = [
    "age", "annual_income", "months_active", "avg_monthly_spend",
    "purchase_frequency", "avg_order_value", "discount_usage_rate",
    "return_rate", "browsing_time_minutes", "support_interactions",
]
CATEGORICAL = ["payment_method", "region"]
FEATURES = NUMERIC + CATEGORICAL

# Urutan nilai mengikuti FEATURES
SAMPLES = {
    "Sampel 1": [24, 18500.00, 10, 65.50, 0.70, 35.00, 0.52, 0.35, 25.00, 3, "UPI", "Rural"],
    "Sampel 2": [42, 55000.00, 42, 320.00, 3.00, 95.00, 0.22, 0.12, 85.00, 1, "Wallet", "Semi-Urban"],
    "Sampel 3": [48, 115000.00, 70, 1250.00, 8.20, 220.00, 0.04, 0.02, 165.00, 0, "Card", "Urban"],
}


st.set_page_config(page_title="Customer Clustering", page_icon="🛍️", layout="wide")

st.markdown("""
<style>
.header {background:#694A47; padding:1.6rem 2rem; border-radius:4px 4px 28px 4px;
         border-bottom:8px solid #96C1C5; margin-bottom:1.2rem;}
.header div {color:#FFF0DE;}
.header .judul {font-size:2rem; font-weight:700;}
</style>
<div class="header">
  <div class="judul">E-Commerce Customer Clustering</div>
  <div>Kelompokkan pelanggan berdasarkan profil dan perilaku belanjanya.</div>
</div>
""", unsafe_allow_html=True)


# ---------- Muat model sebelum form ditampilkan ----------
@st.cache_resource(show_spinner="Memuat model...")
def load_artifacts():
    path = next((p for p in LOKASI_MODEL if p.exists()), None)
    if path is None:
        raise FileNotFoundError(f"{NAMA_FILE} tidak ditemukan.")
    return joblib.load(path)


try:
    artifacts = load_artifacts()
    preprocessor = artifacts["preprocessor"]
    model = artifacts["model"]
    cluster_labels = artifacts["cluster_labels"]
    feature_columns = artifacts["feature_columns"]
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

if not hasattr(model, "predict"):
    st.error(f"Model {type(model).__name__} tidak mendukung prediksi data baru.")
    st.stop()

# Kolom mentah yang diminta preprocessor
INPUT_COLUMNS = list(getattr(preprocessor, "feature_names_in_", feature_columns))
st.caption(f"Model siap digunakan: {type(model).__name__}")


# ---------- Fungsi ----------
def nama_cluster(c):
    c = int(c)
    if isinstance(cluster_labels, dict):
        return str(cluster_labels.get(c, cluster_labels.get(str(c), f"Cluster {c}")))
    if isinstance(cluster_labels, (list, tuple)) and 0 <= c < len(cluster_labels):
        if isinstance(cluster_labels[c], str):
            return cluster_labels[c]
    return f"Cluster {c}"


def prediksi(df):
    kurang = [k for k in INPUT_COLUMNS if k not in df.columns]
    if kurang:
        raise ValueError(f"Kolom berikut belum ada: {', '.join(kurang)}")

    data = df.copy()
    angka = [k for k in NUMERIC if k in data.columns]
    data[angka] = data[angka].apply(pd.to_numeric, errors="coerce")

    X = preprocessor.transform(data[INPUT_COLUMNS])
    if hasattr(X, "toarray"):
        X = X.toarray()
    if hasattr(model, "feature_names_in_") and not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(X, columns=model.feature_names_in_)

    hasil = data.drop(columns="cluster", errors="ignore")
    hasil["cluster"] = [nama_cluster(c) for c in model.predict(X)]
    return hasil


def visualisasi(hasil):
    jumlah = hasil["cluster"].value_counts()
    angka = [k for k in NUMERIC if k in hasil.columns]

    a, b = st.columns(2)
    a.metric("Total pelanggan", f"{len(hasil):,}")
    b.metric("Cluster ditemukan", len(jumlah))

    st.subheader("Jumlah pelanggan per cluster")
    st.bar_chart(jumlah, x_label="Cluster", y_label="Jumlah", color="#694A47")

    st.subheader("Sebaran pelanggan")
    kiri, kanan = st.columns(2)
    x = kiri.selectbox("Sumbu X", angka, index=1)
    y = kanan.selectbox("Sumbu Y", angka, index=3)
    st.scatter_chart(hasil, x=x, y=y, color="cluster", x_label=x, y_label=y)

    st.subheader("Rata-rata fitur per cluster")
    st.dataframe(hasil.groupby("cluster")[angka].mean().round(2), width="stretch")

    st.subheader("Data hasil prediksi")
    st.dataframe(hasil, width="stretch")
    st.download_button(
        "Unduh hasil (CSV)",
        hasil.to_csv(index=False).encode("utf-8"),
        file_name="hasil_clustering.csv",
        mime="text/csv",
        on_click="ignore",
    )


def isi_sampel(nilai):
    for kolom, v in zip(FEATURES, nilai):
        st.session_state[kolom] = v
    st.session_state.pop("hasil_manual", None)


def reset_csv():
    st.session_state.pop("hasil_csv", None)


# ---------- Antarmuka ----------
tab_manual, tab_csv = st.tabs(["Input manual", "Prediksi file CSV"])

with tab_manual:
    st.write("Isi form dengan data contoh, lalu klik **Prediksi pelanggan**.")
    for kolom_ui, (nama, nilai) in zip(st.columns(3), SAMPLES.items()):
        kolom_ui.button(nama, on_click=isi_sampel, args=(nilai,), width="stretch")

    with st.form("form_manual"):
        a, b, c = st.columns(3)
        data = {
            "age": a.number_input("Usia", 0, 120, value=None, key="age"),
            "annual_income": a.number_input("Pendapatan tahunan", 0.0, value=None, key="annual_income"),
            "months_active": a.number_input("Lama aktif (bulan)", 0, value=None, key="months_active"),
            "avg_monthly_spend": a.number_input("Belanja bulanan rata-rata", 0.0, value=None, key="avg_monthly_spend"),
            "purchase_frequency": b.number_input("Frekuensi pembelian", 0.0, value=None, key="purchase_frequency"),
            "avg_order_value": b.number_input("Nilai pesanan rata-rata", 0.0, value=None, key="avg_order_value"),
            "discount_usage_rate": b.number_input("Rasio pakai diskon (0-1)", 0.0, 1.0, value=None, format="%.4f", key="discount_usage_rate"),
            "return_rate": b.number_input("Rasio retur (0-1)", 0.0, 1.0, value=None, format="%.4f", key="return_rate"),
            "browsing_time_minutes": c.number_input("Waktu browsing (menit)", 0.0, value=None, key="browsing_time_minutes"),
            "support_interactions": c.number_input("Interaksi dengan support", 0, value=None, key="support_interactions"),
            "payment_method": c.selectbox("Metode pembayaran", ["Card", "UPI", "Wallet"], key="payment_method"),
            "region": c.selectbox("Wilayah", ["Urban", "Semi-Urban", "Rural"], key="region"),
        }
        kirim = st.form_submit_button("Prediksi pelanggan", type="primary")

    if kirim:
        st.session_state.pop("hasil_manual", None)
        if all(data[k] is None for k in NUMERIC):
            st.warning("Isi minimal satu kolom angka atau pilih data sampel.")
        else:
            try:
                st.session_state["hasil_manual"] = prediksi(pd.DataFrame([data]))
            except Exception as e:
                st.error(f"Prediksi gagal: {e}")

    if "hasil_manual" in st.session_state:
        hasil = st.session_state["hasil_manual"]
        st.success(f"Hasil segmentasi: **{hasil['cluster'].iat[0]}**")
        st.dataframe(hasil, width="stretch", hide_index=True)

with tab_csv:
    file = st.file_uploader("Unggah file CSV", type="csv", on_change=reset_csv)

    if st.button("Prediksi file", type="primary"):
        reset_csv()
        if file is None:
            st.warning("Unggah file CSV terlebih dahulu.")
        else:
            try:
                file.seek(0)
                st.session_state["hasil_csv"] = prediksi(pd.read_csv(file))
            except Exception as e:
                st.error(f"Prediksi gagal: {e}")

    if "hasil_csv" in st.session_state:
        visualisasi(st.session_state["hasil_csv"])