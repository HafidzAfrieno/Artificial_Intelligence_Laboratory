from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

NAVY, MINT, YELLOW, CREAM = "#313C6E", "#87CEB4", "#F9E49F", "#FFF0CD"
TAHUN_ACUAN = 2026  # car_age pada dataset = 2026 - model_year
MODEL_PATH = Path(__file__).parent / "final_car_price.pkl"
FITUR = ["brand", "model", "model_year", "milage", "fuel_type", "engine",
         "transmission", "ext_col", "int_col", "accident", "clean_title",
         "horsepower", "car_age"]
NUMERIK = ["model_year", "milage", "horsepower", "car_age"]

st.set_page_config(page_title="Harga Mobil Bekas", page_icon="🚗", layout="wide")
st.markdown(f"""
<style>
.hero {{background:{NAVY}; padding:28px 32px; border-radius:16px;
        border-bottom:10px solid {MINT}; margin-bottom:16px}}
.hero h1, .hero p {{color:{CREAM}; margin:0; padding:0}}
.tag {{background:{YELLOW}; color:{NAVY}; padding:20px 28px; margin-top:12px;
       border:3px dashed {NAVY}; border-radius:12px; text-align:center}}
.tag b {{font-size:2.6rem; display:block}}
</style>
<div class="hero">
  <h1>🚗 Cek Harga Mobil Bekas</h1>
  <p>Perkirakan harga jual dari satu mobil atau seluruh stok showroom.</p>
</div>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def siapkan_data(df):
    """Menyamakan kolom input dengan kolom yang dipakai model."""
    df = df.copy()
    if "horsepower" not in df and "engine" in df:
        df["horsepower"] = df["engine"].astype(str).str.extract(r"([\d.]+)HP")[0]
    if "car_age" not in df and "model_year" in df:
        df["car_age"] = TAHUN_ACUAN - pd.to_numeric(df["model_year"], errors="coerce")

    kolom = list(getattr(model, "feature_names_in_", FITUR))
    hilang = [k for k in kolom if k not in df]
    if hilang:
        raise ValueError(f"Kolom berikut belum ada: {', '.join(hilang)}")

    X = df[kolom].copy()
    for k in X.columns.intersection(NUMERIK):
        X[k] = pd.to_numeric(X[k], errors="coerce")
    return X


def tampilkan_hasil(df):
    a, b, c = st.columns(3)
    a.metric("Jumlah mobil", f"{len(df):,}")
    b.metric("Rata-rata prediksi", f"${df['predicted_price'].mean():,.0f}")
    c.metric("Prediksi tertinggi", f"${df['predicted_price'].max():,.0f}")

    kiri, kanan = st.columns(2)
    if "brand" in df:
        kiri.subheader("Rata-rata harga per merek")
        per_merek = df.groupby("brand")["predicted_price"].mean().nlargest(10)
        kiri.bar_chart(per_merek, horizontal=True, color=NAVY)
    if "milage" in df:
        kanan.subheader("Jarak tempuh vs harga")
        kanan.scatter_chart(df, x="milage", y="predicted_price", color=NAVY)

    if "price" in df:
        valid = df.assign(price=pd.to_numeric(df["price"], errors="coerce"))
        valid = valid.dropna(subset=["price"])
        if len(valid) > 1:
            selisih = valid["price"] - valid["predicted_price"]
            total = ((valid["price"] - valid["price"].mean()) ** 2).sum()
            st.subheader("Seberapa akurat prediksinya?")
            m1, m2 = st.columns(2)
            m1.metric("Rata-rata selisih (MAE)", f"${selisih.abs().mean():,.0f}")
            if total > 0:
                m2.metric("R²", f"{1 - (selisih ** 2).sum() / total:.3f}")
            st.scatter_chart(valid, x="price", y="predicted_price", color=NAVY)

    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Unduh hasil (CSV)", df.to_csv(index=False),
                       "hasil_prediksi.csv", "text/csv", on_click="ignore")


try:
    model = load_model()
except Exception as e:
    st.error(f"Model gagal dimuat dari {MODEL_PATH}: {e}")
    st.stop()

tab_csv, tab_form = st.tabs(["📄 Prediksi dari CSV", "✍️ Input manual"])

with tab_csv:
    file = st.file_uploader("Unggah file CSV", type="csv",
                            on_change=lambda: st.session_state.pop("hasil", None))
    if st.button("Prediksi file", type="primary", disabled=file is None):
        try:
            file.seek(0)
            data = pd.read_csv(file)
            data["predicted_price"] = model.predict(siapkan_data(data))
            st.session_state["hasil"] = data
        except Exception as e:
            st.session_state.pop("hasil", None)
            st.error(f"Prediksi gagal: {e}")
    if "hasil" in st.session_state:
        tampilkan_hasil(st.session_state["hasil"])

with tab_form:
    with st.form("form_mobil"):
        k1, k2, k3 = st.columns(3)
        brand = k1.selectbox("Merek", ["Toyota", "Ford", "Hyundai", "Lexus", "BMW",
                             "Audi", "Acura", "INFINITI", "Tesla", "Land", "Aston",
                             "Lincoln", "Jaguar"], accept_new_options=True)
        nama = k2.text_input("Model", "Supra 3.0 Premium")
        tahun = k3.number_input("Tahun", 1970, TAHUN_ACUAN, 2021)
        milage = k1.number_input("Jarak tempuh (mil)", 0, 1_000_000, 12500)
        fuel = k2.selectbox("Bahan bakar", ["Gasoline", "Hybrid", "E85 Flex Fuel",
                            "Diesel", "Plug-In Hybrid"], accept_new_options=True)
        hp = k3.number_input("Horsepower (boleh kosong)", 0.0, 2000.0, value=None)
        engine = k1.text_input("Mesin", "382.0HP 3.0L Straight 6 Cylinder Engine Gasoline Fuel")
        trans = k2.selectbox("Transmisi", ["A/T", "6-Speed A/T", "7-Speed A/T",
                             "8-Speed A/T", "8-Speed Automatic", "Automatic"],
                             accept_new_options=True)
        ext = k3.text_input("Warna eksterior", "Yellow")
        inte = k1.text_input("Warna interior", "Black")
        accident = k2.selectbox("Riwayat kecelakaan",
                                ["None reported", "At least 1 accident or damage reported"])
        title = k3.selectbox("Clean title", ["Yes", "Tidak diketahui"])
        kirim = st.form_submit_button("Prediksi harga", type="primary")

    if kirim:
        baris = pd.DataFrame([{
            "brand": brand, "model": nama, "model_year": tahun, "milage": milage,
            "fuel_type": fuel, "engine": engine, "transmission": trans,
            "ext_col": ext, "int_col": inte, "accident": accident,
            "clean_title": "Yes" if title == "Yes" else np.nan,
            "horsepower": np.nan if hp is None else hp,
            "car_age": TAHUN_ACUAN - tahun,
        }])
        try:
            harga = model.predict(siapkan_data(baris))[0]
            st.markdown(f'<div class="tag">Perkiraan harga jual<b>${harga:,.0f}</b></div>',
                        unsafe_allow_html=True)
        except Exception as e:
            st.error(f"Prediksi gagal: {e}")