from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "final_diabetes_model.pkl"

SMOKING = {
    "never": "Tidak pernah merokok",
    "former": "Dulu merokok, sudah berhenti",
    "current": "Masih merokok",
    "not current": "Saat ini tidak merokok",
    "ever": "Pernah merokok",
    "No Info": "Tidak ada informasi",
}
GENDER = {"Female": "Perempuan", "Male": "Laki-laki", "Other": "Lainnya"}
YA_TIDAK = {0: "Tidak", 1: "Ya"}

st.set_page_config(page_title="Prediksi Resiko Diabetes", page_icon="🩺")

st.markdown(
    """
    <style>
    .stApp { background: #E4EEEA; color: #123B36; }
    header[data-testid="stHeader"] { background: transparent; }
    .block-container { max-width: 760px; padding-top: 3rem; }
    .judul {
        background: #123B36; border-radius: 16px;
        padding: 1.6rem 1.8rem; margin-bottom: 1.2rem;
    }
    .judul h1 { color: #FFFFFF; font-size: 1.9rem; margin: 0; padding: 0; }
    .judul p { color: #A9CDB8; margin: .4rem 0 0; }
    div[data-testid="stForm"] {
        background: #FFFFFF; border: 1px solid #A9CDB8;
        border-radius: 16px; padding: 1.5rem;
    }
    .hasil { border-radius: 16px; padding: 1.4rem 1.6rem; margin-top: 1rem; }
    .hasil strong { display: block; font-size: 1.35rem; }
    .rendah { background: #1E7D46; color: #FFFFFF; }
    .tinggi { background: #B3261E; color: #FFFFFF; }
    .prob {
        border-radius: 12px; padding: 1rem; margin: .8rem 0;
        background: #FFFFFF; text-align: center; color: #123B36;
    }
    .prob b { display: block; font-size: 2rem; }
    .prob-ya { border: 2px solid #B3261E; }
    .prob-ya b { color: #B3261E; }
    .prob-tidak { border: 2px solid #1E7D46; }
    .prob-tidak b { color: #1E7D46; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.markdown(
    """
    <div class="judul">
        <h1>Prediksi Resiko Diabetes</h1>
        <p>Isi data kesehatan Anda, lalu klik tombol Prediksi.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    model = load_model()
except FileNotFoundError:
    st.error(f"File model tidak ditemukan di: {MODEL_PATH.resolve()}")
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat. Cek versi scikit-learn. Detail: {e}")
    st.stop()

with st.form("form_prediksi"):
    st.subheader("Data diri")
    kol1, kol2 = st.columns(2)
    with kol1:
        gender = st.selectbox("Jenis kelamin", list(GENDER), format_func=GENDER.get)
        age = st.number_input("Usia (tahun)", 1, 120, 30)
    with kol2:
        smoking = st.selectbox("Riwayat merokok", list(SMOKING), format_func=SMOKING.get)
        bmi = st.number_input(
            "Indeks massa tubuh (BMI)", 10.0, 100.0, 23.0, step=0.1,
            help="Berat badan (kg) dibagi tinggi badan (m) kuadrat.",
        )

    st.subheader("Kondisi kesehatan")
    kol3, kol4 = st.columns(2)
    with kol3:
        hypertension = st.radio(
            "Punya tekanan darah tinggi?", [0, 1],
            format_func=YA_TIDAK.get, horizontal=True,
        )
        hba1c = st.number_input(
            "Kadar HbA1c (%)", 3.0, 15.0, 5.5, step=0.1,
            help="Rata-rata gula darah 2–3 bulan terakhir, dari tes laboratorium.",
        )
    with kol4:
        heart = st.radio(
            "Punya penyakit jantung?", [0, 1],
            format_func=YA_TIDAK.get, horizontal=True,
        )
        glucose = st.number_input("Kadar gula darah (mg/dL)", 50, 500, 100)

    submit = st.form_submit_button("Prediksi", type="primary", width="stretch")

if submit:
    # Nama dan urutan kolom harus sama dengan data latih (tanpa 'diabetes')
    data = pd.DataFrame([{
        "gender": gender,
        "age": float(age),
        "hypertension": hypertension,
        "heart_disease": heart,
        "smoking_history": smoking,
        "bmi": bmi,
        "HbA1c_level": hba1c,
        "blood_glucose_level": glucose,
    }])

    try:
        pred = int(model.predict(data)[0])
        proba = model.predict_proba(data)[0]
        kelas_model = list(model.classes_)
        prob_tidak = float(proba[kelas_model.index(0)])
        prob_ya = float(proba[kelas_model.index(1)])
    except Exception as e:
        st.error(f"Prediksi gagal. Pastikan model menerima data mentah. Detail: {e}")
        st.stop()

    if pred == 1:
        kelas, judul = "tinggi", "Terindikasi diabetes"
        saran = "Sebaiknya segera periksakan diri ke dokter."
    else:
        kelas, judul = "rendah", "Tidak terindikasi diabetes"
        saran = "Tetap jaga pola makan, aktif bergerak, dan cek kesehatan berkala."

    st.markdown(
        f'<div class="hasil {kelas}"><strong>{judul}</strong>{saran}</div>',
        unsafe_allow_html=True,
    )

    kol_ya, kol_tidak = st.columns(2)
    kol_ya.markdown(
        f'<div class="prob prob-ya">Probabilitas terkena<b>{prob_ya:.1%}</b></div>',
        unsafe_allow_html=True,
    )
    kol_tidak.markdown(
        f'<div class="prob prob-tidak">Probabilitas tidak terkena<b>{prob_tidak:.1%}</b></div>',
        unsafe_allow_html=True,
    )

st.caption("Hasil ini hanya skrining awal, bukan diagnosis medis.")