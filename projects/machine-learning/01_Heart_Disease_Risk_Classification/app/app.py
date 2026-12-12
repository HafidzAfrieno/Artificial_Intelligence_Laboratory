import joblib
import pandas as pd
import streamlit as st
from huggingface_hub import HfApi, hf_hub_download

# ==========================================
# 1. KONFIGURASI HALAMAN & PAKSA LIGHT MODE
# ==========================================
st.set_page_config(
    page_title="CardioCare AI — Skrining Risiko Penyakit Jantung",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Inject Google Fonts, Material Symbols & Design System CSS (100% sesuai desain asli)
st.markdown(
    """
    <link href="https://fonts.googleapis.com/css2?family=Manrope:wght@600;700&family=Open+Sans:wght@400;600&family=Source+Code+Pro:wght@500&display=swap" rel="stylesheet">
    <link href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:wght,FILL@100..700,0..1&display=block" rel="stylesheet">

    <style>
    :root, html, body, .stApp {
        color-scheme: light !important;
        background-color: #F7FAF6 !important;
        color: #181C1A !important;
        font-family: 'Open Sans', sans-serif !important;
    }

    /* Sembunyikan chrome default Streamlit agar header full-width menyatu */
    header[data-testid="stHeader"], [data-testid="stToolbar"], #MainMenu, footer {
        display: none !important;
    }

    /* Kontainer utama mengikuti max-w-5xl (1024px) */
    .block-container {
        max-width: 1024px !important;
        padding-top: 0 !important;
        padding-bottom: 0 !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
        margin: 0 auto !important;
    }

    .material-symbols-outlined {
        font-family: 'Material Symbols Outlined';
        font-weight: normal;
        font-style: normal;
        line-height: 1;
        letter-spacing: normal;
        text-transform: none;
        display: inline-block;
        white-space: nowrap;
        word-wrap: normal;
        direction: ltr;
        vertical-align: middle;
        -webkit-font-smoothing: antialiased;
    }

    /* ================= SLIM HOSPITAL HEADER ================= */
    .hospital-topbar {
        background-color: #00563E;
        color: #FFFFFF;
        border-bottom: 1px solid #226F54;
        margin-left: calc(-50vw + 50%);
        margin-right: calc(-50vw + 50%);
        padding: 1.5rem 2rem;
        margin-bottom: 2rem;
    }
    .hospital-topbar-inner {
        max-width: 960px;
        margin: 0 auto;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
    }
    .header-brand {
        display: flex;
        align-items: center;
        gap: 1rem;
    }
    .header-icon-box {
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background-color: #226F54;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
        color: #FFFFFF;
    }
    .header-title {
        font-family: 'Manrope', sans-serif !important;
        font-size: 22px;
        font-weight: 700;
        line-height: 28px;
        color: #FFFFFF !important;
        margin: 0;
    }
    .header-subtitle {
        font-family: 'Open Sans', sans-serif !important;
        font-size: 14px;
        font-weight: 400;
        line-height: 20px;
        color: rgba(255, 255, 255, 0.9) !important;
        margin: 2px 0 0 0;
    }
    .repo-pill {
        display: inline-flex;
        align-items: center;
        gap: 8px;
        padding: 8px 14px;
        border-radius: 9999px;
        background-color: #226F54;
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #FFFFFF !important;
        font-family: 'Source Code Pro', monospace !important;
        font-size: 13px;
        font-weight: 500;
    }

    /* ================= QUICK SAMPLE BAR ================= */
    .sample-bar-label {
        display: flex;
        align-items: center;
        gap: 8px;
        font-family: 'Open Sans', sans-serif;
        font-size: 14px;
        font-weight: 600;
        color: #181C1A;
        padding-top: 6px;
    }

    /* Styling kontainer border Streamlit */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF !important;
        border: 1px solid #BFC9C2 !important;
        border-radius: 16px !important;
        padding: 1.75rem !important;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05) !important;
        margin-bottom: 1.5rem !important;
    }

    /* ================= FORM HEADER & SUBHEADERS ================= */
    .card-header-flex {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        border-bottom: 1px solid #DBE5DD;
        padding-bottom: 1rem;
        margin-bottom: 1.25rem;
    }
    .card-title-main {
        font-family: 'Manrope', sans-serif !important;
        font-size: 22px;
        font-weight: 700;
        line-height: 28px;
        color: #181C1A !important;
        margin: 0;
    }
    .card-subtitle-main {
        font-family: 'Open Sans', sans-serif !important;
        font-size: 14px;
        color: #3F4944 !important;
        margin: 2px 0 0 0;
    }
    .badge-active {
        font-family: 'Open Sans', sans-serif;
        font-size: 12px;
        font-weight: 600;
        padding: 4px 12px;
        border-radius: 9999px;
        background-color: #CBEAD9;
        color: #1B352A;
    }
    .col-section-heading {
        font-family: 'Manrope', sans-serif !important;
        font-size: 16px;
        font-weight: 600;
        line-height: 22px;
        color: #00563E !important;
        border-bottom: 1px solid #DBE5DD;
        padding-bottom: 6px;
        margin-bottom: 12px;
    }

    /* ================= INPUT & SELECTBOX STYLING ================= */
    label, [data-testid="stWidgetLabel"] p {
        font-family: 'Open Sans', sans-serif !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        color: #181C1A !important;
    }
    .helper-text {
        font-family: 'Open Sans', sans-serif;
        font-size: 12px;
        line-height: 18px;
        color: #3F4944;
        margin-top: -10px;
        margin-bottom: 8px;
    }

    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div {
        background-color: #FFFFFF !important;
        border: 1px solid #BFC9C2 !important;
        border-radius: 12px !important;
        color: #181C1A !important;
        min-height: 42px !important;
    }
    div[data-baseweb="input"] > div:focus-within,
    div[data-baseweb="select"] > div:focus-within {
        border-color: #00563E !important;
        box-shadow: 0 0 0 2px #CBEAD9 !important;
    }
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #181C1A !important;
        background-color: transparent !important;
        font-family: 'Open Sans', sans-serif !important;
        font-size: 14px !important;
    }
    div[data-baseweb="input"] button {
        background-color: #F1F4F0 !important;
        color: #181C1A !important;
    }

    /* Dropdown Popover */
    div[data-baseweb="popover"], ul[role="listbox"] {
        background-color: #FFFFFF !important;
        border: 1px solid #BFC9C2 !important;
        border-radius: 12px !important;
    }
    ul[role="listbox"] li {
        background-color: #FFFFFF !important;
        color: #181C1A !important;
        font-size: 14px !important;
    }
    ul[role="listbox"] li:hover,
    ul[role="listbox"] li[aria-selected="true"] {
        background-color: #CBEAD9 !important;
        color: #1B352A !important;
        font-weight: 600 !important;
    }

    /* ================= BUTTONS (PILL SAMPLES & ACTIONS) ================= */
    div.stButton > button[kind="secondary"] {
        background-color: #FFFFFF !important;
        color: #00563E !important;
        border: 1px solid #BFC9C2 !important;
        border-radius: 9999px !important;
        padding: 0.35rem 0.9rem !important;
        font-family: 'Open Sans', sans-serif !important;
        font-size: 12px !important;
        font-weight: 600 !important;
        transition: all 150ms ease-out !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #CBEAD9 !important;
        color: #1B352A !important;
        border-color: #00563E !important;
    }
    div.stButton > button[kind="secondary"] p {
        color: inherit !important;
        font-size: 12px !important;
        font-weight: 600 !important;
    }

    div.stButton > button[kind="primary"] {
        background-color: #00563E !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.65rem 1.5rem !important;
        font-family: 'Open Sans', sans-serif !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        transition: all 150ms ease-out !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #226F54 !important;
    }
    div.stButton > button[kind="primary"] p {
        color: #FFFFFF !important;
        font-size: 14px !important;
        font-weight: 600 !important;
    }

    /* ================= PROBABILITY CARDS & BANNER ================= */
    .results-header-row {
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin-top: 0.5rem;
        margin-bottom: 1rem;
    }
    .patient-mono-tag {
        font-family: 'Source Code Pro', monospace;
        font-size: 13px;
        font-weight: 500;
        color: #3F4944;
    }

    .prob-card {
        background-color: #FFFFFF;
        border: 1px solid #BFC9C2;
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 1px 2px 0 rgba(0, 0, 0, 0.05);
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        gap: 16px;
        height: 100%;
    }
    .prob-card-head {
        display: flex;
        align-items: center;
        justify-content: space-between;
        border-bottom: 1px solid #DBE5DD;
        padding-bottom: 10px;
    }
    .prob-card-title {
        font-family: 'Manrope', sans-serif;
        font-size: 18px;
        font-weight: 600;
        line-height: 24px;
        color: #181C1A;
        margin: 0;
    }
    .prob-card-sub {
        font-family: 'Open Sans', sans-serif;
        font-size: 12px;
        line-height: 18px;
        color: #3F4944;
        margin: 2px 0 0 0;
    }
    .icon-circle-success {
        width: 40px;
        height: 40px;
        border-radius: 9999px;
        background-color: #DCFCE7;
        color: #15803D;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .icon-circle-error {
        width: 40px;
        height: 40px;
        border-radius: 9999px;
        background-color: #FFDAD6;
        color: #BA1A1A;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .display-prob-success {
        font-family: 'Manrope', sans-serif;
        font-size: 36px;
        font-weight: 700;
        line-height: 44px;
        letter-spacing: -0.5px;
        color: #15803D;
        font-variant-numeric: tabular-nums;
        margin: 0 0 8px 0;
    }
    .display-prob-error {
        font-family: 'Manrope', sans-serif;
        font-size: 36px;
        font-weight: 700;
        line-height: 44px;
        letter-spacing: -0.5px;
        color: #BA1A1A;
        font-variant-numeric: tabular-nums;
        margin: 0 0 8px 0;
    }
    .display-prob-neutral {
        font-family: 'Manrope', sans-serif;
        font-size: 36px;
        font-weight: 700;
        line-height: 44px;
        letter-spacing: -0.5px;
        color: #6F7973;
        font-variant-numeric: tabular-nums;
        margin: 0 0 8px 0;
    }
    .progress-track {
        width: 100%;
        height: 12px;
        border-radius: 9999px;
        background-color: #F1F4F0;
        overflow: hidden;
    }
    .progress-fill-success {
        height: 100%;
        background-color: #15803D;
        border-radius: 9999px;
    }
    .progress-fill-error {
        height: 100%;
        background-color: #BA1A1A;
        border-radius: 9999px;
    }

    /* Summary Banner */
    .summary-banner-success {
        margin-top: 1.25rem;
        padding: 20px 24px;
        border-radius: 12px;
        background-color: #DCFCE7;
        color: #14532D;
        border: 1px solid rgba(21, 128, 61, 0.2);
        display: flex;
        align-items: flex-start;
        gap: 16px;
    }
    .summary-banner-error {
        margin-top: 1.25rem;
        padding: 20px 24px;
        border-radius: 12px;
        background-color: #FFDAD6;
        color: #93000A;
        border: 1px solid rgba(186, 26, 26, 0.2);
        display: flex;
        align-items: flex-start;
        gap: 16px;
    }
    .summary-banner-neutral {
        margin-top: 1.25rem;
        padding: 20px 24px;
        border-radius: 12px;
        background-color: #F1F4F0;
        color: #181C1A;
        border: 1px solid #BFC9C2;
        display: flex;
        align-items: flex-start;
        gap: 16px;
    }
    .summary-title {
        font-family: 'Manrope', sans-serif;
        font-size: 16px;
        font-weight: 600;
        line-height: 22px;
        margin: 0 0 4px 0;
    }
    .summary-desc {
        font-family: 'Open Sans', sans-serif;
        font-size: 14px;
        line-height: 20px;
        margin: 0;
    }

    /* ================= MINIMAL HOSPITAL FOOTER ================= */
    .hospital-footer {
        background-color: #F1F4F0;
        border-top: 1px solid #BFC9C2;
        margin-left: calc(-50vw + 50%);
        margin-right: calc(-50vw + 50%);
        padding: 1rem 2rem;
        margin-top: 3rem;
    }
    .hospital-footer-inner {
        max-width: 960px;
        margin: 0 auto;
        display: flex;
        flex-wrap: wrap;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
    }
    .footer-disclaimer {
        font-family: 'Open Sans', sans-serif;
        font-size: 12px;
        color: #3F4944;
        margin: 0;
    }
    .footer-stack {
        font-family: 'Open Sans', sans-serif;
        font-size: 12px;
        font-weight: 600;
        color: #00563E;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# 2. PEMUATAN PIPELINE MODEL DARI HUGGING FACE
# ==========================================
REPO_ID = "HafidzAfrieno/HeartDiseaseRisk_Classification"


@st.cache_resource(show_spinner="Memuat pipeline model dari Hugging Face Hub...")
def load_hf_pipeline(repo_id: str):
    api = HfApi()
    repo_files = api.list_repo_files(repo_id=repo_id)
    model_candidates = [f for f in repo_files if f.endswith((".joblib", ".pkl"))]
    if not model_candidates:
        raise FileNotFoundError(
            f"Tidak ditemukan file .joblib atau .pkl pada repositori {repo_id}."
        )
    model_filename = model_candidates[0]
    local_model_path = hf_hub_download(repo_id=repo_id, filename=model_filename)
    return joblib.load(local_model_path)


# ==========================================
# 3. STATE MANAGEMENT & SAMPEL DATASET
# ==========================================
SAMPLES = [
    {"age": 40, "sex": "M", "chest": "ATA", "bp": 140, "chol": 289, "fbs": 0, "ecg": "Normal", "hr": 172, "angina": "N", "oldpeak": 0.0, "slope": "Up"},
    {"age": 49, "sex": "F", "chest": "NAP", "bp": 160, "chol": 180, "fbs": 0, "ecg": "Normal", "hr": 156, "angina": "N", "oldpeak": 1.0, "slope": "Flat"},
    {"age": 37, "sex": "M", "chest": "ATA", "bp": 130, "chol": 283, "fbs": 0, "ecg": "ST", "hr": 98, "angina": "N", "oldpeak": 0.0, "slope": "Up"},
]


def apply_sample(idx: int, clear_result: bool = False):
    s = SAMPLES[idx]
    st.session_state["f_age"] = s["age"]
    st.session_state["f_sex"] = s["sex"]
    st.session_state["f_chest"] = s["chest"]
    st.session_state["f_bp"] = s["bp"]
    st.session_state["f_chol"] = s["chol"]
    st.session_state["f_fbs"] = s["fbs"]
    st.session_state["f_ecg"] = s["ecg"]
    st.session_state["f_hr"] = s["hr"]
    st.session_state["f_angina"] = s["angina"]
    st.session_state["f_oldpeak"] = s["oldpeak"]
    st.session_state["f_slope"] = s["slope"]
    if clear_result:
        st.session_state["prediction_result"] = None


if "f_age" not in st.session_state:
    apply_sample(0, clear_result=True)

if "prediction_result" not in st.session_state:
    st.session_state["prediction_result"] = None

# ==========================================
# 4. SLIM HOSPITAL HEADER
# ==========================================
st.markdown(
    f"""
    <header class="hospital-topbar">
        <div class="hospital-topbar-inner">
            <div class="header-brand">
                <div class="header-icon-box">
                    <span class="material-symbols-outlined" style="font-size: 24px; font-variation-settings: 'FILL' 1;">cardiology</span>
                </div>
                <div>
                    <h1 class="header-title">CardioCare AI — Skrining Risiko Penyakit Jantung</h1>
                    <p class="header-subtitle">Pendukung keputusan klinis berbasis Machine Learning untuk estimasi probabilitas Absence dan Presence.</p>
                </div>
            </div>
            <div class="repo-pill">
                <span class="material-symbols-outlined" style="font-size: 16px;">verified</span>
                <span>{REPO_ID}</span>
            </div>
        </div>
    </header>
    """,
    unsafe_allow_html=True,
)

# Muat Pipeline Model (di-cache agar tidak diunduh ulang tiap rerun)
try:
    model = load_hf_pipeline(REPO_ID)
except Exception as e:
    st.error(f"Gagal memuat pipeline model dari Hugging Face ({REPO_ID}): {e}")
    st.stop()

# ==========================================
# 5. QUICK SAMPLE PATIENT BAR
# ==========================================
st.markdown(
    """
    <div style="background-color: #F1F4F0; border: 1px solid #BFC9C2; border-radius: 12px; padding: 12px 20px; margin-bottom: 1.5rem;">
        <div class="sample-bar-label" style="padding-top: 0; margin-bottom: 8px;">
            <span class="material-symbols-outlined" style="font-size: 20px; color: #00563E;">clinical_notes</span>
            <span>Uji Cepat Sampel Dataset:</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

sb1, sb2, sb3, _ = st.columns([1.3, 1.3, 1.3, 1.1])
with sb1:
    st.button("Pasien #1 · 40 thn (M, ATA)", key="btn_s1", on_click=apply_sample, args=(0,), use_container_width=True)
with sb2:
    st.button("Pasien #2 · 49 thn (F, NAP)", key="btn_s2", on_click=apply_sample, args=(1,), use_container_width=True)
with sb3:
    st.button("Pasien #3 · 37 thn (M, ST)", key="btn_s3", on_click=apply_sample, args=(2,), use_container_width=True)

st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

# ==========================================
# 6. PATIENT PARAMETER INTAKE FORM CARD
# ==========================================
SEX_LABELS = {"M": "M — Laki-laki", "F": "F — Perempuan"}
CHEST_LABELS = {
    "ATA": "ATA — Atypical Angina",
    "NAP": "NAP — Non-Anginal Pain",
    "ASY": "ASY — Asymptomatic",
    "TA": "TA — Typical Angina",
}
ANGINA_LABELS = {"N": "N — Tidak ada angina", "Y": "Y — Ya, terindikasi angina"}
FBS_LABELS = {0: "0 — Normal (≤ 120 mg/dl)", 1: "1 — Tinggi (> 120 mg/dl)"}
ECG_LABELS = {
    "Normal": "Normal — Gelombang EKG normal",
    "ST": "ST — Abnormalitas gelombang ST-T",
    "LVH": "LVH — Hipertrofi ventrikel kiri",
}
SLOPE_LABELS = {
    "Up": "Up — Menanjak (Upsloping)",
    "Flat": "Flat — Datar",
    "Down": "Down — Menurun (Downsloping)",
}

with st.container(border=True):
    st.markdown(
        """
        <div class="card-header-flex">
            <div>
                <h2 class="card-title-main">Input Parameter Klinis Pasien</h2>
                <p class="card-subtitle-main">Lengkapi 11 fitur klinis pasien di bawah ini untuk menghitung probabilitas risiko jantung.</p>
            </div>
            <span class="badge-active">11 Fitur Input Aktif</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2, gap="large")

    # Left Column: Profil & Gejala Klinis
    with col_left:
        st.markdown('<div class="col-section-heading">Profil &amp; Gejala Klinis</div>', unsafe_allow_html=True)

        r1_c1, r1_c2 = st.columns(2, gap="medium")
        with r1_c1:
            age = st.number_input("Age (Usia)", min_value=1, max_value=120, step=1, key="f_age")
            st.markdown('<div class="helper-text">Satuan: tahun (1–120)</div>', unsafe_allow_html=True)
        with r1_c2:
            sex = st.selectbox(
                "Sex (Jenis Kelamin)",
                options=["M", "F"],
                format_func=lambda x: SEX_LABELS[x],
                key="f_sex",
            )

        chest_pain = st.selectbox(
            "ChestPainType (Tipe Nyeri Dada)",
            options=["ATA", "NAP", "ASY", "TA"],
            format_func=lambda x: CHEST_LABELS[x],
            key="f_chest",
        )

        exercise_angina = st.selectbox(
            "ExerciseAngina (Angina saat Olahraga)",
            options=["N", "Y"],
            format_func=lambda x: ANGINA_LABELS[x],
            key="f_angina",
        )

        fasting_bs = st.selectbox(
            "FastingBS (Gula Darah Puasa)",
            options=[0, 1],
            format_func=lambda x: FBS_LABELS[x],
            key="f_fbs",
        )

    # Right Column: Parameter Vital & EKG
    with col_right:
        st.markdown('<div class="col-section-heading">Parameter Vital &amp; EKG</div>', unsafe_allow_html=True)

        r2_c1, r2_c2 = st.columns(2, gap="medium")
        with r2_c1:
            resting_bp = st.number_input("RestingBP", min_value=0, max_value=260, step=1, key="f_bp")
            st.markdown('<div class="helper-text">Tekanan darah (mm Hg)</div>', unsafe_allow_html=True)
        with r2_c2:
            cholesterol = st.number_input("Cholesterol", min_value=0, max_value=700, step=1, key="f_chol")
            st.markdown('<div class="helper-text">Kolesterol serum (mg/dl)</div>', unsafe_allow_html=True)

        resting_ecg = st.selectbox(
            "RestingECG (Hasil EKG Istirahat)",
            options=["Normal", "ST", "LVH"],
            format_func=lambda x: ECG_LABELS[x],
            key="f_ecg",
        )

        r3_c1, r3_c2 = st.columns(2, gap="medium")
        with r3_c1:
            max_hr = st.number_input("MaxHR", min_value=50, max_value=230, step=1, key="f_hr")
            st.markdown('<div class="helper-text">Detak jantung maks (bpm)</div>', unsafe_allow_html=True)
        with r3_c2:
            oldpeak = st.number_input("Oldpeak", min_value=-5.0, max_value=10.0, step=0.1, format="%.1f", key="f_oldpeak")
            st.markdown('<div class="helper-text">Depresi segmen ST (mm)</div>', unsafe_allow_html=True)

        st_slope = st.selectbox(
            "ST_Slope (Kemiringan Segmen ST)",
            options=["Up", "Flat", "Down"],
            format_func=lambda x: SLOPE_LABELS[x],
            key="f_slope",
        )

    # Form Footer Actions
    st.markdown("<hr style='border: none; border-top: 1px solid #DBE5DD; margin: 1.25rem 0 1rem 0;'>", unsafe_allow_html=True)
    _, btn_reset_col, btn_submit_col = st.columns([2.2, 1.1, 1.4], gap="medium")
    with btn_reset_col:
        st.button(
            "↺ Reset Parameter",
            type="secondary",
            on_click=apply_sample,
            args=(0, True),
            use_container_width=True,
        )
    with btn_submit_col:
        analyze_clicked = st.button("♥ Analisis Risiko Pasien", type="primary", use_container_width=True)

# ==========================================
# 7. EKSEKUSI PIPELINE HANYA SAAT TOMBOL DIKLIK
# ==========================================
if analyze_clicked:
    input_df = pd.DataFrame(
        [
            {
                "Age": int(age),
                "Sex": str(sex),
                "ChestPainType": str(chest_pain),
                "RestingBP": int(resting_bp),
                "Cholesterol": int(cholesterol),
                "FastingBS": int(fasting_bs),
                "RestingECG": str(resting_ecg),
                "MaxHR": int(max_hr),
                "ExerciseAngina": str(exercise_angina),
                "Oldpeak": float(oldpeak),
                "ST_Slope": str(st_slope),
            }
        ]
    )

    try:
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_df)[0]
            classes = list(getattr(model, "classes_", [0, 1]))
            idx_absence = classes.index(0) if 0 in classes else 0
            idx_presence = classes.index(1) if 1 in classes else 1
            prob_absence = float(proba[idx_absence])
            prob_presence = float(proba[idx_presence])
        else:
            pred = int(model.predict(input_df)[0])
            prob_absence = 1.0 if pred == 0 else 0.0
            prob_presence = 1.0 if pred == 1 else 0.0

        st.session_state["prediction_result"] = {
            "abs_pct": prob_absence * 100,
            "pres_pct": prob_presence * 100,
            "prob_presence": prob_presence,
            "tag": f"Profil teranalisis: {int(age)} thn · {sex} · {chest_pain} · RestingBP {int(resting_bp)}",
        }
    except Exception as err:
        st.error(f"Terjadi kesalahan saat memproses prediksi melalui pipeline: {err}")
        st.stop()

# ==========================================
# 8. DUAL PROBABILITY OUTPUT SECTION
# ==========================================
result = st.session_state["prediction_result"]

if result is not None:
    abs_pct = result["abs_pct"]
    pres_pct = result["pres_pct"]
    prob_presence = result["prob_presence"]
    patient_tag = result["tag"]
    abs_text = f"{abs_pct:.2f}%"
    pres_text = f"{pres_pct:.2f}%"
    abs_class = "display-prob-success"
    pres_class = "display-prob-error"
    abs_width = min(max(abs_pct, 0.0), 100.0)
    pres_width = min(max(pres_pct, 0.0), 100.0)
else:
    abs_text = "—"
    pres_text = "—"
    abs_class = "display-prob-neutral"
    pres_class = "display-prob-neutral"
    abs_width = 0.0
    pres_width = 0.0
    patient_tag = "Menunggu eksekusi tombol Analisis Risiko Pasien"

st.markdown(
    f"""
    <div class="results-header-row">
        <h2 class="card-title-main">Hasil Analisis Probabilitas</h2>
        <span class="patient-mono-tag">{patient_tag}</span>
    </div>
    """,
    unsafe_allow_html=True,
)

res_col1, res_col2 = st.columns(2, gap="large")

with res_col1:
    st.markdown(
        f"""
        <div class="prob-card">
            <div class="prob-card-head">
                <div>
                    <h3 class="prob-card-title">Absence (Tidak Terindikasi)</h3>
                    <p class="prob-card-sub">Probabilitas kondisi jantung tanpa risiko utama</p>
                </div>
                <div class="icon-circle-success">
                    <span class="material-symbols-outlined" style="font-size: 22px;">verified_user</span>
                </div>
            </div>
            <div>
                <p class="{abs_class}">{abs_text}</p>
                <div class="progress-track">
                    <div class="progress-fill-success" style="width: {abs_width:.2f}%;"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with res_col2:
    st.markdown(
        f"""
        <div class="prob-card">
            <div class="prob-card-head">
                <div>
                    <h3 class="prob-card-title">Presence (Terindikasi Risiko)</h3>
                    <p class="prob-card-sub">Probabilitas adanya risiko penyakit jantung</p>
                </div>
                <div class="icon-circle-error">
                    <span class="material-symbols-outlined" style="font-size: 22px;">warning</span>
                </div>
            </div>
            <div>
                <p class="{pres_class}">{pres_text}</p>
                <div class="progress-track">
                    <div class="progress-fill-error" style="width: {pres_width:.2f}%;"></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Clinical Screening Summary Banner
if result is None:
    st.markdown(
        """
        <div class="summary-banner-neutral">
            <span class="material-symbols-outlined" style="font-size: 22px; color: #00563E; margin-top: 2px; flex-shrink: 0;">info</span>
            <div>
                <p class="summary-title">Siap Melakukan Skrining Klinis</p>
                <p class="summary-desc">Silakan ubah parameter klinis pasien atau pilih sampel dataset di atas, lalu klik tombol <strong>Analisis Risiko Pasien</strong> untuk memproses prediksi.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
elif prob_presence >= 0.5:
    st.markdown(
        f"""
        <div class="summary-banner-error">
            <span class="material-symbols-outlined" style="font-size: 22px; color: #BA1A1A; margin-top: 2px; flex-shrink: 0;">warning</span>
            <div>
                <p class="summary-title">Kesimpulan Skrining: Presence (Terindikasi Risiko)</p>
                <p class="summary-desc">Berdasarkan 11 parameter klinis pasien, model memprediksi probabilitas Presence sebesar {pres_pct:.2f}%. Disarankan pemeriksaan lanjutan bersama dokter spesialis jantung (kardiolog).</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        f"""
        <div class="summary-banner-success">
            <span class="material-symbols-outlined" style="font-size: 22px; color: #15803D; margin-top: 2px; flex-shrink: 0;">check_circle</span>
            <div>
                <p class="summary-title">Kesimpulan Skrining: Absence (Risiko Rendah)</p>
                <p class="summary-desc">Berdasarkan 11 parameter klinis pasien, model memprediksi probabilitas Absence sebesar {abs_pct:.2f}%. Tetap anjurkan pemantauan rutin dan pola hidup sehat.</p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==========================================
# 9. MINIMAL HOSPITAL DISCLAIMER FOOTER
# ==========================================
st.markdown(
    """
    <div class="hospital-footer">
        <div class="hospital-footer-inner">
            <p class="footer-disclaimer">
                CardioCare AI · Sistem Skrining Klinis · Hasil prediksi merupakan alat bantu awal dan bukan pengganti diagnosis dokter spesialis jantung.
            </p>
            <span class="footer-stack">
                Streamlit 1.68 · Joblib 1.5.2 · HF Hub 2.4.0
            </span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)