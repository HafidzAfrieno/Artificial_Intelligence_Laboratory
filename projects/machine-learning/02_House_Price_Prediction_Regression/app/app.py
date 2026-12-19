from pathlib import Path
import random
import sys

import joblib
import pandas as pd
import streamlit as st

# Pastikan folder app/ ada di sys.path agar joblib bisa menemukan preprocessing.py
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

# Import fungsi preprocessing secara eksplisit sebelum load model (.pkl)
from preprocessing import fe_numeric, fe_categorical

MODEL_PATH = BASE_DIR / "final_ridge_house_price.pkl"

# ==============================================================================
# 1. KONFIGURASI HALAMAN
# ==============================================================================
st.set_page_config(
    page_title="HomiPredict — Prediksi Harga Rumah",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# 2. DATASET SAMPEL REFERENSI
# ==============================================================================
SAMPLE_DATA = [
    {"area": 7420, "bedrooms": 4, "bathrooms": 2, "stories": 3, "mainroad": "yes", "guestroom": "no", "basement": "no", "hotwaterheating": "no", "airconditioning": "yes", "parking": 2, "prefarea": "yes", "furnishingstatus": "furnished"},
    {"area": 8960, "bedrooms": 4, "bathrooms": 4, "stories": 4, "mainroad": "yes", "guestroom": "no", "basement": "no", "hotwaterheating": "no", "airconditioning": "yes", "parking": 3, "prefarea": "no", "furnishingstatus": "furnished"},
    {"area": 9960, "bedrooms": 3, "bathrooms": 2, "stories": 2, "mainroad": "yes", "guestroom": "no", "basement": "yes", "hotwaterheating": "no", "airconditioning": "no", "parking": 2, "prefarea": "yes", "furnishingstatus": "semi-furnished"},
    {"area": 7500, "bedrooms": 4, "bathrooms": 2, "stories": 2, "mainroad": "yes", "guestroom": "no", "basement": "yes", "hotwaterheating": "no", "airconditioning": "yes", "parking": 3, "prefarea": "yes", "furnishingstatus": "furnished"},
    {"area": 7420, "bedrooms": 4, "bathrooms": 1, "stories": 2, "mainroad": "yes", "guestroom": "yes", "basement": "yes", "hotwaterheating": "no", "airconditioning": "yes", "parking": 2, "prefarea": "no", "furnishingstatus": "furnished"},
    {"area": 7500, "bedrooms": 3, "bathrooms": 3, "stories": 1, "mainroad": "yes", "guestroom": "no", "basement": "yes", "hotwaterheating": "no", "airconditioning": "yes", "parking": 2, "prefarea": "yes", "furnishingstatus": "semi-furnished"},
    {"area": 8580, "bedrooms": 4, "bathrooms": 3, "stories": 4, "mainroad": "yes", "guestroom": "no", "basement": "no", "hotwaterheating": "no", "airconditioning": "yes", "parking": 2, "prefarea": "yes", "furnishingstatus": "semi-furnished"},
    {"area": 16200, "bedrooms": 5, "bathrooms": 3, "stories": 2, "mainroad": "yes", "guestroom": "no", "basement": "no", "hotwaterheating": "no", "airconditioning": "no", "parking": 0, "prefarea": "no", "furnishingstatus": "unfurnished"},
]

FURNISHING_LABELS = {
    "furnished": "Furnished\nPerabot lengkap",
    "semi-furnished": "Semi-Furnished\nSebagian perabot",
    "unfurnished": "Unfurnished\nTanpa perabot",
}

NUMERIC_KEYS = ["area", "bedrooms", "bathrooms", "stories", "parking"]
BOOL_KEYS = ["mainroad", "guestroom", "basement", "hotwaterheating", "airconditioning", "prefarea"]

USD_TO_IDR = 18413.15

def format_usd(value: float) -> str:
    """Format angka ke format mata uang Dolar AS (USD)."""
    rounded = int(round(float(value)))
    return f"$ {rounded:,.0f}"


def format_rupiah(value: float) -> str:
    """Format angka ke format mata uang Rupiah (id-ID)."""
    rounded = int(round(float(value)))
    return f"Rp {rounded:,.0f}".replace(",", ".")


# ==============================================================================
# 3. LOAD MODEL ML (CACHED)
# ==============================================================================
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


def predict_house_price(input_dict: dict) -> float:
    model = load_model()
    df_input = pd.DataFrame([input_dict])
    prediction = model.predict(df_input)
    return float(prediction[0])


# ==============================================================================
# 4. SESSION STATE & CALLBACKS
# ==============================================================================
def apply_sample_to_state(sample: dict, preset_id: str | int):
    for k in NUMERIC_KEYS:
        val = int(sample[k])
        st.session_state[f"{k}_val"] = val
        st.session_state[f"{k}_num"] = val
        st.session_state[f"{k}_slider"] = val

    for k in BOOL_KEYS:
        st.session_state[f"{k}_val"] = sample[k] == "yes"

    st.session_state["furnishing_val"] = sample["furnishingstatus"]
    st.session_state["active_preset"] = preset_id

    # Penting: jangan otomatis prediksi saat input / sampel berubah
    st.session_state["is_predicted"] = False


def sync_from_num(field: str):
    val = int(st.session_state[f"{field}_num"])
    st.session_state[f"{field}_val"] = val
    st.session_state[f"{field}_slider"] = val
    st.session_state["is_predicted"] = False


def sync_from_slider(field: str):
    val = int(st.session_state[f"{field}_slider"])
    st.session_state[f"{field}_val"] = val
    st.session_state[f"{field}_num"] = val
    st.session_state["is_predicted"] = False


def init_state():
    if "area_val" not in st.session_state:
        apply_sample_to_state(SAMPLE_DATA[0], 0)
        st.session_state["predicted_price"] = None
        st.session_state["is_predicted"] = False


def on_sample_click(index: int, message: str):
    apply_sample_to_state(SAMPLE_DATA[index], index)
    st.toast(message)


def on_random_click():
    idx = random.randint(0, len(SAMPLE_DATA) - 1)
    apply_sample_to_state(SAMPLE_DATA[idx], "random")
    st.toast(f"Sampel acak (#{idx + 1}) dimuat ke form. Klik tombol Prediksi untuk menghitung.")


def on_reset_click():
    apply_sample_to_state(SAMPLE_DATA[0], 0)
    st.session_state["predicted_price"] = None
    st.session_state["is_predicted"] = False
    st.toast("Form dikembalikan ke pengaturan awal.")


def on_input_change():
    # Tandai hasil perlu dihitung ulang saat user mengubah input
    st.session_state["is_predicted"] = False


def collect_input_dict() -> dict:
    return {
        "area": int(st.session_state["area_val"]),
        "bedrooms": int(st.session_state["bedrooms_val"]),
        "bathrooms": int(st.session_state["bathrooms_val"]),
        "stories": int(st.session_state["stories_val"]),
        "mainroad": "yes" if st.session_state["mainroad_val"] else "no",
        "guestroom": "yes" if st.session_state["guestroom_val"] else "no",
        "basement": "yes" if st.session_state["basement_val"] else "no",
        "hotwaterheating": "yes" if st.session_state["hotwaterheating_val"] else "no",
        "airconditioning": "yes" if st.session_state["airconditioning_val"] else "no",
        "parking": int(st.session_state["parking_val"]),
        "prefarea": "yes" if st.session_state["prefarea_val"] else "no",
        "furnishingstatus": st.session_state["furnishing_val"],
    }


init_state()

# ==============================================================================
# 5. CSS CUSTOM (DISALIN LANGSUNG DARI DESAIN HTML/CSS ASLI)
# ==============================================================================
st.markdown(
    """
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap" rel="stylesheet">

<style>
  :root {
    --bg-main: rgb(243, 246, 244);
    --bg-card: #FFFFFF;
    --border-card: rgba(91, 110, 44, 0.12);
    --border-strong: rgba(91, 110, 44, 0.24);

    --primary: rgb(125, 141, 57);
    --primary-dark: rgb(91, 110, 44);
    --primary-soft: rgba(125, 141, 57, 0.10);
    --primary-softer: rgba(125, 141, 57, 0.05);

    --accent: rgb(255, 90, 34);
    --accent-hover: rgb(232, 74, 20);
    --accent-soft: rgba(255, 90, 34, 0.10);

    --text-main: #1F2617;
    --text-secondary: #535E48;
    --text-muted: #7B8571;

    --radius-sm: 10px;
    --radius-md: 12px;
    --radius-lg: 16px;
    --radius-pill: 999px;

    --shadow-sm: 0 2px 10px rgba(45, 58, 22, 0.04);
    --shadow-md: 0 8px 24px rgba(45, 58, 22, 0.06);
    --transition: 0.2s cubic-bezier(0.22, 1, 0.36, 1);
  }

  /* Global & Streamlit Reset */
  html, body, .stApp {
    font-family: 'Plus Jakarta Sans', 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
    background-color: var(--bg-main) !important;
    color: var(--text-main) !important;
  }

  #MainMenu, header[data-testid="stHeader"], footer, [data-testid="stToolbar"] {
    display: none !important;
    visibility: hidden !important;
  }

  .block-container {
    max-width: 1240px !important;
    padding: 0 24px 36px 24px !important;
    margin: 0 auto !important;
  }

  /* Sticky Header */
  .site-header {
    position: sticky;
    top: 0;
    z-index: 40;
    background: rgba(243, 246, 244, 0.92);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border-bottom: 1px solid var(--border-card);
    margin: 0 -24px 28px -24px;
  }

  .header-inner {
    max-width: 1240px;
    margin: 0 auto;
    padding: 16px 24px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
  }

  .brand {
    display: flex;
    align-items: center;
    gap: 12px;
    text-decoration: none;
    color: inherit;
  }

  .brand-icon {
    width: 42px;
    height: 42px;
    border-radius: var(--radius-md);
    background: var(--primary-soft);
    border: 1px solid var(--border-card);
    display: grid;
    place-items: center;
    color: var(--primary-dark);
    flex-shrink: 0;
  }

  .brand-title {
    font-size: 1.125rem;
    font-weight: 700;
    color: var(--primary-dark);
    letter-spacing: -0.015em;
    line-height: 1.2;
  }

  .brand-subtitle {
    font-size: 0.78rem;
    color: var(--text-muted);
    font-weight: 500;
  }

  .nav-links {
    display: flex;
    align-items: center;
    gap: 6px;
    background: var(--bg-card);
    padding: 5px;
    border-radius: var(--radius-pill);
    border: 1px solid var(--border-card);
    box-shadow: var(--shadow-sm);
  }

  .nav-links a {
    text-decoration: none !important;
    font-size: 0.875rem;
    font-weight: 600;
    color: var(--text-secondary) !important;
    padding: 7px 16px;
    border-radius: var(--radius-pill);
    transition: background-color var(--transition), color var(--transition);
  }

  .nav-links a:hover {
    background-color: var(--primary-soft);
    color: var(--primary-dark) !important;
  }

  /* Main White Card Wrapper (st.container with key="form_card") */
  .st-key-form_card {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-card) !important;
    border-radius: var(--radius-lg) !important;
    box-shadow: var(--shadow-sm) !important;
    padding: 24px !important;
    margin-bottom: 20px !important;
  }

  .section-header {
    margin-bottom: 16px;
  }

  .section-title {
    font-size: 1.15rem !important;
    font-weight: 700 !important;
    color: var(--primary-dark) !important;
    letter-spacing: -0.01em !important;
    margin: 0 !important;
    padding: 0 !important;
  }

  .section-desc {
    font-size: 0.85rem;
    color: var(--text-muted);
    margin: 4px 0 0 0;
  }

  /* Sample Presets Bar */
  .st-key-presets_bar {
    background: var(--bg-main) !important;
    border: 1px solid var(--border-card) !important;
    border-radius: var(--radius-md) !important;
    padding: 12px 16px !important;
    margin-bottom: 20px !important;
  }

  .sample-presets-label {
    font-size: 0.82rem;
    font-weight: 700;
    color: var(--primary-dark);
    display: flex;
    align-items: center;
    gap: 6px;
    height: 100%;
    padding-top: 6px;
  }

  /* Preset Pill Buttons */
  .st-key-presets_bar button {
    font-family: inherit !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    border-radius: var(--radius-pill) !important;
    padding: 6px 12px !important;
    min-height: 34px !important;
    transition: all var(--transition) !important;
    box-shadow: none !important;
  }

  .st-key-presets_bar button[kind="secondary"] {
    color: var(--primary-dark) !important;
    background: var(--bg-card) !important;
    border: 1px solid var(--border-strong) !important;
  }

  .st-key-presets_bar button[kind="secondary"]:hover {
    background: var(--primary-soft) !important;
    border-color: var(--primary) !important;
  }

  .st-key-presets_bar button[kind="primary"] {
    color: #FFFFFF !important;
    background: var(--primary) !important;
    border: 1px solid var(--primary) !important;
  }

  /* Group Label with divider line */
  .group-label {
    font-size: 0.78rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--primary-dark);
    margin: 10px 0 12px 0;
    display: flex;
    align-items: center;
    gap: 8px;
  }

  .group-label::after {
    content: "";
    flex: 1;
    height: 1px;
    background: var(--border-card);
  }

  /* Control Box for Numeric Inputs + Sliders */
  [class*="st-key-ctrl_"] {
    background: var(--bg-main) !important;
    border: 1px solid var(--border-card) !important;
    border-radius: var(--radius-md) !important;
    padding: 12px 14px !important;
    transition: border-color var(--transition) !important;
  }

  [class*="st-key-ctrl_"]:focus-within {
    border-color: var(--primary) !important;
  }

  .control-label-text {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-main);
    padding-top: 6px;
  }

  /* Number input styling */
  [class*="st-key-ctrl_"] [data-testid="stNumberInputContainer"] {
    border-radius: 8px !important;
    border: 1px solid var(--border-card) !important;
    background: var(--bg-card) !important;
  }

  [class*="st-key-ctrl_"] [data-testid="stNumberInput"] input {
    font-weight: 700 !important;
    color: var(--primary-dark) !important;
    text-align: center !important;
    font-variant-numeric: tabular-nums !important;
    background: transparent !important;
    font-size: 0.875rem !important;
  }

  /* Slider styling */
  [data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: var(--primary) !important;
    border: 3px solid #FFFFFF !important;
    box-shadow: 0 1px 5px rgba(45, 58, 22, 0.25) !important;
    width: 18px !important;
    height: 18px !important;
  }

  [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div {
    background-color: rgba(91, 110, 44, 0.16) !important;
    height: 6px !important;
    border-radius: 999px !important;
  }

  [data-testid="stSlider"] [data-baseweb="slider"] > div > div > div > div {
    background-color: var(--primary) !important;
    height: 6px !important;
    border-radius: 999px !important;
  }

  [data-testid="stSliderTickBar"] {
    display: none !important;
  }

  /* Toggle Switch Items */
  [class*="st-key-tog_"] {
    background: var(--bg-main) !important;
    border: 1px solid var(--border-card) !important;
    border-radius: var(--radius-md) !important;
    padding: 10px 14px !important;
  }

  [class*="st-key-tog_"]:hover {
    border-color: var(--border-strong) !important;
  }

  [data-testid="stCheckbox"] label {
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    flex-direction: row-reverse !important;
    margin: 0 !important;
    cursor: pointer !important;
  }

  [data-testid="stCheckbox"] label p {
    font-size: 0.85rem !important;
    font-weight: 600 !important;
    color: var(--text-main) !important;
    margin: 0 !important;
  }

  [data-testid="stCheckbox"] label > div:first-child {
    margin-right: 0 !important;
  }

  /* Checked toggle color */
  [data-testid="stCheckbox"] input:checked + div {
    background-color: var(--primary) !important;
  }

  /* Segmented Radio Cards (Furnishing Status) */
  .st-key-furnish_group [role="radiogroup"] {
    display: grid !important;
    grid-template-columns: repeat(3, 1fr) !important;
    gap: 10px !important;
    width: 100% !important;
  }

  .st-key-furnish_group [role="radiogroup"] label {
    background: var(--bg-main) !important;
    border: 1.5px solid var(--border-card) !important;
    border-radius: var(--radius-md) !important;
    padding: 12px 10px !important;
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    cursor: pointer !important;
    transition: all var(--transition) !important;
    margin: 0 !important;
  }

  .st-key-furnish_group [role="radiogroup"] label > div:first-child {
    display: none !important;
  }

  .st-key-furnish_group [role="radiogroup"] label p {
    white-space: pre-line !important;
    text-align: center !important;
    font-size: 0.82rem !important;
    line-height: 1.35 !important;
    font-weight: 600 !important;
    color: var(--text-main) !important;
    margin: 0 !important;
  }

  .st-key-furnish_group [role="radiogroup"] label:has(input:checked) {
    background: var(--primary-soft) !important;
    border-color: var(--primary) !important;
  }

  .st-key-furnish_group [role="radiogroup"] label:has(input:checked) p {
    color: var(--primary-dark) !important;
    font-weight: 700 !important;
  }

  /* Action Buttons */
  .st-key-btn_predict_wrap button {
    background-color: var(--accent) !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: var(--radius-md) !important;
    padding: 13px 22px !important;
    font-size: 0.925rem !important;
    font-weight: 700 !important;
    box-shadow: 0 4px 14px rgba(255, 90, 34, 0.28) !important;
    transition: all var(--transition) !important;
    min-height: 48px !important;
  }

  .st-key-btn_predict_wrap button:hover {
    background-color: var(--accent-hover) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 18px rgba(255, 90, 34, 0.34) !important;
  }

  .st-key-btn_reset_wrap button {
    background-color: var(--bg-main) !important;
    color: var(--text-secondary) !important;
    border: 1px solid var(--border-card) !important;
    border-radius: var(--radius-md) !important;
    padding: 13px 22px !important;
    font-size: 0.925rem !important;
    font-weight: 700 !important;
    min-height: 48px !important;
    transition: all var(--transition) !important;
  }

  .st-key-btn_reset_wrap button:hover {
    background-color: var(--primary-soft) !important;
    color: var(--primary-dark) !important;
    border-color: var(--border-strong) !important;
  }

  /* Result Estimate Card */
  .estimate-card {
    background: linear-gradient(180deg, #FFFFFF 0%, #FAFBF9 100%);
    border: 1px solid var(--border-card);
    border-radius: var(--radius-lg);
    box-shadow: var(--shadow-sm);
    padding: 28px 22px;
    text-align: center;
    margin-bottom: 20px;
  }

  .estimate-prefix {
    font-size: 0.95rem;
    font-weight: 600;
    color: var(--primary-dark);
    margin: 0 0 6px 0;
  }

  .estimate-price {
    font-size: clamp(2rem, 3.5vw, 2.75rem);
    font-weight: 800;
    color: var(--accent);
    letter-spacing: -0.03em;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
    padding: 4px 0 8px 0;
    margin: 0;
  }

  .estimate-hint {
    font-size: 0.82rem;
    color: var(--text-muted);
    margin: 6px 0 0 0;
  }

  /* Footer */
  .site-footer {
    border-top: 1px solid var(--border-card);
    margin-top: 16px;
    padding: 24px 0 8px 0;
    color: var(--text-muted);
    font-size: 0.825rem;
  }

  .footer-inner {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    flex-wrap: wrap;
  }

  .footer-brand {
    font-weight: 700;
    color: var(--primary-dark);
  }

  @media (max-width: 640px) {
    .block-container {
      padding: 0 16px 32px 16px !important;
    }
    .site-header {
      margin: 0 -16px 20px -16px;
    }
    .st-key-furnish_group [role="radiogroup"] {
      grid-template-columns: 1fr !important;
    }
  }

  .estimate-converted {
    display: inline-block;
    margin-top: 4px;
    padding: 8px 18px;
    border-radius: var(--radius-pill);
    background: var(--primary-soft);
    border: 1px solid rgba(125, 141, 57, 0.2);
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--primary-dark);
    font-variant-numeric: tabular-nums;
  }
</style>
""",
    unsafe_allow_html=True,
)

# ==============================================================================
# 6. HEADER
# ==============================================================================
st.markdown(
    """
<header class="site-header">
  <div class="header-inner">
    <a href="#prediksi" class="brand">
      <div class="brand-icon" aria-hidden="true">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
          <path d="M3 10.5L12 3l9 7.5"></path>
          <path d="M5 9.5V20a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1V9.5"></path>
          <path d="M9.5 21v-6a1 1 0 0 1 1-1h3a1 1 0 0 1 1 1v6"></path>
        </svg>
      </div>
      <div>
        <div class="brand-title">HomiPredict — Prediksi Harga Rumah</div>
        <div class="brand-subtitle">Dasbor Estimasi Properti Minimalis &amp; Siap Model ML</div>
      </div>
    </a>
    <nav class="nav-links" aria-label="Navigasi utama">
      <a href="#prediksi">Prediksi</a>
    </nav>
  </div>
</header>
<div id="prediksi"></div>
""",
    unsafe_allow_html=True,
)

# ==============================================================================
# 7. KARTU FORM INPUT FITUR RUMAH
# ==============================================================================
with st.container(key="form_card"):
    st.markdown(
        """
        <div class="section-header">
          <h1 class="section-title">Spesifikasi Fitur Rumah</h1>
          <p class="section-desc">Sesuaikan ukuran, fasilitas, dan status furnitur lalu klik tombol prediksi untuk menghitung estimasi nilai properti.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Baris Sampel Input Prediksi
    with st.container(key="presets_bar"):
        p_cols = st.columns([1.9, 1.3, 1.5, 1.7, 1.0], gap="small")
        with p_cols[0]:
            st.markdown(
                """
                <div class="sample-presets-label">
                  <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                    <polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"></polygon>
                  </svg>
                  Sampel Input Prediksi:
                </div>
                """,
                unsafe_allow_html=True,
            )
        with p_cols[1]:
            st.button(
                "Sampel 1 (Furnished)",
                key="preset_0",
                use_container_width=True,
                type="primary" if st.session_state.get("active_preset") == 0 else "secondary",
                on_click=on_sample_click,
                args=(0, "Sampel 1 dimuat ke form."),
            )
        with p_cols[2]:
            st.button(
                "Sampel 2 (Semi-Furnished)",
                key="preset_2",
                use_container_width=True,
                type="primary" if st.session_state.get("active_preset") == 2 else "secondary",
                on_click=on_sample_click,
                args=(2, "Sampel 2 dimuat ke form."),
            )
        with p_cols[3]:
            st.button(
                "Sampel 3 (Unfurnished Luas)",
                key="preset_7",
                use_container_width=True,
                type="primary" if st.session_state.get("active_preset") == 7 else "secondary",
                on_click=on_sample_click,
                args=(7, "Sampel 3 dimuat ke form."),
            )
        with p_cols[4]:
            st.button(
                "Acak Sampel",
                key="preset_random",
                use_container_width=True,
                type="primary" if st.session_state.get("active_preset") == "random" else "secondary",
                on_click=on_random_click,
            )

    # --- Bagian: Ukuran & Ruangan ---
    st.markdown('<div class="group-label">Ukuran &amp; Ruangan</div>', unsafe_allow_html=True)

    with st.container(key="ctrl_area"):
        h_left, h_right = st.columns([3, 1.1])
        with h_left:
            st.markdown('<div class="control-label-text">Luas Tanah / Bangunan (sq ft)</div>', unsafe_allow_html=True)
        with h_right:
            st.number_input(
                "Luas",
                min_value=1500,
                max_value=18000,
                step=20,
                key="area_num",
                label_visibility="collapsed",
                on_change=sync_from_num,
                args=("area",),
            )
        st.slider(
            "Slider luas",
            min_value=1500,
            max_value=18000,
            step=20,
            key="area_slider",
            label_visibility="collapsed",
            on_change=sync_from_slider,
            args=("area",),
        )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(key="ctrl_bedrooms"):
            hl, hr = st.columns([2.6, 1])
            with hl:
                st.markdown('<div class="control-label-text">Kamar Tidur</div>', unsafe_allow_html=True)
            with hr:
                st.number_input(
                    "Bedrooms",
                    min_value=1,
                    max_value=6,
                    step=1,
                    key="bedrooms_num",
                    label_visibility="collapsed",
                    on_change=sync_from_num,
                    args=("bedrooms",),
                )
            st.slider(
                "Slider bedrooms",
                min_value=1,
                max_value=6,
                step=1,
                key="bedrooms_slider",
                label_visibility="collapsed",
                on_change=sync_from_slider,
                args=("bedrooms",),
            )

        with st.container(key="ctrl_stories"):
            hl, hr = st.columns([2.6, 1])
            with hl:
                st.markdown('<div class="control-label-text">Jumlah Lantai</div>', unsafe_allow_html=True)
            with hr:
                st.number_input(
                    "Stories",
                    min_value=1,
                    max_value=4,
                    step=1,
                    key="stories_num",
                    label_visibility="collapsed",
                    on_change=sync_from_num,
                    args=("stories",),
                )
            st.slider(
                "Slider stories",
                min_value=1,
                max_value=4,
                step=1,
                key="stories_slider",
                label_visibility="collapsed",
                on_change=sync_from_slider,
                args=("stories",),
            )

    with c2:
        with st.container(key="ctrl_bathrooms"):
            hl, hr = st.columns([2.6, 1])
            with hl:
                st.markdown('<div class="control-label-text">Kamar Mandi</div>', unsafe_allow_html=True)
            with hr:
                st.number_input(
                    "Bathrooms",
                    min_value=1,
                    max_value=4,
                    step=1,
                    key="bathrooms_num",
                    label_visibility="collapsed",
                    on_change=sync_from_num,
                    args=("bathrooms",),
                )
            st.slider(
                "Slider bathrooms",
                min_value=1,
                max_value=4,
                step=1,
                key="bathrooms_slider",
                label_visibility="collapsed",
                on_change=sync_from_slider,
                args=("bathrooms",),
            )

        with st.container(key="ctrl_parking"):
            hl, hr = st.columns([2.6, 1])
            with hl:
                st.markdown('<div class="control-label-text">Kapasitas Parkir</div>', unsafe_allow_html=True)
            with hr:
                st.number_input(
                    "Parking",
                    min_value=0,
                    max_value=4,
                    step=1,
                    key="parking_num",
                    label_visibility="collapsed",
                    on_change=sync_from_num,
                    args=("parking",),
                )
            st.slider(
                "Slider parking",
                min_value=0,
                max_value=4,
                step=1,
                key="parking_slider",
                label_visibility="collapsed",
                on_change=sync_from_slider,
                args=("parking",),
            )

    # --- Bagian: Fasilitas & Lokasi ---
    st.markdown('<div class="group-label">Fasilitas &amp; Lokasi</div>', unsafe_allow_html=True)

    t1, t2 = st.columns(2, gap="small")
    with t1:
        with st.container(key="tog_mainroad"):
            st.toggle("Akses Jalan Utama", key="mainroad_val", on_change=on_input_change)
        with st.container(key="tog_basement"):
            st.toggle("Ruang Bawah Tanah", key="basement_val", on_change=on_input_change)
        with st.container(key="tog_ac"):
            st.toggle("Pendingin Ruangan (AC)", key="airconditioning_val", on_change=on_input_change)

    with t2:
        with st.container(key="tog_guestroom"):
            st.toggle("Kamar Tamu", key="guestroom_val", on_change=on_input_change)
        with st.container(key="tog_hotwater"):
            st.toggle("Pemanas Air", key="hotwaterheating_val", on_change=on_input_change)
        with st.container(key="tog_prefarea"):
            st.toggle("Area Strategis / Favorit", key="prefarea_val", on_change=on_input_change)

    # --- Bagian: Status Furnitur ---
    st.markdown('<div class="group-label">Status Furnitur</div>', unsafe_allow_html=True)

    with st.container(key="furnish_group"):
        st.radio(
            "Status Furnitur",
            options=["furnished", "semi-furnished", "unfurnished"],
            format_func=lambda x: FURNISHING_LABELS[x],
            horizontal=True,
            key="furnishing_val",
            label_visibility="collapsed",
            on_change=on_input_change,
        )

    st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)

    # --- Tombol Aksi ---
    b1, b2 = st.columns([4.2, 1.1], gap="small")
    with b1:
        with st.container(key="btn_predict_wrap"):
            predict_clicked = st.button("✦  Prediksi Harga Rumah", use_container_width=True)
    with b2:
        with st.container(key="btn_reset_wrap"):
            st.button("Reset Form", use_container_width=True, on_click=on_reset_click)

# ==============================================================================
# 8. EKSEKUSI PREDIKSI HANYA SAAT TOMBOL DIKLIK
# ==============================================================================
if predict_clicked:
    try:
        user_input = collect_input_dict()
        result_price = predict_house_price(user_input)
        st.session_state["predicted_price"] = result_price
        st.session_state["is_predicted"] = True
    except Exception as e:
        st.error(f"Terjadi kesalahan saat memproses prediksi: {e}")

# ==============================================================================
# 9. KARTU HASIL ESTIMASI PREDIKSI
# ==============================================================================
rate_label = format_rupiah(USD_TO_IDR)

if st.session_state.get("predicted_price") is not None and st.session_state.get("is_predicted"):
    price_usd = st.session_state["predicted_price"]
    display_usd = format_usd(price_usd)
    display_idr = format_rupiah(price_usd * USD_TO_IDR)
    converted_html = (
        f'<div class="estimate-converted">≈ {display_idr}</div>'
        f'<p class="estimate-rate-note">Asumsi kurs: $1 = {rate_label}</p>'
    )
    hint_html = ""
elif st.session_state.get("predicted_price") is not None and not st.session_state.get("is_predicted"):
    price_usd = st.session_state["predicted_price"]
    display_usd = format_usd(price_usd)
    display_idr = format_rupiah(price_usd * USD_TO_IDR)
    converted_html = (
        f'<div class="estimate-converted">≈ {display_idr}</div>'
        f'<p class="estimate-rate-note">Asumsi kurs: $1 = {rate_label}</p>'
    )
    hint_html = '<p class="estimate-hint">Input telah berubah. Klik tombol <strong>Prediksi Harga Rumah</strong> untuk memperbarui hasil.</p>'
else:
    display_usd = "$ —"
    converted_html = '<div class="estimate-converted">≈ Rp —</div>'
    hint_html = '<p class="estimate-hint">Silakan atur spesifikasi rumah lalu klik tombol <strong>Prediksi Harga Rumah</strong>.</p>'

st.markdown(
    f"""
<article class="estimate-card">
  <p class="estimate-prefix">Prediksi Harga Rumahnya Sebesar</p>
  <div class="estimate-price">{display_usd}</div>
  {converted_html}
  {hint_html}
</article>
""",
    unsafe_allow_html=True,
)

# ==============================================================================
# 10. FOOTER
# ==============================================================================
st.markdown(
    """
<footer class="site-footer">
  <div class="footer-inner">
    <div><span class="footer-brand">HomiPredict</span> — Dasbor Prediksi Harga Rumah Minimalis</div>
    <div>Streamlit · Scikit-learn · Ridge Regression</div>
  </div>
</footer>
""",
    unsafe_allow_html=True,
)
