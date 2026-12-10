from pathlib import Path
import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from huggingface_hub import hf_hub_download
from pydantic import BaseModel

app = FastAPI(title="Cardiology Risk Screening API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

HF_REPO_ID = "HafidzAfrieno/HeartDiseaseRisk_Classification"
HF_FILENAME = "final_rf_heart_disease.pkl"

MODEL_PATH = hf_hub_download(
    repo_id=HF_REPO_ID,
    filename=HF_FILENAME,
    cache_dir="/tmp"
)
model = joblib.load(MODEL_PATH)

class PatientData(BaseModel):
    Age: int
    Sex: str
    ChestPainType: str
    RestingBP: int
    Cholesterol: int
    FastingBS: int
    RestingECG: str
    MaxHR: int
    ExerciseAngina: str
    Oldpeak: float
    ST_Slope: str


@app.post("/api/predict")
def predict_risk(data: PatientData):
    df = pd.DataFrame([data.model_dump()])
    prediksi = int(model.predict(df)[0])
    proba = model.predict_proba(df)[0]

    return {
        "prediction": prediksi,
        "label": "Presence (Terindikasi Risiko)" if prediksi == 1 else "Absence (Normal)",
        "probability_absence": round(float(proba[0]) * 100, 2),
        "probability_presence": round(float(proba[1]) * 100, 2),
    }

FRONTEND_DIR = Path("app/frontend")
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")