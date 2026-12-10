import os
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field

HF_REPO_ID = "HafidzAfrieno/HeartDiseaseRisk_Classification"
HF_FILENAME = "final_rf_heart_disease.pkl"

# Lokasi cache portabel (Windows/Linux). Bisa di-override lewat env HF_CACHE_DIR.
CACHE_DIR = os.getenv("HF_CACHE_DIR", tempfile.gettempdir())

# Path frontend dihitung dari lokasi file ini, bukan dari folder tempat uvicorn dijalankan.
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

state = {"model": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Model diunduh & dimuat sekali saat server start.
    model_path = hf_hub_download(
        repo_id=HF_REPO_ID,
        filename=HF_FILENAME,
        cache_dir=CACHE_DIR,
    )
    state["model"] = joblib.load(model_path)
    yield
    state["model"] = None


app = FastAPI(title="Cardiology Risk Screening API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PatientData(BaseModel):
    Age: int = Field(ge=1, le=120)
    Sex: Literal["M", "F"]
    ChestPainType: Literal["ATA", "NAP", "ASY", "TA"]
    RestingBP: int = Field(ge=0, le=300)
    Cholesterol: int = Field(ge=0, le=1000)
    FastingBS: Literal[0, 1]
    RestingECG: Literal["Normal", "ST", "LVH"]
    MaxHR: int = Field(ge=30, le=250)
    ExerciseAngina: Literal["N", "Y"]
    Oldpeak: float = Field(ge=-5, le=10)
    ST_Slope: Literal["Up", "Flat", "Down"]


@app.get("/api/health")
def health():
    return {"status": "ok", "model_loaded": state["model"] is not None}


@app.post("/api/predict")
def predict_risk(data: PatientData):
    model = state["model"]
    if model is None:
        raise HTTPException(status_code=503, detail="Model belum siap, coba lagi sebentar.")

    df = pd.DataFrame([data.model_dump()])

    # Samakan urutan kolom dengan yang dipakai saat training (jika tersedia).
    if hasattr(model, "feature_names_in_"):
        df = df[list(model.feature_names_in_)]

    prediksi = int(model.predict(df)[0])
    proba = model.predict_proba(df)[0]

    # Ambil probabilitas berdasarkan label kelas, bukan asumsi posisi indeks.
    classes = list(model.classes_)
    p_absence = float(proba[classes.index(0)])
    p_presence = float(proba[classes.index(1)])

    return {
        "prediction": prediksi,
        "label": "Presence (Terindikasi Risiko)" if prediksi == 1 else "Absence (Normal)",
        "probability_absence": round(p_absence * 100, 2),
        "probability_presence": round(p_presence * 100, 2),
    }


# Dipasang paling akhir agar tidak menimpa route /api/*.
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")