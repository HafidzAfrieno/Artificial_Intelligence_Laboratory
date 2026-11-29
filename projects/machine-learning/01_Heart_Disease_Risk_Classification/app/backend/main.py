import os
from pathlib import Path
import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Load environment variables dari root project
ROOT_DIR = Path(__file__).resolve().parents[2]
load_dotenv(ROOT_DIR / ".env")

app = FastAPI(
    title=os.getenv("APP_NAME", "Heart Disease Risk Classification API"),
    version="1.0.0",
)

# Konfigurasi CORS agar React.js bisa mengakses API
origins = os.getenv("CORS_ORIGINS", "http://localhost:5173").split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[origin.strip() for origin in origins],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Path model & preprocessor
MODEL_PATH = ROOT_DIR / os.getenv(
    "MODEL_ARTIFACT_PATH", "model/artifacts/heart_disease_model.joblib"
)
PREPROCESSOR_PATH = ROOT_DIR / os.getenv(
    "PREPROCESSOR_ARTIFACT_PATH", "model/artifacts/preprocessor.joblib"
)


# Schema input 13 fitur standar dataset Heart Disease
class PatientInput(BaseModel):
    age: int = Field(..., ge=1, le=120, example=54)
    sex: int = Field(..., ge=0, le=1, description="1 = Pria, 0 = Wanita", example=1)
    cp: int = Field(..., ge=0, le=3, description="Tipe nyeri dada (0-3)", example=0)
    trestbps: int = Field(..., ge=50, le=250, description="Tekanan darah istirahat (mm Hg)", example=130)
    chol: int = Field(..., ge=50, le=600, description="Kolesterol serum (mg/dl)", example=246)
    fbs: int = Field(..., ge=0, le=1, description="Gula darah puasa > 120 mg/dl (1 = Ya, 0 = Tidak)", example=0)
    restecg: int = Field(..., ge=0, le=2, description="Hasil elektrokardiografi istirahat (0-2)", example=1)
    thalach: int = Field(..., ge=50, le=250, description="Detak jantung maksimum", example=150)
    exang: int = Field(..., ge=0, le=1, description="Angina akibat olahraga (1 = Ya, 0 = Tidak)", example=0)
    oldpeak: float = Field(..., ge=0.0, le=10.0, description="Depresi ST akibat olahraga", example=1.2)
    slope: int = Field(..., ge=0, le=2, description="Kemiringan segmen ST puncak (0-2)", example=1)
    ca: int = Field(..., ge=0, le=4, description="Jumlah pembuluh darah utama (0-4)", example=0)
    thal: int = Field(..., ge=0, le=3, description="Thalassemia (0-3)", example=2)


class PredictionResponse(BaseModel):
    prediction: int
    risk_label: str
    probability: float
    is_mock_model: bool


@app.get("/")
def health_check():
    return {
        "status": "online",
        "model_loaded": MODEL_PATH.exists(),
    }


@app.post("/api/v1/predict", response_model=PredictionResponse)
def predict_heart_disease(data: PatientInput):
    try:
        input_df = pd.DataFrame([data.model_dump()])

        # Gunakan model asli jika file .joblib sudah tersedia
        if MODEL_PATH.exists():
            model = joblib.load(MODEL_PATH)
            if PREPROCESSOR_PATH.exists():
                preprocessor = joblib.load(PREPROCESSOR_PATH)
                features = preprocessor.transform(input_df)
            else:
                features = input_df

            prob = float(model.predict_proba(features)[0][1])
            pred = int(prob >= 0.5)
            is_mock = False
        else:
            # Simulasi sementara sebelum pipeline training dijalankan
            score = (data.age * 0.005) + (data.oldpeak * 0.12) + (data.ca * 0.15)
            prob = round(min(max(score, 0.05), 0.95), 4)
            pred = int(prob >= 0.5)
            is_mock = True

        return PredictionResponse(
            prediction=pred,
            risk_label="High Risk" if pred == 1 else "Low Risk",
            probability=round(prob * 100, 2),
            is_mock_model=is_mock,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")