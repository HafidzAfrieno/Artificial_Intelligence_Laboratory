# Heart Disease Risk Classification

Sistem klasifikasi risiko penyakit jantung *end-to-end* yang menggabungkan *pipeline* Machine Learning modular dengan aplikasi web berbasis **FastAPI** (*backend*) dan **React.js** (*frontend*).

## Struktur Direktori
```text
01_Heart_Disease_Risk_Classification/
├── app/
│   ├── backend/        # REST API menggunakan FastAPI
│   └── frontend/       # Antarmuka pengguna menggunakan React.js (Vite)
├── dataset/
│   ├── raw/            # Dataset mentah
│   └── processed/      # Dataset hasil preprocessing dan split
├── model/
│   ├── artifacts/      # Model terlatih (.joblib) & metrik evaluasi
│   ├── notebooks/      # Eksplorasi interaktif (Jupyter Notebook)
│   └── src/            # Modul Python terstruktur untuk pipeline ML
├── .env.example        # Template environment variables
├── .gitignore          # Daftar file/folder yang diabaikan Git
├── docker-compose.yml  # Orkestrasi container FastAPI & React.js
└── requirements.txt    # Dependensi Python proyek
```
## Source Dataset
Src : https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset

## Model Implementation
App : https://01-heart-disease-risk-classification.streamlit.app