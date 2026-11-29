# Heart Disease Risk Classification

Sistem klasifikasi risiko penyakit jantung *end-to-end* yang menggabungkan *pipeline* Machine Learning modular dengan aplikasi web berbasis **FastAPI** (*backend*) dan **React.js** (*frontend*).

## Struktur Direktori

```text
01_Heart_Disease_Risk_Classification/
├── app/
│   ├── backend/          # REST API menggunakan FastAPI
│   └── frontend/         # Antarmuka pengguna menggunakan React.js (Vite)
├── dataset/
│   ├── raw/              # Dataset mentah
│   └── processed/        # Dataset hasil preprocessing dan split
├── model/
│   ├── artifacts/        # Model terlatih (.joblib) & metrik evaluasi
│   ├── notebooks/        # Eksplorasi interaktif (Jupyter Notebook)
│   └── src/              # Modul Python terstruktur untuk pipeline ML
├── tests/                # Unit test untuk pipeline ML dan FastAPI
├── .env.example          # Template environment variables
├── .gitignore            # Daftar file/folder yang diabaikan Git
├── docker-compose.yml    # Orkestrasi container FastAPI & React.js
└── requirements.txt      # Dependensi Python proyek