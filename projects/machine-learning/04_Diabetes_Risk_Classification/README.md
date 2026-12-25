
# Diabetes Risk Classification

Sistem Machine Learning **Classification**
yang menggabungkan *pipeline* Machine Learning modular
dengan aplikasi web interaktif berbasis **Streamlit**.

## Struktur Direktori

```text
04_Diabetes_Risk_Classification/
├── app/
│   ├── app.py            # Aplikasi web menggunakan Streamlit
│   └── requirements.txt  # Dependensi aplikasi Streamlit
├── dataset/
│   ├── raw/              # Dataset mentah
│   └── processed/        # Dataset preprocessing dan split
├── model/
│   ├── artifacts/        # Model terlatih dan metrik evaluasi
│   ├── notebooks/        # Eksplorasi Jupyter Notebook
│   └── src/              # Modul Python pipeline ML
├── .env.example
├── .gitignore
└── requirements.txt
```
## Source Dataset
Src : https://www.kaggle.com/datasets/iammustafatz/diabetes-prediction-dataset

## Model Implementation
App : https://04-diabetes-risk-classification.streamlit.app