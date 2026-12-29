
# Used Car Price Regression

Sistem Machine Learning **Regression**
yang menggabungkan *pipeline* Machine Learning modular
dengan aplikasi web interaktif berbasis **Streamlit**.

## Struktur Direktori

```text
05_Used_Car_Price_Regression/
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
Src : https://www.kaggle.com/datasets/taeefnajib/used-car-price-prediction-dataset

## Model Implementation
App : https://05-used-car-price-regression.streamlit.app