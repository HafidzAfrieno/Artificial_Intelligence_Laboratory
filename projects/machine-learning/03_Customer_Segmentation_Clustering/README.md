
# Customer Segmentation Clustering

Sistem Machine Learning **Clustering**
yang menggabungkan *pipeline* Machine Learning modular
dengan aplikasi web interaktif berbasis **Streamlit**.

## Struktur Direktori

```text
03_Customer_Segmentation_Clustering/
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
Src : https://www.kaggle.com/datasets/abdallahwagih/mall-customers-segmentation

## Model Implementation
App : https://03-customer-segmentation-clustering.streamlit.app