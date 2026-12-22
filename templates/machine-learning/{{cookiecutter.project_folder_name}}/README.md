
# {{ cookiecutter.project_title }}

Sistem Machine Learning **{{ cookiecutter.project_type }}**
yang menggabungkan *pipeline* Machine Learning modular
dengan aplikasi web interaktif berbasis **Streamlit**.

## Struktur Direktori

```text
{{ cookiecutter.project_folder_name }}/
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
Src :.......

## Model Implementation
App :.......