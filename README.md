# Artificial Intelligence Laboratory

Repositori terpusat (*monorepo*) untuk pengembangan, eksperimen, dan *deployment* proyek **Machine Learning**, **Deep Learning**, dan **Large Language Models (LLM)** secara *end-to-end*—mulai dari eksplorasi data, pelatihan model modular, hingga integrasi aplikasi web berbasis **FastAPI** dan **React.js**.

---

## Struktur Repositori

```text
Artificial_Intelligence_Laboratory/
├── projects/
│   ├── deep-learning/                              # Proyek arsitektur neural network & computer vision
│   ├── large-language-model/                       # Proyek NLP, RAG, dan AI Agents
│   └── machine-learning/                           # Proyek regression,klasifikasi, & clusstering
│       
├── templates/
│   └── index.py                                    # Script generator struktur proyek baru
└── README.md
```

---

## Daftar Proyek

### 1. Machine Learning (`projects/machine-learning/`)
| No | Proyek | Deskripsi | Tech Stack |
| :--- | :--- | :--- | :--- |
| `01` | **Heart Disease Risk Classification** | Prediksi risiko penyakit jantung dengan pipeline ML modular, REST API, dan antarmuka web. | Scikit-Learn, XGBoost, FastAPI, React.js, Docker |
| `02` | **Diabetes Risk Classification** | Klasifikasi risiko diabetes berbasis parameter klinis pasien. | Python, Scikit-Learn, Pandas |

### 2. Deep Learning (`projects/deep-learning/`)
*Dalam tahap pengembangan — mencakup eksperimen jaringan saraf tiruan, klasifikasi citra, dan pemodelan data sekuensial.*

### 3. Large Language Models (`projects/large-language-model/`)
*Dalam tahap pengembangan — mencakup eksperimen pemrosesan bahasa alami, Retrieval-Augmented Generation (RAG), dan orkestrasi LLM.*

---

## Cara Menggunakan

1. **Clone repositori:**
   ```bash
   git clone [https://github.com/HafidzAfrieno/Artificial_Intelligence_Laboratory.git](https://github.com/HafidzAfrieno/Artificial_Intelligence_Laboratory.git)
   cd Artificial_Intelligence_Laboratory
   ```

2. **Masuk ke direktori proyek yang ingin dijalankan:**
   ```bash
   cd projects/machine-learning/01_Heart_Disease_Risk_Classification
   ```

3. **Ikuti panduan pada `README.md` di masing-masing folder proyek** untuk instalasi dependensi, pelatihan model, maupun menjalankan layanan melalui Docker Compose.

---

## Author

**Hafidz Akmal Afrieno**  
- GitHub: [@HafidzAfrieno](https://github.com/HafidzAfrieno)