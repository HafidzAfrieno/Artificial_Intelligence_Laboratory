import { useState } from "react";
import "./App.css";

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || "http://localhost:8000/api/v1";

const INITIAL_FORM = {
  age: 54,
  sex: 1,
  cp: 0,
  trestbps: 130,
  chol: 246,
  fbs: 0,
  restecg: 1,
  thalach: 150,
  exang: 0,
  oldpeak: 1.2,
  slope: 1,
  ca: 0,
  thal: 2,
};

export default function App() {
  const [formData, setFormData] = useState(INITIAL_FORM);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");

  const handleChange = (e) => {
    const { name, value } = e.target;
    setFormData((prev) => ({
      ...prev,
      [name]: name === "oldpeak" ? parseFloat(value) : parseInt(value, 10),
    }));
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setLoading(true);
    setError("");
    setResult(null);

    try {
      const response = await fetch(`${API_BASE_URL}/predict`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(formData),
      });

      if (!response.ok) {
        const errData = await response.json();
        throw new Error(errData.detail || "Gagal memproses prediksi");
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="container">
      <header className="header">
        <h1>Heart Disease Risk Classification</h1>
        <p>Masukkan parameter klinis pasien untuk memprediksi tingkat risiko penyakit jantung.</p>
      </header>

      <main className="main-grid">
        <form className="card form-card" onSubmit={handleSubmit}>
          <h2>Data Klinis Pasien</h2>

          <div className="form-grid">
            <div className="form-group">
              <label>Usia (Tahun)</label>
              <input type="number" name="age" value={formData.age} onChange={handleChange} min="1" max="120" required />
            </div>

            <div className="form-group">
              <label>Jenis Kelamin</label>
              <select name="sex" value={formData.sex} onChange={handleChange}>
                <option value={1}>Pria (1)</option>
                <option value={0}>Wanita (0)</option>
              </select>
            </div>

            <div className="form-group">
              <label>Tipe Nyeri Dada (cp)</label>
              <select name="cp" value={formData.cp} onChange={handleChange}>
                <option value={0}>Typical Angina (0)</option>
                <option value={1}>Atypical Angina (1)</option>
                <option value={2}>Non-anginal Pain (2)</option>
                <option value={3}>Asymptomatic (3)</option>
              </select>
            </div>

            <div className="form-group">
              <label>Tekanan Darah (trestbps)</label>
              <input type="number" name="trestbps" value={formData.trestbps} onChange={handleChange} min="50" max="250" required />
            </div>

            <div className="form-group">
              <label>Kolesterol (chol)</label>
              <input type="number" name="chol" value={formData.chol} onChange={handleChange} min="50" max="600" required />
            </div>

            <div className="form-group">
              <label>Gula Darah Puasa &gt; 120 (fbs)</label>
              <select name="fbs" value={formData.fbs} onChange={handleChange}>
                <option value={0}>Tidak (0)</option>
                <option value={1}>Ya (1)</option>
              </select>
            </div>

            <div className="form-group">
              <label>Hasil ECG Istirahat (restecg)</label>
              <select name="restecg" value={formData.restecg} onChange={handleChange}>
                <option value={0}>Normal (0)</option>
                <option value={1}>Kelainan Gelombang ST-T (1)</option>
                <option value={2}>Hipertrofi Ventrikel Kiri (2)</option>
              </select>
            </div>

            <div className="form-group">
              <label>Detak Jantung Maks (thalach)</label>
              <input type="number" name="thalach" value={formData.thalach} onChange={handleChange} min="50" max="250" required />
            </div>

            <div className="form-group">
              <label>Angina Olahraga (exang)</label>
              <select name="exang" value={formData.exang} onChange={handleChange}>
                <option value={0}>Tidak (0)</option>
                <option value={1}>Ya (1)</option>
              </select>
            </div>

            <div className="form-group">
              <label>Depresi ST (oldpeak)</label>
              <input type="number" step="0.1" name="oldpeak" value={formData.oldpeak} onChange={handleChange} min="0" max="10" required />
            </div>

            <div className="form-group">
              <label>Kemiringan ST (slope)</label>
              <select name="slope" value={formData.slope} onChange={handleChange}>
                <option value={0}>Upsloping (0)</option>
                <option value={1}>Flat (1)</option>
                <option value={2}>Downsloping (2)</option>
              </select>
            </div>

            <div className="form-group">
              <label>Jumlah Pembuluh Utama (ca)</label>
              <select name="ca" value={formData.ca} onChange={handleChange}>
                <option value={0}>0</option>
                <option value={1}>1</option>
                <option value={2}>2</option>
                <option value={3}>3</option>
                <option value={4}>4</option>
              </select>
            </div>

            <div className="form-group">
              <label>Thalassemia (thal)</label>
              <select name="thal" value={formData.thal} onChange={handleChange}>
                <option value={0}>Normal (0)</option>
                <option value={1}>Fixed Defect (1)</option>
                <option value={2}>Reversible Defect (2)</option>
                <option value={3}>Lainnya (3)</option>
              </select>
            </div>
          </div>

          <button type="submit" className="btn-submit" disabled={loading}>
            {loading ? "Memproses..." : "Analisis Risiko"}
          </button>
        </form>

        <aside className="card result-card">
          <h2>Hasil Prediksi</h2>

          {error && <div className="alert error">{error}</div>}

          {!result && !error && (
            <p className="placeholder-text">
              Isi formulir di samping dan klik <strong>Analisis Risiko</strong> untuk melihat hasil klasifikasi.
            </p>
          )}

          {result && (
            <div className="result-box">
              <span className={`badge ${result.prediction === 1 ? "high" : "low"}`}>
                {result.risk_label}
              </span>
              <div className="probability">
                <span>Probabilitas Risiko</span>
                <strong>{result.probability}%</strong>
              </div>
              {result.is_mock_model && (
                <p className="mock-note">
                  *Mode simulasi aktif karena file model <code>.joblib</code> belum ditemukan di <code>model/artifacts/</code>.
                </p>
              )}
            </div>
          )}
        </aside>
      </main>
    </div>
  );
}