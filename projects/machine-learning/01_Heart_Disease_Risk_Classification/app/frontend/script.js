const form = document.getElementById("patient-form");
const submitBtn = document.getElementById("submit-btn");
const emptyState = document.getElementById("empty-state");
const resultContent = document.getElementById("result-content");
const diagnosisBox = document.getElementById("diagnosis-box");
const diagnosisLabel = document.getElementById("diagnosis-label");

const probPresenceText = document.getElementById("prob-presence");
const probAbsenceText = document.getElementById("prob-absence");
const barPresence = document.getElementById("bar-presence");
const barAbsence = document.getElementById("bar-absence");

// Otomatis memakai domain server saat dijalankan lewat FastAPI/Hugging Face,
// atau fallback ke localhost:8000 jika index.html dibuka langsung via Live Server
const API_BASE = window.location.protocol === "file:" ? "http://127.0.0.1:8000" : "";

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  submitBtn.disabled = true;
  submitBtn.textContent = "Menganalisis Data...";

  const formData = new FormData(form);
  const payload = {
    Age: Number(formData.get("Age")),
    Sex: formData.get("Sex"),
    ChestPainType: formData.get("ChestPainType"),
    RestingBP: Number(formData.get("RestingBP")),
    Cholesterol: Number(formData.get("Cholesterol")),
    FastingBS: Number(formData.get("FastingBS")),
    RestingECG: formData.get("RestingECG"),
    MaxHR: Number(formData.get("MaxHR")),
    ExerciseAngina: formData.get("ExerciseAngina"),
    Oldpeak: Number(formData.get("Oldpeak")),
    ST_Slope: formData.get("ST_Slope"),
  };

  try {
    const response = await fetch(`${API_BASE}/api/predict`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      throw new Error("Gagal memproses prediksi pada server.");
    }

    const data = await response.json();

    // Tampilkan panel hasil
    emptyState.classList.add("hidden");
    resultContent.classList.remove("hidden");

    diagnosisLabel.textContent = data.label;
    diagnosisBox.className = `diagnosis-box ${data.prediction === 1 ? "risk" : "normal"}`;

    probPresenceText.textContent = `${data.probability_presence}%`;
    probAbsenceText.textContent = `${data.probability_absence}%`;

    barPresence.style.width = `${data.probability_presence}%`;
    barAbsence.style.width = `${data.probability_absence}%`;
  } catch (error) {
    alert(`Terjadi kesalahan: ${error.message}`);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Analisis Risiko Pasien";
  }
});