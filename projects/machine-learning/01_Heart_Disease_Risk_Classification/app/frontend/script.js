const form = document.getElementById("patient-form");
const submitBtn = document.getElementById("submit-btn");
const emptyState = document.getElementById("empty-state");
const errorBox = document.getElementById("error-box");
const resultContent = document.getElementById("result-content");
const diagnosisBox = document.getElementById("diagnosis-box");
const diagnosisLabel = document.getElementById("diagnosis-label");

const probPresenceText = document.getElementById("prob-presence");
const probAbsenceText = document.getElementById("prob-absence");
const barPresence = document.getElementById("bar-presence");
const barAbsence = document.getElementById("bar-absence");

const BTN_LABEL = "Analisis Risiko Pasien";

// Ubah respons error FastAPI (422 dll.) menjadi pesan yang mudah dibaca.
async function readError(response) {
  try {
    const body = await response.json();
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((d) => `${(d.loc || []).slice(1).join(".")}: ${d.msg}`)
        .join("; ");
    }
    if (typeof body.detail === "string") return body.detail;
  } catch (_) {
    /* body bukan JSON */
  }
  return "Gagal memproses prediksi pada server.";
}

function showError(message) {
  errorBox.textContent = `Terjadi kesalahan: ${message}`;
  errorBox.classList.remove("hidden");
  resultContent.classList.add("hidden");
  emptyState.classList.add("hidden");
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  submitBtn.disabled = true;
  submitBtn.textContent = "Menganalisis Data...";
  errorBox.classList.add("hidden");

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
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    if (!response.ok) {
      throw new Error(`HTTP ${response.status} - ${await readError(response)}`);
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
    showError(error.message);
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = BTN_LABEL;
  }
});