from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

# Inisialisasi Aplikasi FastAPI
app = FastAPI(title="API Pengecekan Kualitas Air Bioflok")

# Load Model Machine Learning
try:
    model_bundle = joblib.load("bioflok_model.joblib")
    model = model_bundle["model"]
    feature_names = model_bundle["feature_names"]
    target_names = model_bundle["target_names"]
except Exception as e:
    print(f"Error loading model: {e}")

# Format Data Input dari Laravel
class DataAirInput(BaseModel):
    Suhu: float
    TDS: float
    pH: float
    Sisa_Pakan: float
    Status_Air_Num: float

# Route Bawaan (Tes Koneksi)
@app.get("/")
def home():
    return {"message": "API Smart Fishing Bioflok Berjalan Lancar!"}

# Route Utama untuk Prediksi AI
@app.post("/predict")
def predict_kualitas(data: DataAirInput):
    # Menyusun data sesuai format yang dibutuhkan model
    input_data = np.array([[
        data.Suhu,
        data.TDS,
        data.pH,
        data.Sisa_Pakan,
        data.Status_Air_Num
    ]])

    # Melakukan Prediksi
    prediction_id = int(model.predict(input_data)[0])
    prediction_label = target_names[prediction_id] 
    
    # Menghitung Tingkat Kepercayaan AI (Akurasi)
    probabilities = model.predict_proba(input_data)[0]
    confidence = float(np.max(probabilities))

    # --- LOGIKA REKOMENDASI SMART FISHING ---
    pesan_rekomendasi = "Kondisi air optimal. Lanjutkan perawatan dan pemberian pakan sesuai jadwal."
    
    if "Bahaya" in prediction_label or "Mematikan" in prediction_label:
        pesan_rekomendasi = "PERINGATAN: Parameter air sangat buruk! Segera kuras air 30% dan hentikan pakan sementara."
    elif "Rendah" in prediction_label:
        pesan_rekomendasi = "Tindakan Diperlukan: Kualitas air (pH/Suhu) di bawah standar. Lakukan penyesuaian segera!"
    elif "Waspada" in prediction_label:
        pesan_rekomendasi = "Perhatian: Kualitas air menurun. Pantau ketat dan kurangi pakan harian."

    # --- FORMAT PENGEMBALIAN KE LARAVEL ---
    return {
        "status_code": 200,
        "status": prediction_label, 
        "rekomendasi": pesan_rekomendasi,
        "akurasi_model": round(confidence * 100, 2)
    }