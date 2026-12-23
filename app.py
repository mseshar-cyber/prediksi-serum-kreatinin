
import streamlit as st
import pandas as pd
import joblib
import os

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Serum Kreatinin",
    page_icon="🩺",
    layout="wide"
)

# Judul aplikasi
st.title("Aplikasi Prediksi Serum Kreatinin")
st.write(
    "Aplikasi ini digunakan untuk memprediksi kadar serum kreatinin "
    "berdasarkan beberapa data kondisi pasien."
)

# Memuat model
@st.cache_resource
def load_model():
    return joblib.load("model_regresi.pkl")

try:
    model = load_model()
    st.success("Model berhasil dimuat!")
except FileNotFoundError:
    st.error("File model_regresi.pkl tidak ditemukan.")
    st.stop()
except Exception as e:
    st.error(f"Gagal memuat model: {e}")
    st.stop()

# Informasi model
with st.expander("Informasi Model"):
    st.write("Algoritma: Multiple Linear Regression")
    st.write("Jumlah fitur: 13")
    st.write("Data latih: 9.967")
    st.write("Data uji: 2.492")
    st.write("R² Score: 0.2262")

# Form input data pasien
st.subheader("Masukkan Data Pasien")

col1, col2 = st.columns(2)

with col1:
    systolic_bp = st.number_input(
        "Systolic Blood Pressure (mmHg)",
        min_value=0.0,
        value=120.0
    )

    diastolic_bp = st.number_input(
        "Diastolic Blood Pressure (mmHg)",
        min_value=0.0,
        value=80.0
    )

    heart_rate = st.number_input(
        "Heart Rate (bpm)",
        min_value=0.0,
        value=80.0
    )

    respiratory_rate = st.number_input(
        "Respiratory Rate (bpm)",
        min_value=0.0,
        value=18.0
    )

    temperature = st.number_input(
        "Temperature (Celsius)",
        min_value=0.0,
        value=37.0
    )

    spo2 = st.number_input(
        "SpO2 (%)",
        min_value=0.0,
        max_value=100.0,
        value=98.0
    )

    blood_glucose = st.number_input(
        "Blood Glucose (mg/dL)",
        min_value=0.0,
        value=100.0
    )

with col2:
    hemoglobin = st.number_input(
        "Hemoglobin (g/dL)",
        min_value=0.0,
        value=14.0
    )

    white_blood_cell = st.number_input(
        "White Blood Cell Count",
        min_value=0.0,
        value=7000.0
    )

    hospital_infection = st.selectbox(
        "Hospital Acquired Infection",
        options=[0, 1],
        format_func=lambda x: "Tidak" if x == 0 else "Ya"
    )

    disease_category = st.selectbox(
        "Disease Category",
        options=["Cardiovascular", "Respiratory", "Renal",
                 "Neurological", "Infectious", "Other"]
    )

    disease_severity = st.selectbox(
        "Disease Severity",
        options=["Mild", "Moderate", "Severe"]
    )

    procedure_complexity = st.selectbox(
        "Procedure Complexity",
        options=["Low", "Medium", "High"]
    )

# Tombol prediksi
if st.button("Prediksi Serum Kreatinin"):
    try:
        input_data = pd.DataFrame([{
            "systolic_bp_mmhg": systolic_bp,
            "diastolic_bp_mmhg": diastolic_bp,
            "heart_rate_bpm": heart_rate,
            "respiratory_rate_bpm": respiratory_rate,
            "temperature_celsius": temperature,
            "spo2_percent": spo2,
            "blood_glucose_mg_dl": blood_glucose,
            "hemoglobin_g_dl": hemoglobin,
            "white_blood_cell_count": white_blood_cell,
            "hospital_acquired_infection": hospital_infection,
            "disease_category": disease_category,
            "disease_severity": disease_severity,
            "procedure_complexity": procedure_complexity
        }])

        prediction = model.predict(input_data)[0]

        st.subheader("Hasil Prediksi")
        st.metric(
            label="Prediksi Serum Kreatinin",
            value=f"{prediction:.3f} mg/dL"
        )

        st.info(
            "Hasil ini merupakan estimasi dari model machine learning, "
            "bukan diagnosis medis."
        )

    except Exception as e:
        st.error(f"Terjadi kesalahan saat melakukan prediksi: {e}")
