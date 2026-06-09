import streamlit as st
import pickle
import numpy as np

def load_model_and_scaler(filename):
    try:
        with open(filename, 'rb') as file:
            scaler, model = pickle.load(file)
            return scaler, model
    except Exception:
        return None, None

knn_scaler, knn_model = load_model_and_scaler('knn_model.pkl')
svm_scaler, svm_model = load_model_and_scaler('svm_model.pkl')
nn_scaler, nn_model = load_model_and_scaler('nn_model.pkl')
dt_scaler, dt_model = load_model_and_scaler('dt_model.pkl')

st.title("Klasifikasi Jenis Beras 🌾")
st.write("Aplikasi untuk memprediksi kelas beras menggunakan berbagai algoritma Machine Learning.")

pilihan_model = st.selectbox(
    "Pilih Algoritma Machine Learning:",
    ("K-Nearest Neighbors (KNN)", "Support Vector Machine (SVM)", "Neural Network (NN)", "Decision Tree (DT)")
)

area = st.number_input("Area", value=4537.0, step=100.0)
major = st.number_input("MajorAxisLength", value=92.22, step=1.0)
minor = st.number_input("MinorAxisLength", value=64.01, step=1.0)
eccentricity = st.number_input("Eccentricity", value=0.719, step=0.01)
convex_area = st.number_input("ConvexArea", value=4677.0, step=100.0)
equiv_diameter = st.number_input("EquivDiameter", value=76.00, step=1.0)
extent = st.number_input("Extent", value=0.657, step=0.01)
perimeter = st.number_input("Perimeter", value=273.08, step=10.0)
roundness = st.number_input("Roundness", value=0.764, step=0.01)
aspect_ratio = st.number_input("AspectRation", value=1.44, step=0.1)

if st.button("Prediksi Sekarang"):
    # Data mentah dari input web
    data_mentah = np.array([[area, major, minor, eccentricity, convex_area, equiv_diameter, extent, perimeter, roundness, aspect_ratio]])
    
    model_terpilih = None
    scaler_terpilih = None
    
    if pilihan_model == "K-Nearest Neighbors (KNN)":
        scaler_terpilih, model_terpilih = knn_scaler, knn_model
    elif pilihan_model == "Support Vector Machine (SVM)":
        scaler_terpilih, model_terpilih = svm_scaler, svm_model
    elif pilihan_model == "Neural Network (NN)":
        scaler_terpilih, model_terpilih = nn_scaler, nn_model
    elif pilihan_model == "Decision Tree (DT)":
        scaler_terpilih, model_terpilih = dt_scaler, dt_model

    if model_terpilih is not None and scaler_terpilih is not None:
        # PENTING: Scale datanya dulu pake scaler dari model yang bersangkutan!
        data_scaled = scaler_terpilih.transform(data_mentah)
        
        # Baru lakukan prediksi
        hasil_prediksi = model_terpilih.predict(data_scaled)
        
        if hasil_prediksi[0] == 1:
            st.success(f"Berdasarkan algoritma {pilihan_model}, Beras masuk ke Kelas 1 (Jasmine) 🎯")
            st.balloons()
        else:
            st.warning(f"Berdasarkan algoritma {pilihan_model}, Beras masuk ke Kelas 0 (Gonen)")
    else:
        st.error("Model atau Scaler tidak ditemukan! Pastikan file .pkl sudah didownload dengan benar.")