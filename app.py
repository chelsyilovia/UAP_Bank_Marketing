
import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
import json
import pandas as pd

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="📊",
    layout="wide"
)

# CSS tampilan
st.markdown("""
<style>
.stApp {
    background-color: #f5f7fb;
}
.main-title {
    font-size: 35px;
    font-weight: bold;
    color: #173b67;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 25px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

# Memuat model
@st.cache_resource
def load_models():
    ann = tf.keras.models.load_model("models/ann.keras")
    dnn = tf.keras.models.load_model("models/dnn.keras")
    preprocessor = joblib.load("processed/preprocessor.pkl")

    with open("results/comparison.json", "r") as file:
        metrics = json.load(file)

    return ann, dnn, preprocessor, metrics

ann, dnn, preprocessor, metrics = load_models()

# Header
st.markdown(
    '<div class="main-title">Bank Marketing Prediction</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="subtitle">Prediksi keberhasilan kampanye pemasaran bank menggunakan Deep Learning</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()


# Ringkasan performa
st.subheader("Perbandingan Performa Model")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "ANN Accuracy",
        f"{metrics['ANN']['accuracy'] * 100:.2f}%"
    )

with col2:
    st.metric(
        "DNN Accuracy",
        f"{metrics['DNN']['accuracy'] * 100:.2f}%"
    )

# Grafik perbandingan semua metrik
st.write("")
st.subheader("Grafik Perbandingan Model")

comparison_data = pd.DataFrame({
    "ANN": [
        metrics["ANN"]["accuracy"],
        metrics["ANN"]["precision"],
        metrics["ANN"]["recall"],
        metrics["ANN"]["f1_score"]
    ],
    "DNN": [
        metrics["DNN"]["accuracy"],
        metrics["DNN"]["precision"],
        metrics["DNN"]["recall"],
        metrics["DNN"]["f1_score"]
    ]
}, index=["Accuracy", "Precision", "Recall", "F1-Score"])

st.bar_chart(comparison_data)

st.caption(
    "Grafik menunjukkan perbandingan nilai evaluasi "
    "model ANN dan DNN berdasarkan data pengujian."
)

st.write("")
st.divider()

# Confusion Matrix
st.subheader("Confusion Matrix")

col1, col2 = st.columns(2)

with col1:
    st.write("Hasil Confusion Matrix ANN")
    ann_cm = np.array(metrics["ANN"]["confusion_matrix"])

    ann_df = pd.DataFrame(
        ann_cm,
        index=["Aktual Tidak", "Aktual Ya"],
        columns=["Prediksi Tidak", "Prediksi Ya"]
    )

    st.dataframe(ann_df, use_container_width=True)

with col2:
    st.write("Hasil Confusion Matrix DNN")
    dnn_cm = np.array(metrics["DNN"]["confusion_matrix"])

    dnn_df = pd.DataFrame(
        dnn_cm,
        index=["Aktual Tidak", "Aktual Ya"],
        columns=["Prediksi Tidak", "Prediksi Ya"]
    )

    st.dataframe(dnn_df, use_container_width=True)

st.write("")
st.divider()
# Training History
st.subheader("Training History")

ann_history = json.load(open("results/ann_history.json"))
dnn_history = json.load(open("results/dnn_history.json"))

tab1, tab2 = st.tabs(["Training Accuracy", "Training Loss"])

with tab1:
    st.write("Perbandingan Accuracy ANN dan DNN")

    accuracy_history = pd.DataFrame({
        "ANN Training": pd.Series(ann_history["accuracy"]),
        "ANN Validation": pd.Series(ann_history["val_accuracy"]),
        "DNN Training": pd.Series(dnn_history["accuracy"]),
        "DNN Validation": pd.Series(dnn_history["val_accuracy"])
    })

    st.line_chart(accuracy_history)

with tab2:
    st.write("Perbandingan Loss ANN dan DNN")

    loss_history = pd.DataFrame({
        "ANN Training": pd.Series(ann_history["loss"]),
        "ANN Validation": pd.Series(ann_history["val_loss"]),
        "DNN Training": pd.Series(dnn_history["loss"]),
        "DNN Validation": pd.Series(dnn_history["val_loss"])
    })

    st.line_chart(loss_history)
st.write("")
st.divider()
# Form prediksi
st.subheader("Prediksi Nasabah")
st.write("Masukkan informasi nasabah untuk memprediksi kemungkinan berlangganan deposito.")

model_choice = st.selectbox(
    "Pilih Model Deep Learning",
    ["ANN", "DNN"]
)

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Umur", min_value=18, max_value=100, value=30)
    job = st.selectbox("Pekerjaan", [
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed", "unknown"
    ])
    marital = st.selectbox("Status Pernikahan", [
        "married", "single", "divorced"
    ])
    education = st.selectbox("Pendidikan", [
        "primary", "secondary", "tertiary", "unknown"
    ])
    default = st.selectbox("Memiliki Kredit Macet?", ["no", "yes"])

with col2:
    balance = st.number_input("Saldo Rekening", value=1000)
    housing = st.selectbox("Memiliki Pinjaman Rumah?", ["no", "yes"])
    loan = st.selectbox("Memiliki Pinjaman Pribadi?", ["no", "yes"])
    contact = st.selectbox("Jenis Kontak", [
        "cellular", "telephone", "unknown"
    ])
    day = st.number_input("Tanggal Kontak", min_value=1, max_value=31, value=15)

with col3:
    month = st.selectbox("Bulan Kontak", [
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec"
    ])
    campaign = st.number_input("Jumlah Kontak Kampanye", min_value=1, value=1)
    pdays = st.number_input("Hari Sejak Kontak Sebelumnya", min_value=-1, value=-1)
    previous = st.number_input("Jumlah Kontak Sebelumnya", min_value=0, value=0)
    poutcome = st.selectbox("Hasil Kampanye Sebelumnya", [
        "unknown", "failure", "other", "success"
    ])

# Prediksi
if st.button("🔍 Prediksi Sekarang", use_container_width=True):

    input_data = pd.DataFrame([{
        "age": age,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "balance": balance,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "day": day,
        "month": month,
        "campaign": campaign,
        "pdays": pdays,
        "previous": previous,
        "poutcome": poutcome
    }])

    processed_data = preprocessor.transform(input_data)

    selected_model = ann if model_choice == "ANN" else dnn

    prediction = selected_model.predict(
        processed_data,
        verbose=0
    )[0][0]

    st.divider()
    st.subheader("Hasil Prediksi")

    probability = float(prediction) * 100

    st.metric("Probabilitas Berlangganan", f"{probability:.2f}%")
    st.progress(float(prediction))

    if prediction >= 0.5:
        st.success("Nasabah diprediksi BERLANGGANAN deposito.")
    else:
        st.warning("Nasabah diprediksi TIDAK BERLANGGANAN deposito.")

    st.caption(
        f"Prediksi menggunakan model {model_choice}. "
        "Hasil merupakan estimasi berdasarkan model."
    )

st.divider()
st.caption("UAP Pembelajaran Mesin | Bank Marketing Prediction")
