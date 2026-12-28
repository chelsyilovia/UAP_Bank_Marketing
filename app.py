import streamlit as st
import tensorflow as tf
import numpy as np
import joblib
import json
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Bank Marketing Prediction",
    page_icon="📊",
    layout="wide"
)

# CSS tampilan
st.markdown("""
<style>
.stApp {
    background-color: #F8FAFC;
    color: #1E293B;
}

h1, h2, h3, h4, p, label, span {
    color: #1E293B;
}

[data-testid="stSidebar"] {
    background-color: #E2E8F0;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 15px;
    border-radius: 10px;
    border: 1px solid #CBD5E1;
}

.stButton > button {
    background-color: #2563EB;
    color: white;
    border-radius: 8px;
    border: none;
}

.stButton > button:hover {
    background-color: #1D4ED8;
    color: white;
}

.main-title {
    font-size: 35px;
    font-weight: bold;
    color: #173B67;
}

.subtitle {
    font-size: 16px;
    color: #64748B;
}

</style>
""", unsafe_allow_html=True)


# Memuat model dan hasil eksperimen
@st.cache_resource
def load_models():

    ann = tf.keras.models.load_model("models/ann_tuned.keras")
    dnn = tf.keras.models.load_model("models/dnn_tuned.keras")

    preprocessor = joblib.load("processed/preprocessor.pkl")

    with open("results/tuning_comparison.json", "r") as file:
        tuning_data = json.load(file)

    with open("results/ann_tuned_history.json", "r") as file:
        ann_history = json.load(file)

    with open("results/dnn_tuned_history.json", "r") as file:
        dnn_history = json.load(file)

    baseline = tuning_data["baseline"]
    tuned = tuning_data["tuned"]

    metrics = {
        "ANN": tuned["ANN"]["test_metrics"],
        "DNN": tuned["DNN"]["test_metrics"]
    }

    return (
        ann, dnn, preprocessor, metrics,
        baseline, tuned, ann_history, dnn_history
    )


(
    ann, dnn, preprocessor, metrics,
    baseline, tuned, ann_history, dnn_history
) = load_models()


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


# Perbandingan performa model
st.subheader("Perbandingan Performa Model")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "ANN Accuracy (Tuned)",
        f"{metrics['ANN']['accuracy'] * 100:.2f}%"
    )

with col2:
    st.metric(
        "DNN Accuracy (Tuned)",
        f"{metrics['DNN']['accuracy'] * 100:.2f}%"
    )


# Grafik perbandingan 4 model
st.subheader("Grafik Perbandingan Model")

comparison_data = pd.DataFrame({
    "ANN Baseline": [
        baseline["ANN"]["accuracy"] * 100,
        baseline["ANN"]["f1_score"] * 100,
        baseline["ANN"]["precision"] * 100,
        baseline["ANN"]["recall"] * 100
    ],
    "ANN Tuned": [
        tuned["ANN"]["test_metrics"]["accuracy"] * 100,
        tuned["ANN"]["test_metrics"]["f1_score"] * 100,
        tuned["ANN"]["test_metrics"]["precision"] * 100,
        tuned["ANN"]["test_metrics"]["recall"] * 100
    ],
    "DNN Baseline": [
        baseline["DNN"]["accuracy"] * 100,
        baseline["DNN"]["f1_score"] * 100,
        baseline["DNN"]["precision"] * 100,
        baseline["DNN"]["recall"] * 100
    ],
    "DNN Tuned": [
        tuned["DNN"]["test_metrics"]["accuracy"] * 100,
        tuned["DNN"]["test_metrics"]["f1_score"] * 100,
        tuned["DNN"]["test_metrics"]["precision"] * 100,
        tuned["DNN"]["test_metrics"]["recall"] * 100
    ]
}, index=["Accuracy", "F1-Score", "Precision", "Recall"])

st.bar_chart(comparison_data, stack=False)

st.caption(
    "Grafik membandingkan performa ANN dan DNN "
    "sebelum dan sesudah hyperparameter tuning."
)

# Hasil tuning
st.subheader("Hasil Eksperimen Hyperparameter Tuning")

tuning_table = pd.DataFrame({
    "ANN Awal": [
        baseline["ANN"]["accuracy"] * 100,
        baseline["ANN"]["precision"] * 100,
        baseline["ANN"]["recall"] * 100,
        baseline["ANN"]["f1_score"] * 100
    ],
    "ANN Tuning": [
        tuned["ANN"]["test_metrics"]["accuracy"] * 100,
        tuned["ANN"]["test_metrics"]["precision"] * 100,
        tuned["ANN"]["test_metrics"]["recall"] * 100,
        tuned["ANN"]["test_metrics"]["f1_score"] * 100
    ],
    "DNN Awal": [
        baseline["DNN"]["accuracy"] * 100,
        baseline["DNN"]["precision"] * 100,
        baseline["DNN"]["recall"] * 100,
        baseline["DNN"]["f1_score"] * 100
    ],
    "DNN Tuning": [
        tuned["DNN"]["test_metrics"]["accuracy"] * 100,
        tuned["DNN"]["test_metrics"]["precision"] * 100,
        tuned["DNN"]["test_metrics"]["recall"] * 100,
        tuned["DNN"]["test_metrics"]["f1_score"] * 100
    ]
}, index=["Accuracy", "Precision", "Recall", "F1-Score"])

st.dataframe(
    tuning_table.round(2),
    width="stretch"
)


# Analisis hasil
st.subheader("Analisis Hasil Tuning")

st.write(
    "Konfigurasi dipilih berdasarkan F1-Score data validasi. "
    "Pada data testing, tuning meningkatkan Accuracy dan F1-Score ANN, "
    "tetapi Recall-nya turun. Pada DNN, Accuracy dan F1-Score sedikit turun."
)

st.write(
    "Jika semua nasabah ditebak tidak berlangganan, Accuracy mencapai 88,30%, "
    "tetapi tidak ada calon pelanggan yang ditemukan. Karena itu, "
    "Precision, Recall, dan F1-Score juga perlu diperhatikan."
)

st.divider()


# Confusion Matrix
st.subheader("Confusion Matrix")

col1, col2 = st.columns(2)

with col1:
    st.write("Confusion Matrix ANN (Tuned)")

    ann_cm = np.array(metrics["ANN"]["confusion_matrix"])

    ann_df = pd.DataFrame(
        ann_cm,
        index=["Aktual Tidak", "Aktual Ya"],
        columns=["Prediksi Tidak", "Prediksi Ya"]
    )

    st.dataframe(ann_df, width="stretch")

with col2:
    st.write("Confusion Matrix DNN (Tuned)")

    dnn_cm = np.array(metrics["DNN"]["confusion_matrix"])

    dnn_df = pd.DataFrame(
        dnn_cm,
        index=["Aktual Tidak", "Aktual Ya"],
        columns=["Prediksi Tidak", "Prediksi Ya"]
    )

    st.dataframe(dnn_df, width="stretch")

st.divider()


# Training History
st.subheader("Training History")

tab1, tab2 = st.tabs([
    "Training Accuracy",
    "Training Loss"
])

def plot_history(key, label):
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, history in [("ANN Tuned", ann_history), ("DNN Tuned", dnn_history)]:
        epochs = range(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], label=f"{name} Training")
        ax.plot(epochs, history[f"val_{key}"], "--", label=f"{name} Validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(label)
    ax.legend()
    ax.grid(alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)


with tab1:
    st.write("Perbandingan Accuracy ANN dan DNN")
    plot_history("accuracy", "Accuracy")

with tab2:
    st.write("Perbandingan Loss ANN dan DNN")
    plot_history("loss", "Loss")
st.divider()


# Prediksi nasabah
st.subheader("Prediksi Nasabah")

st.write(
    "Masukkan informasi nasabah untuk memprediksi kemungkinan "
    "berlangganan deposito."
)

model_choice = st.selectbox(
    "Pilih Model Deep Learning",
    ["ANN (Tuned)", "DNN (Tuned)"]
)

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Umur", 18, 100, 30)

    job = st.selectbox("Pekerjaan", [
        "admin.", "blue-collar", "entrepreneur", "housemaid",
        "management", "retired", "self-employed", "services",
        "student", "technician", "unemployed", "unknown"
    ])

    marital = st.selectbox(
        "Status Pernikahan",
        ["married", "single", "divorced"]
    )

    education = st.selectbox(
        "Pendidikan",
        ["primary", "secondary", "tertiary", "unknown"]
    )

    default = st.selectbox(
        "Memiliki Kredit Macet?",
        ["no", "yes"]
    )

with col2:
    balance = st.number_input("Saldo Rekening", value=1000)

    housing = st.selectbox(
        "Memiliki Pinjaman Rumah?",
        ["no", "yes"]
    )

    loan = st.selectbox(
        "Memiliki Pinjaman Pribadi?",
        ["no", "yes"]
    )

    contact = st.selectbox(
        "Jenis Kontak",
        ["cellular", "telephone", "unknown"]
    )

    day = st.number_input("Tanggal Kontak", 1, 31, 15)

with col3:
    month = st.selectbox("Bulan Kontak", [
        "jan", "feb", "mar", "apr", "may", "jun",
        "jul", "aug", "sep", "oct", "nov", "dec"
    ])

    campaign = st.number_input(
        "Jumlah Kontak Kampanye", min_value=1, value=1
    )

    pdays = st.number_input(
        "Hari Sejak Kontak Sebelumnya", min_value=-1, value=-1
    )

    previous = st.number_input(
        "Jumlah Kontak Sebelumnya", min_value=0, value=0
    )

    poutcome = st.selectbox(
        "Hasil Kampanye Sebelumnya",
        ["unknown", "failure", "other", "success"]
    )


# Proses prediksi
if st.button("Prediksi Sekarang", width="stretch"):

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

    selected_model = (
        ann if model_choice == "ANN (Tuned)" else dnn
    )

    prediction = selected_model.predict(
        processed_data,
        verbose=0
    )[0][0]

    st.divider()
    st.subheader("Hasil Prediksi")

    probability = float(prediction) * 100

    st.metric(
        "Skor Model (Berlangganan)",
        f"{probability:.2f}%"
    )

    st.progress(float(prediction))

    if prediction >= 0.5:
        st.success("Nasabah diprediksi BERLANGGANAN deposito.")
    else:
        st.warning("Nasabah diprediksi TIDAK BERLANGGANAN deposito.")

    st.caption(
        f"Prediksi menggunakan model {model_choice}. "
        "Hasil merupakan estimasi berdasarkan model, bukan jaminan. "
        "Skor belum dikalibrasi sebagai probabilitas."
    )


st.divider()

st.caption("UAP Pembelajaran Mesin | Bank Marketing Prediction")