# Prediksi Keberhasilan Kampanye Pemasaran Bank Menggunakan Deep Learning

## 1. Deskripsi Project

Project ini bertujuan untuk memprediksi kemungkinan nasabah berlangganan deposito berjangka berdasarkan data kampanye pemasaran bank menggunakan metode Deep Learning.

Model yang digunakan dalam project ini adalah:
- Artificial Neural Network (ANN)
- Deep Neural Network (DNN)

Kedua model diuji menggunakan konfigurasi baseline dan hyperparameter tuning untuk membandingkan performanya.

## 2. Dataset

Dataset yang digunakan adalah **Bank Marketing Dataset** dari UCI Machine Learning Repository.

Informasi dataset:
- Jumlah data: 45.211 baris
- Jumlah kolom: 17
- Target prediksi: `y`
- Kategori target: `yes` dan `no`

Kolom `duration` tidak digunakan sebagai fitur prediksi untuk menghindari data leakage.

Sumber dataset:  
https://archive.ics.uci.edu/dataset/222/bank+marketing

## 3. Tahapan Pengerjaan

1. Pemeriksaan dataset.
2. Analisis dan visualisasi data.
3. Preprocessing data.
4. Pembagian data training dan testing.
5. Pembangunan model ANN dan DNN.
6. Pelatihan model baseline.
7. Hyperparameter tuning.
8. Evaluasi dan perbandingan performa empat model.
9. Implementasi aplikasi menggunakan Streamlit.

## 4. Hasil Evaluasi Model

Berikut hasil evaluasi empat model berdasarkan data testing:

| Metrik | ANN Baseline | ANN Tuned | DNN Baseline | DNN Tuned |
|---|---:|---:|---:|---:|
| Accuracy | 80,49% | 83,15% | 81,68% | 81,10% |
| Precision | 32,59% | 36,53% | 34,36% | 33,33% |
| Recall | 62,48% | 59,74% | 62,19% | 61,53% |
| F1-Score | 42,84% | 45,34% | 44,27% | 43,24% |

Berdasarkan hasil pengujian, ANN Tuned memperoleh Accuracy dan F1-Score tertinggi dibandingkan ketiga model lainnya.

## 5. Hasil Pengujian Prediksi

Pengujian dilakukan menggunakan data nasabah yang sama pada kedua model.

- ANN menghasilkan probabilitas berlangganan sebesar 76,75%.
- DNN menghasilkan probabilitas berlangganan sebesar 60,51%.
- Kedua model memprediksi nasabah berpotensi berlangganan deposito.

## 6. Teknologi yang Digunakan

- Python
- TensorFlow
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Joblib
- Matplotlib

## 7. Struktur Project

```text
UAP_Bank_Marketing/
├── Dataset/
├── models/
├── processed/
├── results/
├── README.md
├── app.py
├── analisis_data.py
├── cek_dataset.py
├── preprocessing.py
├── train_models.py
├── visualisasi_hasil.py
├── tuning_models.py
└── requirements.txt
```

## 8. Cara Menjalankan Project

1. Clone repository GitHub.
2. Install library yang dibutuhkan:

   `pip install -r requirements.txt`

3. Jalankan aplikasi Streamlit:

   `python -m streamlit run app.py`

4. Buka browser melalui alamat:

   `http://localhost:8501`

## 9. Kesimpulan

Berdasarkan hasil evaluasi, ANN Tuned memberikan performa terbaik dengan Accuracy sebesar 83,15% dan F1-Score sebesar 45,34%.

Hyperparameter tuning meningkatkan performa ANN dibandingkan model baseline. Sementara itu, model DNN baseline memberikan hasil lebih baik dibandingkan DNN Tuned pada beberapa metrik.

Aplikasi Streamlit dibuat untuk menampilkan perbandingan performa model, visualisasi hasil evaluasi, training history, serta melakukan prediksi kemungkinan nasabah berlangganan deposito berjangka.

## 10. Identitas Mahasiswa

- **Nama:** Chelsy Ilovia Rosali Putri
- **NIM:** 202510370110052
- **Mata Kuliah:** Pembelajaran Mesin