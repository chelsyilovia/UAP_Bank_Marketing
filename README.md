# Prediksi Keberhasilan Kampanye Pemasaran Bank Menggunakan Deep Learning

## 1. Deskripsi Project

Project ini bertujuan untuk memprediksi kemungkinan nasabah berlangganan deposito berjangka berdasarkan data kampanye pemasaran bank menggunakan metode Deep Learning.

Dua model yang digunakan dalam project ini adalah:
- Artificial Neural Network (ANN)
- Deep Neural Network (DNN)

## 2. Dataset

Dataset yang digunakan adalah **Bank Marketing Dataset** dari UCI Machine Learning Repository.

Informasi dataset:
- Jumlah data: 45.211 baris
- Jumlah kolom: 17
- Target prediksi: `y`
- Kategori target: `yes` dan `no`

Sumber dataset:  
https://archive.ics.uci.edu/dataset/222/bank+marketing

## 3. Tahapan Pengerjaan

1. Pemeriksaan dataset.
2. Analisis dan visualisasi data.
3. Preprocessing data.
4. Pembagian data training dan testing.
5. Pembangunan model ANN dan DNN.
6. Pelatihan kedua model.
7. Evaluasi dan perbandingan performa model.
8. Implementasi aplikasi menggunakan Streamlit.

## 4. Hasil Evaluasi Model

Berikut hasil evaluasi kedua model:

| Metrik | ANN | DNN |
|---|---:|---:|
| Accuracy | 80,49% | 81,68% |
| Precision | 32,59% | 34,36% |
| Recall | 62,48% | 62,19% |
| F1-Score | 42,84% | 44,27% |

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
└── requirements.txt
```

## 8. Cara Menjalankan Project

1. Clone repository GitHub.
2. Install library:

   `pip install -r requirements.txt`

3. Jalankan aplikasi:

   `python -m streamlit run app.py`

4. Buka browser melalui `http://localhost:8501`.

## 9. Kesimpulan

Berdasarkan hasil evaluasi, model DNN memperoleh Accuracy, Precision, dan F1-Score lebih tinggi dibandingkan ANN. Sementara itu, ANN memiliki Recall sedikit lebih tinggi.

Kedua model berhasil digunakan untuk memprediksi kemungkinan nasabah berlangganan deposito berjangka.

## Identitas Mahasiswa

- **Nama:** Chelsy Ilovia Rosali Putri
- **NIM:** 202510370110052
- **Kelas:** [Isi Kelas]
- **Mata Kuliah:** Pembelajaran Mesin
