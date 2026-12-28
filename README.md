# Prediksi Keberhasilan Kampanye Pemasaran Bank Menggunakan Deep Learning

## Deskripsi Project
Project ini dibuat untuk memprediksi kemungkinan nasabah berlangganan deposito berjangka berdasarkan data kampanye pemasaran bank menggunakan metode Deep Learning.

Model yang digunakan:
- Artificial Neural Network (ANN)
- Deep Neural Network (DNN)

## Dataset
Dataset yang digunakan adalah Bank Marketing Dataset dari UCI Machine Learning Repository.

- Jumlah data: 45.211 baris
- Jumlah kolom: 17
- Target prediksi: `y`
- Kategori target: Yes dan No

Sumber dataset:
https://archive.ics.uci.edu/dataset/222/bank+marketing

## Metode
1. Pemeriksaan dan analisis dataset.
2. Preprocessing data.
3. Pembagian data training dan testing.
4. Pelatihan model ANN dan DNN.
5. Evaluasi performa model.
6. Implementasi aplikasi menggunakan Streamlit.

## Hasil Evaluasi Model

| Metrik | ANN | DNN |
|---|---:|---:|
| Accuracy | 80,49% | 81,68% |
| Precision | 32,59% | 34,36% |
| Recall | 62,48% | 62,19% |
| F1-Score | 42,84% | 44,27% |

## Hasil Pengujian Prediksi
Pengujian dilakukan menggunakan data nasabah yang sama.

- ANN: probabilitas berlangganan 76,75%.
- DNN: probabilitas berlangganan 60,51%.
- Kedua model memprediksi nasabah berlangganan deposito.

## Teknologi
- Python
- TensorFlow
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Matplotlib

## Cara Menjalankan Project

1. Clone repository.
2. Install library:
   `pip install -r requirements.txt`
3. Jalankan aplikasi:
   `python -m streamlit run app.py`

## Kesimpulan
Model DNN memperoleh Accuracy dan F1-Score lebih tinggi dibandingkan ANN pada pengujian ini. Sementara itu, ANN memiliki Recall sedikit lebih tinggi. Kedua model dapat digunakan untuk memprediksi kemungkinan nasabah berlangganan deposito.

## Identitas
Nama:Chelsy Ilovia Rosali Putri  
NIM: 202510370110052 
Mata Kuliah: Pembelajaran Mesin K