# Prediksi Keberhasilan Kampanye Pemasaran Bank Menggunakan Deep Learning

**Demo langsung:** https://uapbankmarketing-m5fd7wzi9cbx4vjxqqrpmp.streamlit.app/

## 1. Latar Belakang dan Tujuan

Bank menawarkan deposito berjangka melalui kampanye telepon, tetapi hanya sebagian kecil nasabah yang berlangganan. Menghubungi semua nasabah memakan waktu dan biaya. Project ini bertujuan memprediksi nasabah yang berpotensi berlangganan agar kampanye lebih terarah.

## 2. Dataset

[Bank Marketing Dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing) dari UCI Machine Learning Repository (`bank-full.csv`).

- 45.211 baris dan 17 kolom
- Target `y`: `no` 39.922 data (88,3%) dan `yes` 5.289 data (11,7%)
- Data tidak seimbang

## 3. Preprocessing

1. Pemeriksaan data duplikat.
2. Kolom `duration` dibuang untuk menghindari data leakage, karena durasi telepon baru diketahui setelah panggilan selesai.
3. Pembagian data 80% training dan 20% testing (stratified, `random_state=42`).
4. Fitur numerik: imputasi median dan `StandardScaler`.
5. Fitur kategori: imputasi modus dan `OneHotEncoder`.
6. Preprocessor hanya di-*fit* pada data training. Hasilnya 50 fitur.

Nilai `unknown` diperlakukan sebagai kategori tersendiri. Nilai `pdays = -1` berarti nasabah belum pernah dihubungi sebelumnya.

## 4. Model

Kedua model adalah jaringan *feedforward* dengan aktivasi ReLU, output sigmoid, loss *binary crossentropy*, optimizer Adam, batch 64, maksimal 30 epoch, early stopping, dan `class_weight` seimbang.

| Model | Hidden layer | Dropout | Learning rate |
|---|---|---|---|
| ANN Baseline | 64-32 | 0,3 (layer 1) | 0,001 |
| ANN Tuned | 64-32-16 | 0,3 dan 0,2 | 0,001 |
| DNN Baseline | 128-64-32 | 0,3 dan 0,2 | 0,001 |
| DNN Tuned | 128-64-32-16 | 0,3, 0,2, dan 0,1 | 0,0005 |

## 5. Hyperparameter Tuning

Tiga konfigurasi diuji untuk tiap model. Konfigurasi dipilih berdasarkan F1-Score data validasi (20% dari data training), lalu dilatih ulang pada data training.

| Model | Konfigurasi | F1-Score validasi |
|---|---|---:|
| ANN | 64-32 | 43,47% |
| ANN | 128-64 | 42,46% |
| ANN | **64-32-16** | **46,15%** |
| DNN | 128-64-32 | 44,52% |
| DNN | 256-128-64 | 44,62% |
| DNN | **128-64-32-16** | **46,12%** |

## 6. Hasil Evaluasi (Data Testing)

| Metrik | ANN Baseline | ANN Tuned | DNN Baseline | DNN Tuned |
|---|---:|---:|---:|---:|
| Accuracy | 80,49% | 83,15% | 81,68% | 81,10% |
| Precision | 32,59% | 36,53% | 34,36% | 33,33% |
| Recall | 62,48% | 59,74% | 62,19% | 61,53% |
| F1-Score | 42,84% | 45,34% | 44,27% | 43,24% |
| ROC-AUC | 0,784 | 0,791 | 0,792 | 0,789 |

![Perbandingan model](results/perbandingan_model.png)

![Confusion matrix](results/confusion_matrix.png)

## 7. Analisis

- **Accuracy perlu dibaca hati-hati.** Menebak semua nasabah `no` menghasilkan accuracy 88,30%, tetapi tidak menemukan satu pun calon pelanggan.
- **ANN Tuned** menemukan 632 dari 1.058 calon pelanggan. Dari 1.730 nasabah yang diprediksi `yes`, 632 benar (precision 36,53%). Dibanding baseline, false positive turun dari 1.367 menjadi 1.098, tetapi calon pelanggan yang terlewat naik dari 397 menjadi 426.
- **DNN Tuned** unggul pada validasi, tetapi pada data testing accuracy dan F1-Score-nya sedikit di bawah DNN Baseline.
- **Perbedaan antar model kecil.** ROC-AUC semuanya sekitar 0,78–0,79. Baseline dilatih tanpa seed dan dengan pengaturan early stopping berbeda, sehingga selisih kecil belum tentu disebabkan oleh tuning.
- **Model di aplikasi** adalah ANN Tuned dan DNN Tuned, sesuai pilihan data validasi.

## 8. Keterbatasan

Precision masih rendah, sehingga banyak prediksi `yes` yang keliru. Skor model belum dikalibrasi, sehingga tidak boleh dibaca sebagai probabilitas sebenarnya.

## 9. Instalasi dan Cara Menjalankan

Gunakan Python 3.11 atau 3.12.

```bash
git clone https://github.com/chelsyilovia/UAP_Bank_Marketing.git
cd UAP_Bank_Marketing
pip install -r requirements.txt
python -m streamlit run app.py
```

Buka `http://localhost:8501`.

## 10. Struktur Project

```text
UAP_Bank_Marketing/
├── Dataset/              # bank-full.csv
├── models/               # model baseline dan tuned
├── processed/            # data hasil preprocessing
├── results/              # metrik, history, dan grafik
├── app.py                # aplikasi Streamlit
├── cek_dataset.py
├── analisis_data.py
├── preprocessing.py
├── train_models.py
├── tuning_models.py
├── visualisasi_hasil.py
└── requirements.txt
```

## Identitas Mahasiswa

- **Nama:** Chelsy Ilovia Rosali Putri
- **NIM:** 202510370110052
- **Mata Kuliah:** Pembelajaran Mesin