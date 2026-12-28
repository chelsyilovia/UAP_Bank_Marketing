
import pandas as pd
import numpy as np
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder

# =====================================
# 1. MEMBACA DATASET
# =====================================

print("MEMBACA DATASET...")

data = pd.read_csv("Dataset/bank-full.csv", sep=";")

print("Jumlah data:", data.shape)

# =====================================
# 2. MEMERIKSA DATA DUPLIKAT
# =====================================

print("\nMEMERIKSA DATA DUPLIKAT")

print("Jumlah duplikat:", data.duplicated().sum())

data = data.drop_duplicates()

# =====================================
# 3. MEMISAHKAN FITUR DAN TARGET
# =====================================

X = data.drop(["y", "duration"], axis=1)
y = data["y"].map({"no": 0, "yes": 1})

print("\nJumlah fitur:", X.shape[1])
print("Jumlah target:", y.shape[0])

# =====================================
# 4. MEMBAGI KOLOM NUMERIK DAN KATEGORI
# =====================================

numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X.select_dtypes(
    include=["object", "str"]
).columns.tolist()

print("\nKolom numerik:")
print(numeric_features)

print("\nKolom kategori:")
print(categorical_features)

# =====================================
# 5. MEMBAGI DATA TRAIN DAN TEST
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nPembagian dataset:")
print("Data training:", X_train.shape)
print("Data testing:", X_test.shape)

# =====================================
# 6. PREPROCESSING DATA
# =====================================

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# =====================================
# 7. TRANSFORMASI DATA
# =====================================

print("\nMELAKUKAN PREPROCESSING...")

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

X_train_processed = X_train_processed.astype(np.float32)
X_test_processed = X_test_processed.astype(np.float32)

y_train = y_train.to_numpy(dtype=np.float32)
y_test = y_test.to_numpy(dtype=np.float32)

# =====================================
# 8. MENYIMPAN HASIL
# =====================================

os.makedirs("processed", exist_ok=True)

np.save("processed/X_train.npy", X_train_processed)
np.save("processed/X_test.npy", X_test_processed)
np.save("processed/y_train.npy", y_train)
np.save("processed/y_test.npy", y_test)

# Simpan preprocessing agar bisa digunakan kembali
import joblib

joblib.dump(
    preprocessor,
    "processed/preprocessor.pkl"
)

# Simpan nama fitur hasil encoding
feature_names = preprocessor.get_feature_names_out().tolist()

with open("processed/feature_names.json", "w") as f:
    json.dump(feature_names, f, indent=4)

print("\nPREPROCESSING SELESAI!")
print("Ukuran X_train:", X_train_processed.shape)
print("Ukuran X_test:", X_test_processed.shape)
print("Jumlah fitur setelah encoding:", len(feature_names))

print("\nFile berhasil disimpan di folder processed/")

