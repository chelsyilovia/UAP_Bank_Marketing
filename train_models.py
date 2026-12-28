
import os
import json
import numpy as np
import tensorflow as tf

from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

print("MEMUAT DATA HASIL PREPROCESSING...")

X_train = np.load("processed/X_train.npy")
X_test = np.load("processed/X_test.npy")
y_train = np.load("processed/y_train.npy")
y_test = np.load("processed/y_test.npy")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Mengatasi ketidakseimbangan jumlah kelas
classes = np.unique(y_train)
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_train
)
class_weights = dict(zip(classes, weights))

print("\nCLASS WEIGHTS:")
print(class_weights)


# MODEL 1: ANN
def build_ann():
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(64, activation="relu"),
        Dropout(0.3),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


# MODEL 2: DNN
def build_dnn():
    model = Sequential([
        Input(shape=(X_train.shape[1],)),
        Dense(128, activation="relu"),
        Dropout(0.3),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model


def train_and_evaluate(model, model_name):

    print(f"\n{'=' * 40}")
    print(f"PELATIHAN MODEL {model_name}")
    print(f"{'=' * 40}")

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=64,
        validation_split=0.2,
        class_weight=class_weights,
        callbacks=[early_stop],
        verbose=1
    )

    predictions = model.predict(X_test, verbose=0)
    predictions = (predictions >= 0.5).astype(int).ravel()

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print(f"\nHASIL EVALUASI {model_name}")
    print("Accuracy :", accuracy)
    print("Precision:", precision)
    print("Recall   :", recall)
    print("F1-score :", f1)

    print("\nCLASSIFICATION REPORT:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Tidak Berlangganan", "Berlangganan"],
        zero_division=0
    ))

    cm = confusion_matrix(y_test, predictions)

    print("\nCONFUSION MATRIX:")
    print(cm)

    model.save(f"models/{model_name.lower()}.keras")
    # Simpan riwayat training
    history_data = {
        "accuracy": [float(x) for x in history.history["accuracy"]],
        "val_accuracy": [float(x) for x in history.history["val_accuracy"]],
        "loss": [float(x) for x in history.history["loss"]],
        "val_loss": [float(x) for x in history.history["val_loss"]]
    }

    with open(f"results/{model_name.lower()}_history.json", "w") as file:
        json.dump(history_data, file, indent=4)
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "confusion_matrix": cm.tolist()
    }

    with open(f"results/{model_name.lower()}_metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)

    print(f"\nModel {model_name} berhasil disimpan!")

    return metrics
# Melatih kedua model
ann_results = train_and_evaluate(build_ann(), "ANN")
dnn_results = train_and_evaluate(build_dnn(), "DNN")

# Membandingkan hasil
comparison = {
    "ANN": ann_results,
    "DNN": dnn_results
}

with open("results/comparison.json", "w") as file:
    json.dump(comparison, file, indent=4)

print("\n================================")
print("PERBANDINGAN MODEL ANN DAN DNN")
print("================================")
print(json.dumps(comparison, indent=4))

print("\nPELATIHAN DAN EVALUASI SELESAI!")
