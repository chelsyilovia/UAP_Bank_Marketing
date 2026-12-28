import os
import json
import numpy as np
import tensorflow as tf

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam

# =========================================================
# EKSPERIMEN HYPERPARAMETER TUNING ANN DAN DNN
# File ini tidak mengubah model utama app.py.
# Model hasil tuning disimpan dengan nama *_tuned.keras.
# =========================================================

SEED = 42
EPOCHS = 30
BATCH_SIZE = 64

np.random.seed(SEED)
tf.random.set_seed(SEED)

print("=" * 60)
print("EKSPERIMEN HYPERPARAMETER TUNING ANN DAN DNN")
print("=" * 60)

# 1. Memuat data hasil preprocessing
X_train = np.load("processed/X_train.npy").astype(np.float32)
X_test = np.load("processed/X_test.npy").astype(np.float32)
y_train = np.load("processed/y_train.npy").astype(np.int32).ravel()
y_test = np.load("processed/y_test.npy").astype(np.int32).ravel()

# Data validasi diambil hanya dari data training.
# Data testing tidak dipakai untuk memilih konfigurasi terbaik.
X_subtrain, X_val, y_subtrain, y_val = train_test_split(
    X_train,
    y_train,
    test_size=0.2,
    random_state=SEED,
    stratify=y_train
)

classes = np.unique(y_subtrain)
weights = compute_class_weight(
    class_weight="balanced",
    classes=classes,
    y=y_subtrain
)
class_weights = dict(zip(classes, weights))

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)


def build_model(input_size, hidden_layers, dropouts, learning_rate):
    model = Sequential()
    model.add(Input(shape=(input_size,)))

    for index, units in enumerate(hidden_layers):
        model.add(Dense(units, activation="relu"))
        dropout_rate = dropouts[index] if index < len(dropouts) else 0
        if dropout_rate > 0:
            model.add(Dropout(dropout_rate))

    model.add(Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )
    return model


def get_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_true, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist()
    }


# Konfigurasi yang diuji.
# ANN dibuat lebih sederhana, sedangkan DNN memiliki lebih banyak hidden layer.
experiments = {
    "ANN": [
        {"hidden_layers": [64, 32], "dropouts": [0.3, 0.0], "learning_rate": 0.001},
        {"hidden_layers": [128, 64], "dropouts": [0.3, 0.0], "learning_rate": 0.0005},
        {"hidden_layers": [64, 32, 16], "dropouts": [0.3, 0.2, 0.0], "learning_rate": 0.001}
    ],
    "DNN": [
        {"hidden_layers": [128, 64, 32], "dropouts": [0.3, 0.2, 0.0], "learning_rate": 0.001},
        {"hidden_layers": [256, 128, 64], "dropouts": [0.4, 0.3, 0.0], "learning_rate": 0.0005},
        {"hidden_layers": [128, 64, 32, 16], "dropouts": [0.3, 0.2, 0.1, 0.0], "learning_rate": 0.0005}
    ]
}

tuning_results = {}

for model_name, configurations in experiments.items():
    print(f"\n{'=' * 60}")
    print(f"EKSPERIMEN {model_name}")
    print(f"{'=' * 60}")

    candidate_results = []

    # 2. Mencoba setiap konfigurasi berdasarkan F1-score validasi
    for number, config in enumerate(configurations, start=1):
        print(f"\n{model_name} - Konfigurasi {number}/{len(configurations)}")
        print("Arsitektur:", config["hidden_layers"])
        print("Dropout:", config["dropouts"])
        print("Learning rate:", config["learning_rate"])

        tf.keras.backend.clear_session()
        model = build_model(
            X_train.shape[1],
            config["hidden_layers"],
            config["dropouts"],
            config["learning_rate"]
        )

        early_stop = EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True
        )

        model.fit(
            X_subtrain,
            y_subtrain,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            class_weight=class_weights,
            callbacks=[early_stop],
            verbose=0
        )

        val_probabilities = model.predict(X_val, verbose=0)
        val_metrics = get_metrics(y_val, val_probabilities)

        print(
            f"Validation F1-Score: {val_metrics['f1_score']:.4f} | "
            f"Accuracy: {val_metrics['accuracy']:.4f}"
        )

        candidate_results.append({
            "configuration": config,
            "validation_metrics": val_metrics
        })

    # Pilih konfigurasi dengan F1-score validasi tertinggi
    best_candidate = max(
        candidate_results,
        key=lambda item: item["validation_metrics"]["f1_score"]
    )
    best_config = best_candidate["configuration"]

    print("\nKonfigurasi terbaik:", best_config)

    # 3. Latih ulang konfigurasi terbaik menggunakan seluruh data training
    tf.keras.backend.clear_session()
    final_model = build_model(
        X_train.shape[1],
        best_config["hidden_layers"],
        best_config["dropouts"],
        best_config["learning_rate"]
    )

    full_classes = np.unique(y_train)
    full_weights = compute_class_weight(
        class_weight="balanced",
        classes=full_classes,
        y=y_train
    )
    full_class_weights = dict(zip(full_classes, full_weights))

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=4,
        restore_best_weights=True
    )

    history = final_model.fit(
        X_train,
        y_train,
        validation_split=0.2,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        class_weight=full_class_weights,
        callbacks=[early_stop],
        verbose=1
    )

    # 4. Evaluasi final hanya pada data testing
    test_probabilities = final_model.predict(X_test, verbose=0)
    test_metrics = get_metrics(y_test, test_probabilities)

    model_path = f"models/{model_name.lower()}_tuned.keras"
    final_model.save(model_path)

    history_data = {
        "accuracy": [float(value) for value in history.history["accuracy"]],
        "val_accuracy": [float(value) for value in history.history["val_accuracy"]],
        "loss": [float(value) for value in history.history["loss"]],
        "val_loss": [float(value) for value in history.history["val_loss"]]
    }

    with open(f"results/{model_name.lower()}_tuned_history.json", "w", encoding="utf-8") as file:
        json.dump(history_data, file, indent=4)

    tuning_results[model_name] = {
        "best_configuration": best_config,
        "best_validation_metrics": best_candidate["validation_metrics"],
        "test_metrics": test_metrics,
        "model_file": model_path,
        "candidate_experiments": candidate_results
    }

    print(f"\nHASIL TEST {model_name}")
    print(f"Accuracy : {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall   : {test_metrics['recall']:.4f}")
    print(f"F1-Score : {test_metrics['f1_score']:.4f}")

# 5. Ambil hasil baseline yang sudah ada untuk dibandingkan
baseline_path = "results/comparison.json"
baseline_results = None

if os.path.exists(baseline_path):
    with open(baseline_path, "r", encoding="utf-8") as file:
        baseline_results = json.load(file)

comparison = {
    "baseline": baseline_results,
    "tuned": tuning_results
}

with open("results/tuning_comparison.json", "w", encoding="utf-8") as file:
    json.dump(comparison, file, indent=4)

# 6. Buat ringkasan analisis otomatis berdasarkan hasil sebenarnya
lines = [
    "ANALISIS HASIL HYPERPARAMETER TUNING",
    "=" * 45,
    "Pemilihan konfigurasi dilakukan berdasarkan F1-score data validasi.",
    "Evaluasi akhir dilakukan pada data testing yang tidak digunakan saat tuning.",
    ""
]

for model_name in ["ANN", "DNN"]:
    tuned = tuning_results[model_name]["test_metrics"]
    lines.append(model_name)
    lines.append(f"Konfigurasi terbaik: {tuning_results[model_name]['best_configuration']}")
    lines.append(f"Accuracy hasil tuning: {tuned['accuracy']:.4f}")
    lines.append(f"Precision hasil tuning: {tuned['precision']:.4f}")
    lines.append(f"Recall hasil tuning: {tuned['recall']:.4f}")
    lines.append(f"F1-score hasil tuning: {tuned['f1_score']:.4f}")

    if baseline_results and model_name in baseline_results:
        base = baseline_results[model_name]
        lines.append(f"Accuracy baseline: {base['accuracy']:.4f}")
        lines.append(f"F1-score baseline: {base['f1_score']:.4f}")
        acc_diff = tuned["accuracy"] - base["accuracy"]
        f1_diff = tuned["f1_score"] - base["f1_score"]
        lines.append(f"Perubahan accuracy: {acc_diff * 100:+.2f} poin persentase")
        lines.append(f"Perubahan F1-score: {f1_diff * 100:+.2f} poin persentase")

        if acc_diff > 0:
            lines.append("Accuracy meningkat dibandingkan baseline.")
        elif acc_diff < 0:
            lines.append("Accuracy menurun dibandingkan baseline.")
        else:
            lines.append("Accuracy sama dengan baseline.")

        if f1_diff > 0:
            lines.append("F1-score meningkat dibandingkan baseline.")
        elif f1_diff < 0:
            lines.append("F1-score menurun dibandingkan baseline.")
        else:
            lines.append("F1-score sama dengan baseline.")
    lines.append("")

with open("results/tuning_analysis.txt", "w", encoding="utf-8") as file:
    file.write("\n".join(lines))

print("\n" + "=" * 60)
print("EKSPERIMEN SELESAI")
print("File hasil: results/tuning_comparison.json")
print("Analisis: results/tuning_analysis.txt")
print("Model tuning: models/ann_tuned.keras dan models/dnn_tuned.keras")
print("=" * 60)
print("\nCATATAN: Model utama app.py belum diubah.")
print("Periksa hasil tuning terlebih dahulu sebelum mengganti model utama.")
