
import json
import matplotlib.pyplot as plt
import numpy as np

# Membaca hasil evaluasi
with open("results/comparison.json", "r") as file:
    results = json.load(file)

models = ["ANN", "DNN"]
metrics = ["accuracy", "precision", "recall", "f1_score"]

# Grafik perbandingan
x = np.arange(len(metrics))
width = 0.35

ann_values = [results["ANN"][m] for m in metrics]
dnn_values = [results["DNN"][m] for m in metrics]

plt.figure(figsize=(10, 6))

plt.bar(
    x - width / 2,
    ann_values,
    width,
    label="ANN"
)

plt.bar(
    x + width / 2,
    dnn_values,
    width,
    label="DNN"
)

plt.xticks(
    x,
    ["Accuracy", "Precision", "Recall", "F1-Score"]
)

plt.ylabel("Nilai Evaluasi")
plt.title("Perbandingan Performa Model ANN dan DNN")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig("results/perbandingan_model.png", dpi=300)
plt.show()

print("Grafik berhasil disimpan!")

