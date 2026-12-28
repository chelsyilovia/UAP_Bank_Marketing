import json
import matplotlib.pyplot as plt
import numpy as np

# Membaca hasil evaluasi baseline dan tuning
with open("results/tuning_comparison.json", "r") as file:
    data = json.load(file)

results = {
    "ANN Baseline": data["baseline"]["ANN"],
    "ANN Tuned": data["tuned"]["ANN"]["test_metrics"],
    "DNN Baseline": data["baseline"]["DNN"],
    "DNN Tuned": data["tuned"]["DNN"]["test_metrics"],
}
metrics = ["accuracy", "precision", "recall", "f1_score"]

# Grafik perbandingan empat model
x = np.arange(len(metrics))
width = 0.2
plt.figure(figsize=(10, 6))
for i, (name, result) in enumerate(results.items()):
    plt.bar(x + (i - 1.5) * width, [result[m] for m in metrics], width, label=name)
plt.xticks(x, ["Accuracy", "Precision", "Recall", "F1-Score"])
plt.ylabel("Nilai Evaluasi")
plt.title("Perbandingan Performa Empat Model")
plt.ylim(0, 1)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("results/perbandingan_model.png", dpi=200)
plt.close()

# Confusion matrix empat model
fig, axes = plt.subplots(2, 2, figsize=(9, 8))
for ax, (name, result) in zip(axes.ravel(), results.items()):
    matrix = np.array(result["confusion_matrix"])
    ax.imshow(matrix, cmap="Blues")
    for (row, col), value in np.ndenumerate(matrix):
        color = "white" if value > matrix.max() / 2 else "black"
        ax.text(col, row, value, ha="center", va="center", color=color)
    ax.set_title(name)
    ax.set_xticks([0, 1], ["Prediksi Tidak", "Prediksi Ya"])
    ax.set_yticks([0, 1], ["Aktual Tidak", "Aktual Ya"])
plt.tight_layout()
plt.savefig("results/confusion_matrix.png", dpi=200)
plt.close()

print("Grafik berhasil disimpan!")