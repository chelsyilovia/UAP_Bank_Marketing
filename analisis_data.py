
import pandas as pd
import matplotlib.pyplot as plt

# Membaca dataset
data = pd.read_csv("Dataset/bank-full.csv", sep=";")

print("JUMLAH TARGET PREDIKSI")
print(data["y"].value_counts())

print("\nPERSENTASE TARGET")
print(data["y"].value_counts(normalize=True) * 100)

# Grafik distribusi target
data["y"].value_counts().plot(
    kind="bar",
    title="Distribusi Target Berlangganan Deposito"
)

plt.xlabel("Keputusan Nasabah")
plt.ylabel("Jumlah Nasabah")
plt.xticks(rotation=0)
plt.tight_layout()
plt.savefig("distribusi_target.png")
plt.show()

print("\nANALISIS DATA SELESAI")
