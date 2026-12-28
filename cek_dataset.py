import pandas as pd

data = pd.read_csv("Dataset/bank-full.csv", sep=";")

print("UKURAN DATASET")
print(data.shape)

print("\n5 DATA PERTAMA")
print(data.head())

print("\nDAFTAR KOLOM")
print(data.columns.tolist())

print("\nINFORMASI DATASET")
print(data.info())

print("\nJUMLAH DATA KOSONG")
print(data.isnull().sum())