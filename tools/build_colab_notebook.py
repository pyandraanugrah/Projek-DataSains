"""Build a clean Colab notebook from the project's Colab source cells."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text.strip().splitlines(True)})

def code(text):
    cells.append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.strip("\n").splitlines(True),
    })

md("""
# Project 3 Data Sains — Klasifikasi Diabetes Mellitus dengan BPNN

Notebook ini adalah source code pemodelan (Google Colab). Dataset: Pima Indians Diabetes.
Seluruh fitur bersumber dari satu jurnal: Naz & Ahuja (2020), *Journal of Diabetes & Metabolic Disorders* 19:391–403.

Jalankan sel dari atas ke bawah. Sel terakhir adalah aplikasi Gradio; versi aplikasi web lokal ada di folder `app/` dan `web/`.
""")

code("""
from google.colab import files
uploaded = files.upload()   # pilih diabetes.csv
""")

code("""
## Import Library Dan Seed
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report,
                             accuracy_score, precision_score, recall_score, f1_score)

np.random.seed(42)
tf.random.set_seed(42)
""")

code("""
## Load Dan EDA
df = pd.read_csv('diabetes.csv')

print("Ukuran:", df.shape)
print(df.head())
print(df.info())
print(df['Outcome'].value_counts())      # 0 → 500, 1 → 268
print("Jumlah nol per kolom:\\n", (df == 0).sum())
""")

code("""
## Preprocessing
med_cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']

# 0 → NaN → median
df[med_cols] = df[med_cols].replace(0, np.nan)
median_values = df[med_cols].median().values
df[med_cols] = df[med_cols].fillna(df[med_cols].median())

print("Cek missing:", df.isna().sum().sum())
print("Cek duplikat:", df.duplicated().sum())

X = df.drop('Outcome', axis=1)
y = df['Outcome']
""")

code("""
## Split Data 70/15/15
X_train, X_tmp, y_train, y_tmp = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y)             # 70%
X_val, X_test, y_val, y_test = train_test_split(
    X_tmp, y_tmp, test_size=0.50, random_state=42, stratify=y_tmp) # 15% + 15%

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)   # fit HANYA di training (anti data leakage)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

print(len(X_train_s), len(X_val_s), len(X_test_s))   # 537 115 116
""")

code("""
## Arsitektur BPNN
def build_bpnn(hidden_units, learning_rate):
    model = keras.Sequential()
    model.add(layers.Input(shape=(8,)))                 # 8 neuron input
    for u in hidden_units:
        model.add(layers.Dense(u, activation='relu'))   # hidden layer
    model.add(layers.Dense(1, activation='sigmoid'))    # 1 neuron output
    model.compile(
        optimizer=keras.optimizers.SGD(learning_rate=learning_rate),
        loss='binary_crossentropy',
        metrics=['accuracy'])
    return model
""")

code("""
## 3 Eksperimen Konfigurasi
# Catatan: peringatan "tf.function retracing" muncul karena predict() dipanggil
# berulang pada model yang dibuat di dalam loop. Itu peringatan kinerja, bukan
# error; nilai metrik tetap valid. Agar angka reproducible antar-run, tambahkan
# tf.keras.utils.set_random_seed(42) tepat sebelum build_bpnn di dalam loop,
# lalu cantumkan seed tersebut di laporan.
configs = [
    ("Model 1", [8],     0.01, 100),
    ("Model 2", [16, 8], 0.01, 200),
    ("Model 3", [50, 50], 0.1, 500),   # konfigurasi Naz & Ahuja (2020)
]

models, histories, results = {}, {}, {}

for name, units, lr, epoch in configs:
    m = build_bpnn(units, lr)
    h = m.fit(X_train_s, y_train,
              epochs=epoch, batch_size=16,
              validation_data=(X_val_s, y_val), verbose=0)
    y_pred = (m.predict(X_test_s, verbose=0) > 0.5).astype(int).ravel()

    models[name], histories[name] = m, h.history
    results[name] = {
        "Akurasi": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
    }
    print(f"{name}: {results[name]}")
    print(f"Confusion Matrix {name} (baris=aktual 0/1, kolom=prediksi 0/1):")
    print(confusion_matrix(y_test, y_pred))
""")

code("""
## Grafik, Evaluasi, Confusion Matrix, Simpan Model
comparison = pd.DataFrame(results).T.round(4)
print(comparison)

best = comparison['F1'].idxmax()
print("Model terbaik:", best)

for name, h in histories.items():
    plt.plot(h['loss'], label=f"{name} train")
    plt.plot(h['val_loss'], linestyle='--', label=f"{name} val")
plt.xlabel('Epoch'); plt.ylabel('Loss'); plt.legend(); plt.show()

y_pred_best = (models[best].predict(X_test_s, verbose=0) > 0.5).astype(int).ravel()
print(confusion_matrix(y_test, y_pred_best))
print(classification_report(y_test, y_pred_best,
                            target_names=['Tidak Diabetes', 'Diabetes']))

models[best].save('bpnn_diabetes.keras')
""")

code("""
## Aplikasi Sederhana Dengan Gradio (rentang sesuai Tabel 1 jurnal)
!pip install -q gradio
import gradio as gr

RANGES = {
    "Pregnancies": (0, 17), "Glucose": (0, 199),
    "BloodPressure": (0, 122), "SkinThickness": (0, 99),
    "Insulin": (0, 846), "BMI": (0, 67.1),
    "DiabetesPedigreeFunction": (0.078, 2.42), "Age": (21, 81),
}

def prediksi(preg, glu, bp, skin, ins, bmi, dpf, age):
    arr = np.array([[preg, glu, bp, skin, ins, bmi, dpf, age]], dtype=float)
    arr[:, [1, 2, 3, 4, 5]] = np.where(arr[:, [1, 2, 3, 4, 5]] == 0,
                                       median_values, arr[:, [1, 2, 3, 4, 5]])
    prob = models[best].predict(scaler.transform(arr), verbose=0)[0][0]
    return {"Tidak Diabetes": float(1 - prob), "Diabetes": float(prob)}

demo = gr.Interface(
    fn=prediksi,
    inputs=[
        gr.Slider(*RANGES["Pregnancies"], step=1, label="Pregnancies"),
        gr.Slider(*RANGES["Glucose"], step=1, label="Glucose"),
        gr.Slider(*RANGES["BloodPressure"], step=1, label="BloodPressure"),
        gr.Slider(*RANGES["SkinThickness"], step=1, label="SkinThickness"),
        gr.Slider(*RANGES["Insulin"], step=1, label="Insulin"),
        gr.Slider(*RANGES["BMI"], step=0.1, label="BMI"),
        gr.Slider(*RANGES["DiabetesPedigreeFunction"], step=0.001, label="DPF"),
        gr.Slider(*RANGES["Age"], step=1, label="Age"),
    ],
    outputs=gr.Label(num_top_classes=2),
    title="Klasifikasi Diabetes Mellitus — BPNN",
    description=("Model: BPNN 8-16-8-1, SGD, 200 epoch. "
                 "Sumber fitur: Naz & Ahuja (2020). Dataset: Pima Indians."),
)
demo.launch(share=True)
""")

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "colab": {"provenance": []},
    },
    "cells": cells,
}

out = ROOT / "colab" / "bpnn_diabetes_colab.ipynb"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("written", out, "cells", len(cells))
