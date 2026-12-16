# Klasifikasi Diabetes Mellitus — BPNN

Aplikasi web lokal untuk Project 3 Data Sains: mengklasifikasikan risiko diabetes pada dataset **Pima Indians Diabetes** memakai **Backpropagation Neural Network (BPNN)**.

Proyek ini memakai **FastAPI** sebagai backend dan **HTML/CSS/JavaScript** sebagai frontend. Model yang dijalankan aplikasi disimpan di `app/model/model.json`, sehingga aplikasi dapat berjalan di VSCode tanpa TensorFlow/Keras terpasang.

> Dua angka metrik sengaja dibedakan: **hasil eksperimen Colab** dan **metrik model yang benar-benar dipakai aplikasi**. Keduanya tidak dicampur.

---

## Daftar isi

- [Menjalankan proyek](#menjalankan-proyek)
- [Struktur proyek](#struktur-proyek)
- [Dataset dan preprocessing](#dataset-dan-preprocessing)
- [Eksperimen model di Colab](#eksperimen-model-di-colab)
- [Model yang dijalankan aplikasi](#model-yang-dijalankan-aplikasi)
- [Menu aplikasi](#menu-aplikasi)
- [Melatih ulang atau mengganti model](#melatih-ulang-atau-mengganti-model)
- [Sumber](#sumber)

---

## Menjalankan proyek

### Prasyarat

- Python 3.10 atau lebih baru
- Git
- Browser modern
- Koneksi internet hanya diperlukan saat `pip install` dan saat `git clone`

Folder `.venv` **tidak ikut** ketika teman Anda `git clone`, karena sudah diabaikan di `.gitignore`. Setiap komputer perlu membuat virtual environment sendiri.

### Windows — PowerShell

Jalankan dari folder tempat Anda ingin menyimpan proyek:

```powershell
git clone <URL_REPO_GITHUB> Projek-DataSains
cd Projek-DataSains

python -m venv .venv
.\.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip
pip install -r requirements.txt

python app\main.py
```

Jika baris `Activate.ps1` ditolak karena kebijakan eksekusi PowerShell, jalankan ini dulu di terminal yang sama:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

Lalu ulangi:

```powershell
.\.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
git clone <URL_REPO_GITHUB> Projek-DataSains
cd Projek-DataSains

python3 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt

python app/main.py
```

### Buka aplikasi

Setelah server berjalan, buka:

```text
http://127.0.0.1:8501
```

Untuk menghentikan server, tekan `Ctrl + C` di terminal.

Jika sudah pernah clone, cukup masuk ke folder proyek lalu aktifkan `.venv` dan jalankan:

```powershell
cd Projek-DataSains
.\.venv\Scripts\Activate.ps1
python app\main.py
```

---

## Struktur proyek

```text
Projek-DataSains/
├── app/
│   ├── main.py                 # Backend FastAPI dan endpoint prediksi
│   ├── train_model.py          # Replikasi BPNN dengan NumPy
│   ├── colab_export.py         # Helper ekspor bobot dari notebook Colab
│   └── model/
│       └── model.json          # Bobot, scaler, median, metrik, RIWAYAT loss, dan ROC
├── web/
│   ├── index.html              # Empat menu aplikasi
│   ├── styles.css              # Tema "lembar lab klinik" + dark theme
│   └── app.js                  # Logika form, tabel, prediksi, dan grafik SVG
├── data/
│   └── diabetes.csv            # Dataset Pima Indians Diabetes
├── colab/
│   └── Klasifikasi_Status_Diabetes_Menggunakan_Backpropagation_Neural_Network_(BPNN)         _pada_Dataset_Pima_Indians_Diabetes.ipynb
├── tools/
│   └── build_colab_notebook.py
├── requirements.txt
├── README.md
└── .gitignore
```

Endpoint utama:

| Endpoint | Fungsi |
|---|---|
| `GET /` | Antarmuka aplikasi |
| `GET /api/meta` | Fitur, eksperimen Colab, dan metrik model terpasang |
| `POST /api/predict` | Prediksi satu pasien |
| `POST /api/predict-batch` | Prediksi banyak baris dari CSV |

---

## Dataset dan preprocessing

Dataset: **Pima Indians Diabetes Database**, salinan publik `salihacur/diabetes` di Kaggle.

- Ukuran: **768 baris × 9 kolom**
- Kolom: 8 fitur numerik + target `Outcome`
- Distribusi target: **500 tidak diabetes**, **268 diabetes**

Fitur yang dipakai:

| Fitur | Rentang |
|---|---|
| `Pregnancies` | 0–17 |
| `Glucose` | 0–199 |
| `BloodPressure` | 0–122 |
| `SkinThickness` | 0–99 |
| `Insulin` | 0–846 |
| `BMI` | 0–67.1 |
| `DiabetesPedigreeFunction` | 0.078–2.42 |
| `Age` | 21–81 |

Nilai `0` pada `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, dan `BMI` dianggap sebagai missing value lalu diganti dengan **median dari data training**. Nilai `0` pada `Pregnancies` tetap valid.

Pembagian data memakai `random_state=42` dan stratifikasi:

| Split | Jumlah |
|---|---:|
| Training | 537 |
| Validation | 115 |
| Testing | 116 |

`StandardScaler` hanya di-fit pada data training, lalu diterapkan ke data validation dan testing.

---

## Eksperimen model di Colab

Notebook: [Google Colab — BPNN Pima Indians](https://colab.research.google.com/drive/1vgYBkCl3oQ4zpYW1RDPUMhHPEqu21ieB)

Semua model memakai:

- Hidden layer: **ReLU**
- Output: **sigmoid**
- Loss: **binary cross-entropy**
- Optimizer: **SGD**
- Batch size: **16**

Hasil aktual dari notebook:

| Model | Arsitektur | Hidden Node | LR | Epoch | Akurasi | Precision | Recall | F1 | Confusion Matrix |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| **Model 1** | **8 → 8 → 1** | **8** | **0,01** | **100** | **76,72%** | **71,88%** | **56,10%** | **0,6301** | `[[66, 9], [18, 23]]` |
| Model 2 | 8 → 16 → 8 → 1 | 16–8 | 0,01 | 200 | 76,72% | 73,33% | 53,66% | 0,6197 | `[[67, 8], [19, 22]]` |
| Model 3 | 8 → 50 → 50 → 1 | 50–50 | 0,1 | 500 | 71,55% | 61,76% | 51,22% | 0,5600 | `[[62, 13], [20, 21]]` |

Model terbaik berdasarkan F1 adalah **Model 1**.

Format confusion matrix di tabel dan aplikasi adalah:

```text
TP | FN
FP | TN
```

Nilai Model 1:

```text
TP 23 | FN 18
FP  9 | TN 66
```

Menu **Eksperimen Model** menampilkan tiga confusion matrix tersebut untuk Model 1, Model 2, dan Model 3.

Notebook sudah menggunakan `tf.keras.utils.set_random_seed(42)` di dalam loop sebelum `build_bpnn()`, sehingga hasil antar-run konsisten. Seed juga dicantumkan di laporan.

Aplikasi tidak menyimpan angka eksperimen secara hardcode. `app/main.py` membaca metrik dan confusion matrix langsung dari output notebook di folder `colab/`. Setelah menjalankan ulang Colab, simpan notebook hasil run ke folder `colab/` dengan nama yang sama, lalu restart aplikasi agar angka dan model terbaik ikut berubah otomatis.

Pesan `tf.function retracing` yang muncul di Colab adalah peringatan kinerja TensorFlow, bukan error.

---

## Model yang dijalankan aplikasi

Aplikasi lokal tidak memuat file `.keras`. Yang dipakai adalah replikasi Numerik/NumPy dari arsitektur Model 2:

```text
8 → 16 → 8 → 1
ReLU, ReLU, sigmoid
SGD lr 0,01
200 epoch
batch 16
```

Metrik uji model yang sebenarnya berjalan di aplikasi:

| Metrik | Nilai |
|---|---:|
| Akurasi | 76,72% |
| Precision | 75,00% |
| Recall | 51,22% |
| F1-Score | 0,6087 |
| AUC | 0,8491 |

Confusion matrix model terpasang di aplikasi:

```text
[[68   7]
 [20  21]]
```

Angka ini berbeda dari Colab karena aplikasi memakai replikasi NumPy dengan bobot yang dihasilkan secara lokal. Karena itu, jangan menganggap **76,72% / 0,6301** (eksperimen Colab Model 1) sebagai metrik model bawaan aplikasi. Aplikasi menampilkan keduanya secara terpisah.

File `app/model/model.json` juga menyimpan:

- bobot dan bias tiap layer,
- parameter scaler (`mean`, `std`),
- median untuk kolom bertanda 0,
- metrik uji,
- riwayat `train_loss` dan `val_loss` sebanyak 200 epoch,
- kurva ROC untuk model terpasang.

---

## Menu aplikasi

1. **Klasifikasi**  
   Isi delapan fitur klinis. Aplikasi menampilkan probabilitas diabetes, status, fitur yang diganti median, dan aktivasi 16 neuron hidden pertama.

2. **Prediksi Massal**  
   Unggah CSV dengan header persis:

   ```text
   Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age
   ```

   Aplikasi menambahkan kolom `Probabilitas_Diabetes`, `Prediksi_Outcome`, dan `Label`, lalu menyediakan hasil untuk diunduh. Maksimal 100 baris dikembalikan di tampilan.

3. **Eksperimen Model**  
   Menampilkan tiga konfigurasi eksperimen Colab, ringkasan model terbaik, metrik model terpasang, confusion matrix Colab, diagram arsitektur, kurva loss, dan kurva ROC.

4. **Metode & Referensi**  
   Menampilkan deskripsi, satuan, dan rentang kedelapan fitur dari satu jurnal yang sama.

Tombol matahari/bulan di kanan atas mengganti tema terang dan gelap. Pilihan tema disimpan di browser.

---

## Melatih ulang atau mengganti model

### Replikasi lokal

Untuk membangun ulang `app/model/model.json` memakai skrip NumPy:

```bash
python app/train_model.py
```

Perintah ini akan menimpa artefak model lokal. Jalankan hanya jika Anda ingin mengulang pelatihan replikasi.

### Memakai bobot Keras dari Colab

Jika ingin aplikasi memakai bobot model Keras yang benar-benar dilatih di Colab:

1. Buka notebook Colab setelah model terbaik dilatih.
2. Tempelkan fungsi dari `app/colab_export.py`.
3. Panggil `export_keras_weights(...)` dengan `metrics`, `history`, dan `roc` dari hasil Colab Anda.
4. Unduh `model.json` yang dihasilkan.
5. Timpa `app/model/model.json` di proyek ini.
6. Jalankan ulang `python app\main.py`.

Dengan begitu, metrik dan grafik di aplikasi mengikuti model Keras tersebut.

---

## Sumber

- **Dataset:** Pima Indians Diabetes Database, NIDDK; salinan publik: `salihacur/diabetes` di Kaggle.
- **Fitur dan metode BPNN:** Sultan, L. R. (2020). *Diagnosis of Type II Diabetes Based on Feed forward Neural Network Techniques*. International Journal of Research in Pharmaceutical Sciences, 11(1), 1109–1116. DOI: [10.26452/ijrps.v11i1.1943](https://doi.org/10.26452/ijrps.v11i1.1943).
- **Notebook pemodelan:** [Google Colab](https://colab.research.google.com/drive/1vgYBkCl3oQ4zpYW1RDPUMhHPEqu21ieB).
