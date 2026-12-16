# Klasifikasi Diabetes Mellitus Menggunakan Backpropagation Neural Network (BPNN)

Aplikasi web untuk klasifikasi status diabetes berdasarkan **Pima Indians Diabetes Database** menggunakan metode **Backpropagation Neural Network (BPNN)**. Project ini menggabungkan eksperimen model di Google Colab, backend **FastAPI**, frontend **HTML/CSS/JavaScript**, serta artefak model berbasis **NumPy dan JSON**.

Aplikasi menyediakan klasifikasi satu data pasien, prediksi massal melalui CSV, tampilan hasil eksperimen, metrik model yang terpasang, kurva loss, kurva ROC, dan referensi fitur.

> **Penting — dua kelompok hasil evaluasi:** notebook Colab membandingkan tiga konfigurasi BPNN dan memilih Model 1 berdasarkan F1-Score. Sementara itu, aplikasi lokal saat ini menjalankan artefak `app/model/model.json` dengan arsitektur 8 → 16 → 8 → 1. Metrik keduanya berbeda dan didokumentasikan secara terpisah di bawah ini.

---

## Daftar Isi

- [Tujuan Project](#tujuan-project)
- [Teknologi](#teknologi)
- [Struktur Direktori](#struktur-direktori)
- [Dataset dan Fitur](#dataset-dan-fitur)
- [Preprocessing](#preprocessing)
- [Eksperimen BPNN di Google Colab](#eksperimen-bpnn-di-google-colab)
- [Model yang Digunakan Aplikasi](#model-yang-digunakan-aplikasi)
- [Arsitektur Sistem](#arsitektur-sistem)
- [Fitur Aplikasi](#fitur-aplikasi)
- [API Endpoint](#api-endpoint)
- [Instalasi dan Menjalankan Aplikasi](#instalasi-dan-menjalankan-aplikasi)
- [Melatih Ulang dan Mengganti Model](#melatih-ulang-dan-mengganti-model)
- [Batasan dan Catatan](#batasan-dan-catatan)
- [Referensi](#referensi)

---

## Tujuan Project

Project ini bertujuan menerapkan algoritma BPNN untuk mempelajari hubungan antara sejumlah atribut klinis dan label diabetes. Model menghasilkan klasifikasi biner:

| Nilai `Outcome` | Keterangan |
|---:|---|
| `0` | Tidak Diabetes |
| `1` | Diabetes |

Project juga memperlihatkan alur machine learning secara menyeluruh, mulai dari pemuatan dataset, preprocessing, pembagian data, pelatihan jaringan saraf, evaluasi, penyimpanan bobot, hingga penggunaan model pada aplikasi web.

## Teknologi

| Teknologi | Peran |
|---|---|
| Python | Bahasa pemrograman backend dan pelatihan |
| NumPy | Operasi matriks, forward propagation, dan perhitungan bobot pada implementasi lokal |
| Pandas | Membaca dan mengolah dataset CSV |
| Scikit-learn | Pembagian dataset dan metrik evaluasi pada skrip pelatihan |
| TensorFlow/Keras | Eksperimen BPNN pada notebook Google Colab |
| FastAPI | Backend dan REST API |
| Uvicorn | Menjalankan server aplikasi |
| HTML | Struktur antarmuka |
| CSS | Tampilan responsif dan tema terang/gelap |
| JavaScript | Interaksi antarmuka, pemanggilan API, tabel, dan visualisasi SVG |
| JSON | Penyimpanan bobot, bias, parameter preprocessing, metrik, dan riwayat pelatihan |

Aplikasi web membaca bobot dari `app/model/model.json` dan melakukan inferensi menggunakan NumPy. Dengan demikian, **TensorFlow/Keras tidak diperlukan untuk menjalankan aplikasi web**. TensorFlow/Keras digunakan pada tahap eksperimen notebook.

## Struktur Direktori

Struktur repository berdasarkan file project:

```text
Projek-DataSains/
├── app/
│   ├── main.py                 # Backend FastAPI, preprocessing inferensi, dan endpoint
│   ├── train_model.py          # Pelatihan ulang BPNN menggunakan NumPy
│   ├── colab_export.py         # Helper ekspor bobot model Keras ke JSON
│   └── model/
│       └── model.json          # Bobot, bias, scaler, median, metrik, loss, dan ROC
├── web/
│   ├── index.html              # Struktur halaman dan empat menu aplikasi
│   ├── styles.css              # Styling, layout responsif, dan tema
│   └── app.js                  # Interaksi frontend dan visualisasi
├── data/
│   └── diabetes.csv            # Dataset Pima Indians Diabetes
├── colab/
│   └── *.ipynb                 # Notebook eksperimen BPNN
├── tools/
│   └── build_colab_notebook.py # Utilitas pembentukan notebook
├── requirements.txt
├── README.md
└── .gitignore
```

Folder `colab/` dapat berisi notebook eksperimen. Backend membaca output notebook `.ipynb` pertama berdasarkan urutan nama file untuk mengisi tabel hasil eksperimen pada aplikasi.

## Dataset dan Fitur

Dataset yang digunakan adalah **Pima Indians Diabetes Database**, yang berisi data klinis untuk tugas klasifikasi diabetes.

- Jumlah observasi: **768 baris**.
- Jumlah kolom: **9 kolom**.
- Fitur prediktor: **8 fitur numerik**.
- Target: **1 kolom**, yaitu `Outcome`.
- Distribusi target pada dataset: 500 data kelas `0` dan 268 data kelas `1`.

### Daftar fitur

| No. | Nama kolom | Deskripsi | Satuan | Rentang referensi |
|---:|---|---|---|---:|
| 1 | `Pregnancies` | Jumlah kehamilan | kali | 0–17 |
| 2 | `Glucose` | Glukosa plasma 2 jam pada tes toleransi glukosa oral (OGTT) | mg/dL | 0–199 |
| 3 | `BloodPressure` | Tekanan darah diastolik | mm Hg | 0–122 |
| 4 | `SkinThickness` | Ketebalan lipatan kulit trisep | mm | 0–99 |
| 5 | `Insulin` | Insulin serum 2 jam | µU/ml | 0–846 |
| 6 | `BMI` | Indeks massa tubuh | kg/m² | 0–67,1 |
| 7 | `DiabetesPedigreeFunction` | Fungsi silsilah diabetes | skor | 0,078–2,42 |
| 8 | `Age` | Usia partisipan | tahun | 21–81 |
|  | `Outcome` | Label kelas | 0 atau 1 | — |

Rentang pada tabel digunakan aplikasi sebagai rentang input yang dirujuk dari sumber metodologi yang dicantumkan pada bagian [Referensi](#referensi). Rentang ini bukan jaminan bahwa setiap nilai dalam rentang tersebut merupakan diagnosis klinis.

## Preprocessing

Preprocessing pada skrip pelatihan dan inferensi aplikasi meliputi langkah berikut.

### 1. Memisahkan fitur dan target

Delapan kolom klinis digunakan sebagai `X`, sedangkan `Outcome` digunakan sebagai `y`.

### 2. Menghapus data duplikat saat pelatihan ulang

`app/train_model.py` membaca `data/diabetes.csv` lalu menjalankan `drop_duplicates()` sebelum pemisahan data.

### 3. Membagi dataset

Data dibagi secara stratifikasi (`stratify`) dengan `random_state=42` agar proporsi kelas tetap terjaga.

| Bagian | Proporsi | Jumlah data |
|---|---:|---:|
| Training | 70% | 537 |
| Validation | 15% | 115 |
| Testing | 15% | 116 |
| **Total** | **100%** | **768** |

Pembagian dilakukan dalam dua tahap: 70% untuk training dan 30% data sementara; data sementara kemudian dibagi sama rata menjadi validation dan testing.

### 4. Menangani nilai nol yang dianggap tidak valid

Nilai `0` pada fitur berikut diperlakukan sebagai nilai yang tidak tersedia:

- `Glucose`
- `BloodPressure`
- `SkinThickness`
- `Insulin`
- `BMI`

Nilai tersebut diganti menggunakan median masing-masing fitur yang dihitung dari **data training**. Nilai `0` pada `Pregnancies` tidak diimputasi karena dapat menjadi nilai yang valid.

Pada prediksi satu data, aplikasi juga mencatat fitur mana saja yang menerima imputasi dan menampilkannya pada hasil.

### 5. Standardisasi

Skrip menghitung nilai mean dan standar deviasi dari data training setelah imputasi. Fitur kemudian distandardisasi menggunakan:

\[
z = \frac{x-\mu}{\sigma}
\]

Parameter mean dan standar deviasi disimpan di `model.json` dan digunakan kembali saat inferensi. Data validation dan testing menggunakan parameter yang sama, bukan menghitung scaler baru.

## Eksperimen BPNN di Google Colab

Notebook menggunakan TensorFlow/Keras untuk membangun dan membandingkan tiga konfigurasi jaringan saraf. Setiap model menggunakan:

- Fungsi aktivasi hidden layer: **ReLU**.
- Fungsi aktivasi output: **Sigmoid**.
- Loss function: **Binary Crossentropy**.
- Optimizer: **Stochastic Gradient Descent (SGD)**.
- Batch size: **16**.
- Threshold klasifikasi: **0,5**.
- Seed eksperimen: **42**.

### Konfigurasi eksperimen

| Model | Arsitektur | Hidden layer | Learning rate | Epoch | Batch size |
|---|---|---:|---:|---:|---:|
| Model 1 | 8 → 8 → 1 | 1 | 0,01 | 100 | 16 |
| Model 2 | 8 → 16 → 8 → 1 | 2 | 0,01 | 200 | 16 |
| Model 3 | 8 → 50 → 50 → 1 | 2 | 0,1 | 500 | 16 |

### Hasil evaluasi notebook

Hasil berikut diambil dari output notebook yang disertakan pada project. Evaluasi dilakukan pada 116 data testing.

| Model | Akurasi | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| **Model 1** | **75,00%** | 67,65% | **56,10%** | **0,6133** |
| Model 2 | 75,00% | 70,00% | 51,22% | 0,5915 |
| Model 3 | 72,41% | 62,86% | 53,66% | 0,5789 |

**Model 1 merupakan model terbaik pada eksperimen notebook berdasarkan F1-Score**, dengan konfigurasi 8 → 8 → 1.

Confusion matrix dari notebook menggunakan format Scikit-learn: baris menunjukkan kelas aktual dan kolom menunjukkan kelas prediksi.

**Model 1**

```text
                 Prediksi 0   Prediksi 1
Aktual 0              64           11
Aktual 1              18           23
```

**Model 2**

```text
                 Prediksi 0   Prediksi 1
Aktual 0              66            9
Aktual 1              20           21
```

**Model 3**

```text
                 Prediksi 0   Prediksi 1
Aktual 0              62           13
Aktual 1              19           22
```

Notebook juga menghasilkan kurva loss training dan validation, classification report, serta menyimpan model Keras terbaik ke `bpnn_diabetes.keras`.

## Model yang Digunakan Aplikasi

Model yang sedang dipakai aplikasi ditentukan oleh artefak `app/model/model.json`. Artefak yang dikirimkan bersama project menggunakan arsitektur:

<text> </text>

```text
Input          : 8 fitur
Hidden layer 1 : 16 neuron, ReLU
Hidden layer 2 : 8 neuron, ReLU
Output         : 1 neuron, Sigmoid

Arsitektur     : 8 → 16 → 8 → 1
Optimizer      : SGD
Learning rate  : 0,01
Epoch          : 200
Batch size     : 16
Threshold      : 0,50
Loss           : Binary Crossentropy
```

Bobot dan bias disimpan dalam format JSON. `app/main.py` memuat artefak tersebut dan melakukan forward propagation menggunakan operasi matriks NumPy. Karena bobot sudah tersedia, aplikasi tidak perlu melatih model setiap kali server dijalankan.

### Metrik pengujian model terpasang

Nilai berikut berasal langsung dari bagian `metrics` pada `app/model/model.json`, bukan dari tabel eksperimen Colab.

| Metrik | Nilai |
|---|---:|
| Akurasi | **76,72%** |
| Precision | **75,00%** |
| Recall | **51,22%** |
| F1-Score | **0,6087** |
| AUC | **0,8491** |
| Jumlah data testing | 116 |

Confusion matrix model terpasang (format Scikit-learn: `[[TN, FP], [FN, TP]]`):

```text
                 Prediksi 0   Prediksi 1
Aktual 0              68            7
Aktual 1              20           21
```

Dengan demikian:

- True Negative (TN) = 68
- False Positive (FP) = 7
- False Negative (FN) = 20
- True Positive (TP) = 21

**Mengapa hasil aplikasi berbeda dari eksperimen Colab?** Notebook memilih Model 1 sebagai model dengan F1-Score tertinggi, sedangkan artefak aplikasi yang tersedia menggunakan arsitektur Model 2 (8 → 16 → 8 → 1) yang dilatih melalui skrip replikasi NumPy. Keduanya memiliki proses pelatihan dan bobot masing-masing, sehingga metriknya tidak boleh digabungkan atau dianggap sebagai hasil model yang sama.

### Isi artefak `model.json`

File ini menyimpan:

- arsitektur jaringan;
- bobot (*weights*) dan bias setiap layer;
- nama fitur dan daftar fitur yang nilai nolnya diimputasi;
- median fitur untuk imputasi;
- mean dan standar deviasi untuk standardisasi;
- metrik evaluasi model;
- riwayat `train_loss` dan `val_loss`;
- titik koordinat kurva ROC (`fpr` dan `tpr`);
- keterangan sumber model.

## Arsitektur Sistem

Alur aplikasi secara ringkas:

```text
Pengguna
   |
   v
Frontend HTML + CSS + JavaScript
   |
   | HTTP request
   v
Backend FastAPI
   |
   +---- Membaca input dan memvalidasi format
   |
   +---- Imputasi nilai 0 menggunakan median training
   |
   +---- Standardisasi menggunakan mean dan std tersimpan
   |
   +---- Forward propagation BPNN (NumPy)
   |
   v
Probabilitas sigmoid
   |
   +---- Threshold >= 0,50
   |
   v
Hasil klasifikasi dan informasi prediksi
```

Pada saat aplikasi mulai dijalankan, backend membaca `app/model/model.json`, memuat fitur, parameter preprocessing, bobot, bias, metrik, dan riwayat pelatihan. Frontend meminta metadata melalui endpoint `/api/meta`.

## Fitur Aplikasi

Aplikasi menyediakan empat menu utama.

### 1. Klasifikasi

Pengguna mengisi delapan fitur klinis pada formulir. Frontend memeriksa nilai kosong dan rentang input berdasarkan metadata fitur sebelum mengirim permintaan ke backend.

Hasil yang ditampilkan meliputi:

- probabilitas prediksi diabetes dalam persen;
- label klasifikasi;
- threshold klasifikasi;
- arsitektur model;
- fitur yang nilainya diimputasi;
- nilai aktivasi 16 neuron pada hidden layer pertama.

Klasifikasi kelas dilakukan dengan threshold 0,50:

- probabilitas ≥ 0,50: **Terindikasi Diabetes**;
- probabilitas < 0,50: **Tidak Terindikasi**.

### 2. Prediksi Massal

Pengguna dapat mengunggah file CSV yang berisi delapan kolom fitur. Header yang diperlukan:

```csv
Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age
```

Backend memproses baris yang memiliki nilai numerik valid dan melewati baris yang gagal dikonversi menjadi angka. Hasil menambahkan kolom:

- `Probabilitas_Diabetes`
- `Prediksi_Outcome`
- `Label`

API mengembalikan jumlah baris yang berhasil diproses dan maksimal 100 baris hasil. Frontend menyediakan tombol untuk mengunduh hasil yang diterima dalam format CSV.

### 3. Eksperimen Model

Menu ini menyajikan:

- tabel perbandingan tiga konfigurasi eksperimen Colab;
- ringkasan model Colab dengan F1-Score tertinggi;
- metrik model yang sedang terpasang di aplikasi;
- confusion matrix untuk tiap model Colab;
- diagram arsitektur BPNN;
- kurva loss training dan validation;
- kurva ROC dan nilai AUC model terpasang.

Metrik eksperimen Colab dan metrik model terpasang ditampilkan terpisah agar tidak tertukar.

### 4. Metode & Referensi

Menu ini menampilkan nama fitur, deskripsi, satuan, dan rentang referensi. Keterangan fitur di backend merujuk pada sumber jurnal yang dicantumkan pada bagian Referensi.

### Tema antarmuka

Tombol tema pada bagian atas halaman mengubah tampilan terang dan gelap. Preferensi tema disimpan melalui `localStorage` browser. Layout juga memiliki penyesuaian untuk ukuran layar yang lebih kecil.

## API Endpoint

Backend dibuat menggunakan FastAPI. Endpoint yang tersedia:

| Method | Endpoint | Fungsi |
|---|---|---|
| `GET` | `/` | Menampilkan halaman utama aplikasi |
| `GET` | `/styles.css` | Menyajikan stylesheet |
| `GET` | `/app.js` | Menyajikan JavaScript frontend |
| `GET` | `/mobile-preview` | Menampilkan pratinjau halaman dalam ukuran iframe mobile |
| `GET` | `/api/meta` | Mengirim metadata fitur, eksperimen Colab, metrik, riwayat loss, dan sumber |
| `POST` | `/api/predict` | Mengklasifikasikan satu data input |
| `POST` | `/api/predict-batch` | Memproses file CSV untuk prediksi massal |

### Contoh request prediksi satu data

```http
POST /api/predict
Content-Type: application/json
```

```json
{
  "Pregnancies": 6,
  "Glucose": 148,
  "BloodPressure": 72,
  "SkinThickness": 35,
  "Insulin": 126,
  "BMI": 33.6,
  "DiabetesPedigreeFunction": 0.627,
  "Age": 50
}
```

Backend mengembalikan probabilitas, persentase, label, kelas numerik, daftar fitur yang diimputasi, dan nilai aktivasi hidden layer pertama.

### Contoh request prediksi massal

Endpoint `/api/predict-batch` menerima file melalui multipart form dengan nama field `file`. File harus memiliki seluruh delapan kolom fitur pada header CSV.

## Instalasi dan Menjalankan Aplikasi

### Prasyarat

- Python **3.10 atau lebih baru**.
- Git (jika mengambil project melalui repository).
- Browser modern.
- Koneksi internet untuk mengunduh dependensi saat instalasi.

### Windows — PowerShell

Clone repository dan masuk ke folder project:

```powershell
git clone <URL_REPO_GITHUB> Projek-DataSains
cd Projek-DataSains
```

Buat dan aktifkan virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Jika PowerShell menolak aktivasi karena kebijakan eksekusi, jalankan:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Instal dependensi dan jalankan aplikasi:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
python app\main.py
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

### Membuka aplikasi

Jika server berhasil dijalankan, buka browser pada:

```text
http://127.0.0.1:8501
```

Untuk menghentikan server, tekan `Ctrl + C` pada terminal.

> Folder virtual environment `.venv` tidak perlu diunggah ke repository. Setiap pengguna membuat environment masing-masing dan menginstal dependensi dari `requirements.txt`.

### Dependensi

Daftar dependensi aplikasi:

```text
fastapi
uvicorn
numpy
pandas
scikit-learn
python-multipart
```

Versi minimum yang tercantum pada `requirements.txt`:

| Paket | Versi minimum |
|---|---:|
| FastAPI | 0.110 |
| Uvicorn | 0.27 |
| NumPy | 1.24 |
| Pandas | 2.0 |
| Scikit-learn | 1.3 |
| python-multipart | 0.0.9 |

TensorFlow/Keras diperlukan untuk menjalankan ulang notebook Colab, bukan untuk menjalankan aplikasi web dengan artefak JSON yang sudah tersedia.

## Melatih Ulang dan Mengganti Model

### Melatih ulang model NumPy

Dari root direktori project, jalankan:

```bash
python app/train_model.py
```

Skrip tersebut:

1. membaca `data/diabetes.csv` dan menghapus baris duplikat;
2. membagi data menjadi training, validation, dan testing secara stratifikasi;
3. menghitung median untuk imputasi dan parameter standardisasi dari training;
4. membangun arsitektur 8 → 16 → 8 → 1;
5. melatih jaringan dengan backpropagation menggunakan NumPy;
6. mengevaluasi data testing;
7. menyimpan bobot, bias, preprocessing, metrik, loss, dan ROC ke `app/model/model.json`.

**Perhatian:** menjalankan skrip ini akan menimpa `app/model/model.json`, sehingga metrik dan bobot yang sedang digunakan aplikasi akan berubah sesuai hasil pelatihan ulang.

### Mengekspor bobot Keras dari Colab

File `app/colab_export.py` menyediakan helper `export_keras_weights(...)` untuk mengubah bobot model Keras menjadi format JSON yang dapat dibaca backend.

Alur umumnya:

1. Latih model di notebook Colab.
2. Siapkan objek model, scaler, median training, metrik evaluasi, dan riwayat loss.
3. Gunakan helper `export_keras_weights(...)` untuk membentuk artefak JSON.
4. Simpan hasilnya sebagai `model.json`.
5. Ganti file `app/model/model.json` dengan artefak tersebut.
6. Restart backend FastAPI.

Pastikan arsitektur, urutan fitur, aktivasi, dan parameter preprocessing artefak sesuai dengan model yang diekspor. Jika tidak sesuai, hasil prediksi aplikasi tidak dapat dipercaya.

## Batasan dan Catatan

- Dataset berisi 768 observasi dan tidak mewakili seluruh populasi.
- Nilai nol pada lima fitur diperlakukan sebagai data yang tidak tersedia berdasarkan asumsi preprocessing project.
- Rentang input pada antarmuka merupakan batas input yang dirujuk dari sumber fitur, bukan batas diagnosis medis.
- Metrik dihitung dari satu pembagian data testing (116 observasi); performa dapat berbeda pada pembagian data atau populasi lain.
- Recall model aplikasi sebesar 51,22% berarti masih terdapat kasus positif yang tidak terdeteksi oleh model pada data pengujian.
- Pada prediksi massal, baris yang gagal dikonversi menjadi nilai numerik dilewati oleh backend.
- Endpoint prediksi ditujukan untuk penggunaan project/demo lokal dan belum dilengkapi autentikasi, otorisasi, rate limiting, atau mekanisme deployment produksi.
- Hasil model **bukan diagnosis medis** dan tidak boleh digunakan sebagai pengganti pemeriksaan atau konsultasi tenaga kesehatan profesional.

## Referensi

- **Dataset:** Pima Indians Diabetes Database. Dataset ini dikenal sebagai dataset klasifikasi diabetes dengan delapan fitur prediktor dan satu target `Outcome`.
- **Referensi fitur dan metode:** Sultan, L. R. (2020). *Diagnosis of Type II Diabetes Based on Feed forward Neural Network Techniques*. International Journal of Research in Pharmaceutical Sciences, 11(1), 1109–1116. [https://doi.org/10.26452/ijrps.v11i1.1943](https://doi.org/10.26452/ijrps.v11i1.1943).
- **Notebook eksperimen:** notebook `.ipynb` pada folder `colab/` yang disertakan dalam repository.
