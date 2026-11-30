# Heart Failure Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-006600)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-02569B)
![Status](https://img.shields.io/badge/status-selesai-brightgreen)

Klasifikasi risiko penyakit jantung dari 11 fitur klinis menggunakan dataset **Heart Failure Prediction** (918 pasien). Proyek membandingkan **6 model baseline** dengan **4 model perluasan** pada split data yang identik, dengan **recall** sebagai metrik utama karena pasien sakit yang terlewat (*false negative*) lebih berisiko daripada alarm palsu.

> **Recall tertinggi:** Random Forest — 0.931  
> **ROC-AUC tertinggi:** XGBoost — 0.951

Repository ini berisi **kode analisis dan dataset** (`heart.csv`). Laporan tidak disertakan.

## Daftar Isi

- [Dataset](#dataset)
- [Metodologi](#metodologi)
- [Hasil](#hasil)
- [Struktur Repository](#struktur-repository)
- [Instalasi](#instalasi)
- [Menjalankan Pipeline](#menjalankan-pipeline)
- [Output](#output)
- [Limitasi](#limitasi)
- [Teknologi](#teknologi)
- [Lisensi](#lisensi)
- [Author](#author)

## Dataset

Dataset mentah tersedia di repository: **`heart.csv`** (918 baris × 12 kolom, 35 KB).

Sumber asli: **Heart Failure Prediction Dataset** — https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

Dataset ini merupakan gabungan 5 dataset UCI Heart Disease (Cleveland, Hungarian, Switzerland, Long Beach VA, Stalog) pada 11 fitur yang sama, kemudian dideduplikasi menjadi 918 observasi. Lisensi: [ODbL 1.0](http://opendatacommons.org/licenses/odbl/1.0/).

**Ringkasan data**

| Item | Nilai |
|---|---|
| Jumlah baris | 918 |
| Jumlah kolom | 12 (11 fitur + 1 target) |
| Kelas positif (`HeartDisease=1`) | 508 (55.3%) |
| Kelas negatif (`HeartDisease=0`) | 410 (44.7%) |
| Missing value eksplisit | 0 |
| Duplikat | 0 |

**Deskripsi kolom**

| Kolom | Tipe | Keterangan |
|---|---|---|
| `Age` | numerik | Usia pasien (tahun) |
| `Sex` | kategorik | `M` / `F` |
| `ChestPainType` | kategorik | `TA`, `ATA`, `NAP`, `ASY` |
| `RestingBP` | numerik | Tekanan darah istirahat (mm Hg) |
| `Cholesterol` | numerik | Kolesterol serum (mm/dl) |
| `FastingBS` | biner | Gula darah puasa > 120 mg/dl (1 = ya) |
| `RestingECG` | kategorik | `Normal`, `ST`, `LVH` |
| `MaxHR` | numerik | Detak jantung maksimum |
| `ExerciseAngina` | kategorik | Angina akibat olahraga (`Y` / `N`) |
| `Oldpeak` | numerik | ST depression |
| `ST_Slope` | kategorik | `Up`, `Flat`, `Down` |
| `HeartDisease` | target | 1 = penyakit jantung, 0 = tidak |

## Metodologi

```mermaid
flowchart TD
    A[heart.csv<br/>918 x 12] --> B[Data preparation]
    B --> C[Split 80:20 stratified<br/>random_state=42]
    C --> D[6 model baseline]
    C --> E[4 model perluasan]
    D --> F[Evaluasi data uji<br/>n=184]
    E --> F
    F --> G[Tabel hasil + gambar]
```

### 1. Data preparation — `data_preparation.py`

- Nilai `0` pada `RestingBP` (1 baris) dan `Cholesterol` (172 baris) dianggap tidak valid, diubah menjadi `NaN`.
- Imputasi dengan **median per kelas target** agar distribusi tiap kelas tetap terjaga.
- Encoding: `Sex` dan `ExerciseAngina` menjadi biner; `ChestPainType`, `RestingECG`, `ST_Slope` one-hot.
- Scaling lima fitur numerik kontinu (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`) dengan `RobustScaler`, yang lebih tahan outlier daripada `StandardScaler`.
- Split 80:20 **stratified** → 734 data latih, 184 data uji, proporsi kelas terjaga.

### 2. Model baseline — `modeling.py`

Logistic Regression, KNN, SVM RBF, Decision Tree, Random Forest, dan HistGradientBoosting. Setiap model dievaluasi dengan **5-fold stratified cross-validation** pada data latih, lalu diuji sekali pada data uji.

### 3. Model perluasan — `riset_model.py`

XGBoost, LightGBM, MLP, dan AdaBoost dilatih pada split yang sama persis, sehingga perbandingan adil.

## Hasil

### Model baseline (data uji, n = 184)

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| **RandomForest** | **0.908** | **0.931** | **0.918** | 0.938 |
| LogisticRegression | 0.897 | 0.912 | 0.907 | 0.934 |
| HistGradientBoosting | 0.886 | 0.892 | 0.897 | 0.938 |
| SVM_RBF | 0.870 | 0.882 | 0.882 | 0.940 |
| KNN | 0.864 | 0.863 | 0.876 | 0.933 |
| DecisionTree | 0.793 | 0.784 | 0.808 | 0.808 |

### Model perluasan (data uji, n = 184)

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| **XGBoost** | 0.908 | 0.912 | 0.916 | **0.951** |
| AdaBoost | 0.908 | 0.902 | 0.915 | 0.946 |
| LightGBM | 0.886 | 0.902 | 0.898 | 0.941 |
| MLP | 0.864 | 0.912 | 0.882 | 0.940 |

**Interpretasi**

- **Random Forest** menangkap 95 dari 102 pasien sakit (recall 0.931), dengan 7 *false negative* dan 10 *false positive*.
- **XGBoost** memberi ranking probabilitas terbaik (AUC 0.951), tetapi recall sedikit lebih rendah (0.912; 9 *false negative*, 8 *false positive*).
- Jika tujuan utama adalah skrining awal dan meminimalkan kasus terlewat, Random Forest lebih tepat. Jika diperlukan probabilitas yang lebih terkalibrasi untuk ambang batas fleksibel, XGBoost lebih kuat.
- Fitur paling berpengaruh pada Random Forest: `ST_Slope_Up`, `ST_Slope_Flat`, `ChestPainType_ASY`, `Oldpeak`, dan `MaxHR`.

### Visualisasi

**Kurva ROC model baseline.** Semakin dekat ke sudut kiri atas, semakin baik. Random Forest dan XGBoost konsisten berada di area teratas.

<img src="assets/roc_baseline.png" alt="Kurva ROC seluruh model baseline pada data uji" width="720">

**Feature importance Random Forest.** `ST_Slope`, `ChestPainType_ASY`, `Oldpeak`, dan `MaxHR` mendominasi keputusan model.

<img src="assets/feature_importance.png" alt="Top-10 feature importance Random Forest" width="720">

**Recall baseline vs model perluasan.** Biru = baseline terbaik, merah = model perluasan. Random Forest tetap unggul tipis atas XGBoost, keduanya di atas 0.90.

<img src="assets/recall_comparison.png" alt="Perbandingan recall baseline dan model perluasan" width="720">

## Struktur Repository

```
.
├── assets/                # Gambar hasil untuk README
├── heart.csv              # Dataset mentah (918 x 12)
├── data_preparation.py    # Imputasi, encoding, scaling, split
├── modeling.py            # 6 model baseline + evaluasi + gambar
├── riset_model.py         # 4 model perluasan + evaluasi + gambar
├── requirements.txt
├── LICENSE                # Lisensi MIT untuk kode
├── DATASET_LICENSE.md     # Atribusi dataset (ODbL 1.0)
├── .gitignore
└── README.md
```

## Instalasi

Prasyarat: Python 3.10+. Dataset `heart.csv` sudah tersedia di repository.

```bash
git clone https://github.com/Ribersa/HEART-FAILURE-PREDICTION.git
cd HEART-FAILURE-PREDICTION

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Menjalankan Pipeline

Jalankan berurutan dari root repository:

```bash
python data_preparation.py
python modeling.py
python riset_model.py
```

`modeling.py` harus selesai sebelum `riset_model.py` karena skrip kedua memakai `tabel_perbandingan_model.csv` untuk grafik perbandingan recall.

## Output

| File | Isi |
|---|---|
| `heart_cleaned.csv` | Data setelah imputasi, sebelum encoding (mudah dibaca) |
| `heart_prepared.csv` | Data siap modeling (encoded + scaled) |
| `X_train.csv`, `X_test.csv` | Fitur data latih dan uji |
| `y_train.csv`, `y_test.csv` | Target data latih dan uji |
| `ringkasan_data_preparation.txt` | Ringkasan tahap persiapan |
| `tabel_perbandingan_model.csv` | Metrik 6 model baseline |
| `feature_importance_rf.csv` | Feature importance Random Forest |
| `bab4_roc.png` | Kurva ROC seluruh model baseline |
| `bab4_cm_best.png` | Confusion matrix model baseline terbaik |
| `bab4_importance.png` | Top-10 feature importance |
| `03_Gambar/riset_roc.png` | Kurva ROC 4 model perluasan |
| `03_Gambar/riset_recall_vs_baseline.png` | Recall baseline vs model perluasan |
| `04_Hasil_Tabel/tabel_riset_model.csv` | Metrik 4 model perluasan |

## Limitasi

- `RobustScaler` di-fit pada seluruh data sebelum split. Untuk data tabular ini dampaknya kecil, tetapi versi produksi sebaiknya fit scaler hanya pada data latih.
- Dataset kecil (918 baris) dan hanya memakai satu split 80:20; hasil bisa bergeser pada populasi atau rumah sakit lain.
- Hyperparameter belum dioptimasi menyeluruh dan probabilitas belum dikalibrasi.
- Belum ada model tersimpan (`.pkl`/`.joblib`) atau API inferensi; repository fokus pada eksperimen dan evaluasi.

## Teknologi

- **Python 3.10+**
- **pandas**, **NumPy** — manipulasi data
- **scikit-learn** — preprocessing, model baseline, cross-validation, metrik
- **XGBoost**, **LightGBM** — gradient boosting
- **Matplotlib** — visualisasi

## Lisensi

- **Kode** — [MIT](LICENSE). Bebas dipakai, diubah, dan didistribusikan dengan mencantumkan atribusi.
- **Dataset** — [ODbL 1.0](DATASET_LICENSE.md). Hak cipta milik penulis asli; atribusi ke [fedesoriano](https://www.kaggle.com/fedesoriano/heart-failure-prediction) dan UCI Heart Disease.

## Author

**Fattih Kuwaka Bekti** — NRP 241111005  
GitHub: [@Ribersa](https://github.com/Ribersa)
