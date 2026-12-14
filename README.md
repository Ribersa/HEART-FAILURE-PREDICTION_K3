# Heart Failure Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-006600)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-02569B)
![Status](https://img.shields.io/badge/status-selesai-brightgreen)

Klasifikasi risiko penyakit jantung dari 11 fitur klinis menggunakan dataset **Heart Failure Prediction** (918 pasien). Proyek membandingkan **5 model kandidat** dengan **recall** sebagai metrik utama karena pasien sakit yang terlewat (*false negative*) lebih berisiko daripada alarm palsu. Semua angka di README ini berasal dari `artifacts/metrics_summary.json` hasil `train.py`.

> **Model terpilih:** Random Forest, threshold skrining OOF 0.38  
> **Test set (n = 184) pada ambang 0.50:** Accuracy 0.8913, Recall 0.9314, F1 0.9048, ROC-AUC 0.9273  
> **Test set pada ambang OOF 0.38:** Recall 0.9412, ROC-AUC 0.9273

Repository ini berisi **kode analisis, dataset** (`heart.csv`), dan **aplikasi skrining Streamlit**. Laporan tidak disertakan.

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
| `RestingBP` | numerik | Tekanan darah sistolik saat istirahat (mm Hg) |
| `Cholesterol` | numerik | Kolesterol serum (mm/dl) |
| `FastingBS` | biner | Gula darah puasa > 120 mg/dl (1 = ya) |
| `RestingECG` | kategorik | `Normal`, `ST`, `LVH` |
| `MaxHR` | numerik | Detak jantung maksimum |
| `ExerciseAngina` | kategorik | Angina akibat olahraga (`Y` / `N`) |
| `Oldpeak` | numerik | ST depression |
| `ST_Slope` | kategorik | `Up`, `Flat`, `Down` |
| `HeartDisease` | target | 1 = penyakit jantung, 0 = tidak |

**Catatan tekanan darah.** `RestingBP` adalah tekanan darah **sistolik**. Dataset tidak memuat tekanan darah diastolik, jadi aplikasi hanya meminta diastolik sebagai konteks klinis dan tidak memasukkannya ke model. Lihat bagian [Limitasi](#limitasi).

## Metodologi

```mermaid
flowchart TD
    A[heart.csv<br/>918 x 12] --> B[0 menjadi NaN<br/>stateless]
    B --> C[Split 80:20 stratified<br/>random_state=42]
    C --> D[5 model kandidat<br/>5-fold CV + OOF]
    D --> E[Model + threshold final<br/>fit pada X_train]
    E --> F[Evaluasi sekali<br/>test set n=184]
```

### 1. Kontrak data — `src/schema.py`

- Definisi 11 fitur mentah, kategori valid, dan rentang klinis menjadi satu sumber kebenaran untuk training dan inference.
- Nilai `0` pada `RestingBP` (1 baris) dan `Cholesterol` (172 baris) dianggap tidak valid secara fisiologis, diubah menjadi `NaN`. Transformasi ini *stateless* (tidak belajar dari data lain), jadi aman dijalankan sebelum split.

### 2. Pipeline bebas leakage — `src/pipeline.py`

Seluruh transformasi *stateful* hanya di-fit pada data latih di dalam `sklearn.pipeline.Pipeline`:

- Imputasi median untuk fitur numerik dan modus untuk fitur kategorik dan biner, **tanpa memakai kolom target**.
- `RobustScaler` pada lima fitur numerik kontinu (`Age`, `RestingBP`, `Cholesterol`, `MaxHR`, `Oldpeak`).
- One-hot encoding untuk `ChestPainType`, `RestingECG`, dan `ST_Slope` dengan `handle_unknown="ignore"`.
- Split 80:20 **stratified**, `random_state=42` → 734 data latih, 184 data uji.

### 3. Seleksi model dan threshold — `train.py`

Lima kandidat (RandomForest, HistGradientBoosting, LogisticRegression, XGBoost, LightGBM) dievaluasi dengan 5-fold stratified cross-validation pada data latih saja. Pemenang dipilih dari ROC-AUC CV tertinggi. Threshold skrining dipilih dari probabilitas *out-of-fold* dengan syarat recall >= 0.90 dan F1 tertinggi. Test set terkunci dan hanya dievaluasi satu kali pada pipeline final.

Script eksperimen lama (`data_preparation.py`, `modeling.py`, `riset_model.py`) diarsipkan di [`legacy/`](legacy/README.md). Skrip tersebut mengimputasi dengan median per kelas target sehingga membocorkan label, dan angkanya tidak lagi dipakai.

## Hasil

### Leaderboard 5-fold cross-validation (data latih, n = 734)

| Model | CV ROC-AUC | Recall (0.50) | Accuracy (0.50) | Threshold OOF | Recall (OOF) | Precision (OOF) | F1 (OOF) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **RandomForest** | **0.9275** | 0.8892 | 0.8501 | **0.38** | **0.9483** | 0.8226 | 0.8810 |
| XGBoost | 0.9244 | 0.8621 | 0.8569 | 0.32 | 0.9409 | 0.8489 | 0.8925 |
| LightGBM | 0.9239 | 0.8916 | 0.8651 | 0.38 | 0.9286 | 0.8510 | 0.8881 |
| HistGradientBoosting | 0.9219 | 0.9015 | 0.8733 | 0.36 | 0.9310 | 0.8475 | 0.8873 |
| LogisticRegression | 0.9186 | 0.8670 | 0.8474 | 0.31 | 0.9458 | 0.8136 | 0.8747 |

### Evaluasi test set terkunci (n = 184) — RandomForest

| Mode ambang | Accuracy | Precision | Recall | F1 | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default (0.50) | 0.8913 | 0.8796 | 0.9314 | 0.9048 | 0.9273 | 7 | 13 |
| Skrining OOF (0.38) | 0.8641 | 0.8348 | 0.9412 | 0.8848 | 0.9273 | 6 | 19 |

**Interpretasi**

- **Random Forest** menangkap 95 dari 102 pasien sakit pada ambang default 0.50 (recall 0.9314), dengan 7 *false negative* dan 13 *false positive*. Pada ambang skrining OOF 0.38, recall naik menjadi 0.9412 (96 dari 102) dengan 6 *false negative* sebagai harga dari 19 *false positive*.
- Selisih ROC-AUC CV antara RandomForest (0.9275) dan XGBoost (0.9244) kecil; keunggulan RandomForest berada pada recall OOF tertinggi (0.9483) di kelompok kandidat ini.
- Fitur paling berpengaruh pada RandomForest: `ST_Slope` (0.3086), `ChestPainType` (0.1420), `ExerciseAngina` (0.1190), `Oldpeak` (0.0846), dan `MaxHR` (0.0812).

## Struktur Repository

```
.
├── src/
│   ├── schema.py          # Kontrak fitur, rentang validasi, aturan 0 -> NaN
│   ├── pipeline.py        # Preprocessing bebas leakage, CV, threshold OOF
│   └── inference.py       # Pemuatan bundle dan klasifikasi risiko
├── tests/                 # Pengujian skema, pipeline, inferensi, aplikasi
├── artifacts/
│   ├── metrics_summary.json   # Metrik resmi hasil train.py
│   └── model_bundle.joblib    # Dibuat oleh train.py (tidak di-commit)
├── app.py                 # Aplikasi Streamlit skrining risiko
├── train.py               # Training offline bebas leakage
├── heart.csv              # Dataset mentah (918 x 12)
├── legacy/                # Arsip skrip lama (membocorkan label), jangan dipakai
├── requirements.txt
├── pyproject.toml         # Konfigurasi pytest (testpaths, pythonpath)
├── .github/workflows/ci.yml   # CI: install, train, test
├── LICENSE                # Lisensi MIT untuk kode
├── DATASET_LICENSE.md     # Atribusi dataset (ODbL 1.0)
├── .gitignore
└── README.md
```

## Instalasi

Prasyarat: Python 3.10+. Dataset `heart.csv` sudah tersedia di repository.

```bash
git clone https://github.com/Ribersa/HEART-FAILURE-PREDICTION_K3.git
cd HEART-FAILURE-PREDICTION_K3

python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

## Menjalankan Pipeline

Jalankan dari root repository:

```bash
python train.py            # latih model, tulis artifacts/
streamlit run app.py       # aplikasi skrining dua tab
python -m pytest -q        # pengujian otomatis
```

`train.py` harus dijalankan sekali sebelum `app.py` agar
`artifacts/model_bundle.joblib` tersedia. Jika xgboost atau lightgbm tidak
terinstal, kandidat tersebut dilewati dan dicatat pada `skipped_models`
di `artifacts/metrics_summary.json`.

## Output

| File | Isi |
|---|---|
| `artifacts/model_bundle.joblib` | Pipeline final, threshold OOF, metrik test, leaderboard CV, kepentingan fitur, median latih |
| `artifacts/metrics_summary.json` | Ringkasan bundle yang sama dalam format JSON, sumber angka README dan aplikasi |

## Limitasi

- **Tekanan darah diastolik belum menjadi fitur model.** `heart.csv` hanya memuat `RestingBP` (sistolik); aplikasi menerima sistolik dan diastolik, tetapi hanya sistolik yang masuk model. Untuk menjadikan diastolik fitur, proyek membutuhkan dataset yang memuat kolom diastolik asli. Tindak lanjut yang disarankan: buka issue GitHub berjudul "Tambah fitur tekanan darah diastolik: data latih belum memuat DBP" dan hubungi **Makoto_TU** untuk memastikan apakah kelompok memiliki data diastolik asli. Tanpa data tersebut, nilai diastolik tidak boleh dibuat sintetis hanya dari `RestingBP`.
- Dataset kecil (918 baris) dan hanya memakai satu split 80:20; hasil bisa bergeser pada populasi atau rumah sakit lain.
- Hyperparameter belum dioptimasi menyeluruh dan probabilitas belum dikalibrasi.
- Kelima kandidat dipilih dengan cross-validation pada data latih; test set dipakai sekali sehingga selisih kecil antar model (misalnya ROC-AUC CV 0.9275 vs 0.9244) tidak boleh dibaca sebagai keunggulan yang pasti.

## Teknologi

- **Python 3.10+**
- **pandas**, **NumPy** — manipulasi data
- **scikit-learn** — preprocessing, model kandidat, cross-validation, metrik
- **XGBoost**, **LightGBM** — gradient boosting
- **Streamlit** — aplikasi skrining
- **Matplotlib** — visualisasi pada tab evaluasi

## Lisensi

- **Kode** — [MIT](LICENSE). Bebas dipakai, diubah, dan didistribusikan dengan mencantumkan atribusi.
- **Dataset** — [ODbL 1.0](DATASET_LICENSE.md). Hak cipta milik penulis asli; atribusi ke [fedesoriano](https://www.kaggle.com/fedesoriano/heart-failure-prediction) dan UCI Heart Disease.

## Author

**Fattih Kuwaka Bekti** — NRP 241111005  
GitHub: [@Ribersa](https://github.com/Ribersa)
