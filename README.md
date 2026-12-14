# Heart Failure Prediction

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-1.49%2B-FF4B4B?logo=streamlit&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-006600)
![LightGBM](https://img.shields.io/badge/LightGBM-4.0%2B-02569B)
![MIT](https://img.shields.io/badge/license-MIT-blue)

MVP skrining risiko penyakit jantung berbasis **11 parameter klinis**. Repository berisi dua lapisan:

1. **Pipeline ML bebas leakage** (`train.py`, `src/`) yang memilih model dan ambang keputusan hanya dari data latih.
2. **Aplikasi web Streamlit** (`app.py`) untuk skrining pasien dan evaluasi model.

> **Model aktif:** RandomForest  
> **Recall test:** 0.9412 pada ambang OOF 0.38 (6 kasus terlewat dari 102 pasien sakit)  
> **ROC-AUC test:** 0.9273

Repository ini berisi **kode dan dataset** (`heart.csv`). Laporan tidak disertakan.

## Daftar Isi

- [Fitur Aplikasi](#fitur-aplikasi)
- [Dataset](#dataset)
- [Arsitektur](#arsitektur)
- [Pipeline ML](#pipeline-ml)
- [Hasil](#hasil)
- [Struktur Repository](#struktur-repository)
- [Instalasi](#instalasi)
- [Menjalankan](#menjalankan)
- [Test](#test)
- [Output](#output)
- [Arsip Riset](#arsip-riset)
- [Limitasi](#limitasi)
- [Lisensi](#lisensi)
- [Author](#author)

## Fitur Aplikasi

Aplikasi Streamlit punya dua tab:

**Skrining Pasien**
- Form 11 parameter klinis dalam bahasa Indonesia.
- Checkbox “belum ada data” untuk `RestingBP` dan `Cholesterol`; nilai kosong diimputasi median data latih dan catatan imputasi ditampilkan.
- Validasi tipe, kategori, dan rentang klinis sebelum inferensi. Input tidak valid menghasilkan pesan spesifik.
- Panel keputusan berisi probabilitas, ambang aktif, lima faktor paling berpengaruh, dan disclaimer klinis.

| Pita risiko | Aturan |
|---|---|
| **Risiko Tinggi** | `p >= 0.38` |
| **Perlu Pemantauan** | `0.23 <= p < 0.38` |
| **Risiko Rendah** | `p < 0.23` |

**Evaluasi Model**
- Leaderboard 5-fold cross-validation pada data latih.
- Metrik test set terkunci (`n=184`) untuk ambang default 0.50 dan ambang OOF 0.38.
- Grafik feature importance 11 fitur klinis.

> Hasil aplikasi adalah dukungan skrining awal, bukan diagnosis medis.

## Dataset

Dataset mentah tersedia di repository: **`heart.csv`** (918 baris × 12 kolom).

Sumber asli: **Heart Failure Prediction Dataset** — https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

Gabungan 5 dataset UCI Heart Disease (Cleveland, Hungarian, Switzerland, Long Beach VA, Stalog) pada 11 fitur yang sama, lalu dideduplikasi menjadi 918 observasi. Lisensi: [ODbL 1.0](DATASET_LICENSE.md).

| Item | Nilai |
|---|---|
| Jumlah baris | 918 |
| Jumlah kolom | 12 (11 fitur + 1 target) |
| Kelas positif (`HeartDisease=1`) | 508 (55.3%) |
| Kelas negatif (`HeartDisease=0`) | 410 (44.7%) |
| Missing value eksplisit | 0 |
| Duplikat | 0 |

| Kolom | Tipe | Keterangan |
|---|---|---|
| `Age` | numerik | Usia pasien (tahun) |
| `Sex` | kategorik | `M` / `F` |
| `ChestPainType` | kategorik | `TA`, `ATA`, `NAP`, `ASY` |
| `RestingBP` | numerik | Tekanan darah istirahat (mm Hg) |
| `Cholesterol` | numerik | Kolesterol serum (mg/dl) |
| `FastingBS` | biner | Gula darah puasa > 120 mg/dl (1 = ya) |
| `RestingECG` | kategorik | `Normal`, `ST`, `LVH` |
| `MaxHR` | numerik | Detak jantung maksimum |
| `ExerciseAngina` | kategorik | Angina akibat olahraga (`Y` / `N`) |
| `Oldpeak` | numerik | ST depression |
| `ST_Slope` | kategorik | `Up`, `Flat`, `Down` |
| `HeartDisease` | target | 1 = penyakit jantung, 0 = tidak |

## Arsitektur

```mermaid
flowchart TD
    A[heart.csv<br/>918 x 12] --> B[train.py]
    B --> C[Split 80:20 stratified<br/>random_state=42]
    C --> D[5-fold CV<br/>preprocessing + kandidat model]
    D --> E[Pilih model<br/>CV ROC-AUC tertinggi]
    D --> F[Threshold OOF<br/>recall >= 0.90, maksimalkan F1]
    E --> G[Fit pipeline final]
    F --> G
    G --> H[Test set terkunci<br/>n=184, evaluasi sekali]
    G --> I[artifacts/model_bundle.joblib]
    H --> J[artifacts/metrics_summary.json]
    I --> K[app.py<br/>Streamlit]
    J --> K
```

Modul:

| File | Tanggung jawab |
|---|---|
| `src/schema.py` | Kontrak 11 fitur, kategori valid, batas klinis, validasi input, konversi `0 -> NaN` |
| `src/pipeline.py` | Preprocessor leakage-safe, kandidat model, CV, pemilihan threshold OOF, feature importance |
| `src/inference.py` | Loader bundle, klasifikasi 3 pita risiko, inferensi pasien |
| `train.py` | CLI training, evaluasi test, penulisan artefak |
| `app.py` | Antarmuka Streamlit 2 tab |

## Pipeline ML

**Preprocessing tanpa leakage**

- `0` pada `RestingBP` dan `Cholesterol` dianggap tidak valid, diubah menjadi `NaN` (transformasi stateless, aman sebelum split).
- Split 80:20 **stratified** (`random_state=42`) → 734 data latih, 184 data uji.
- Imputasi, one-hot encoding, dan `RobustScaler` berada di dalam `Pipeline`/`ColumnTransformer`, sehingga hanya di-fit pada data latih di setiap fold CV.
- `X_test` terkunci dan hanya dievaluasi sekali oleh pipeline final.

**Pemilihan model dan ambang**

- Kandidat: RandomForest, HistGradientBoosting, LogisticRegression, XGBoost, LightGBM.
- Pemenang dipilih dari **5-fold stratified CV ROC-AUC** pada data latih (tie-break: recall OOF).
- Ambang keputusan dicari dari **prediksi out-of-fold**: syarat `recall >= 0.90`, lalu maksimalkan F1.
- Hasil: **RandomForest**, ambang **0.38**.

## Hasil

### Cross-validation 5-fold (data latih)

| Model | CV ROC-AUC | Recall @0.50 | Threshold OOF | Recall OOF | Precision OOF | F1 OOF |
|---|---:|---:|---:|---:|---:|---:|
| **RandomForest** | **0.9275** | 0.8892 | **0.38** | **0.9483** | 0.8226 | 0.8810 |
| XGBoost | 0.9244 | 0.8621 | 0.32 | 0.9409 | 0.8489 | 0.8925 |
| LightGBM | 0.9239 | 0.8916 | 0.38 | 0.9286 | 0.8510 | 0.8881 |
| HistGradientBoosting | 0.9219 | 0.9015 | 0.36 | 0.9310 | 0.8475 | 0.8873 |
| LogisticRegression | 0.9186 | 0.8670 | 0.31 | 0.9458 | 0.8136 | 0.8747 |

<img src="assets/model_comparison.png" alt="Perbandingan CV ROC-AUC dan recall OOF lima model" width="760">

### Test set terkunci (`n=184`)

| Ambang | Accuracy | Precision | Recall | F1 | ROC-AUC | FN | FP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Default 0.50 | **0.8913** | **0.8796** | 0.9314 | **0.9048** | 0.9273 | 7 | 13 |
| OOF 0.38 (skrining) | 0.8641 | 0.8348 | **0.9412** | 0.8848 | 0.9273 | **6** | 19 |

<img src="assets/threshold_tradeoff.png" alt="Trade-off metrik pada ambang default dan ambang OOF" width="760">

Ambang 0.38 menaikkan recall dari 0.9314 ke 0.9412: satu kasus sakit tambahan tertangkap, dengan konsekuensi 6 alarm palsu tambahan. Untuk skrining awal, trade-off ini disengaja.

### Feature importance

Lima fitur teratas pada model aktif:

| Fitur | Bobot |
|---|---:|
| `ST_Slope` | 30.9% |
| `ChestPainType` | 14.2% |
| `ExerciseAngina` | 11.9% |
| `Oldpeak` | 8.5% |
| `MaxHR` | 8.1% |

<img src="assets/feature_importance.png" alt="Feature importance 11 fitur klinis pada model aktif" width="760">

## Struktur Repository

```
.
├── app.py                         # Aplikasi Streamlit 2 tab
├── train.py                       # Training, evaluasi, penulisan artefak
├── src/
│   ├── schema.py                  # Kontrak fitur + validasi input
│   ├── pipeline.py                # Preprocessing, CV, threshold OOF
│   └── inference.py               # Loader bundle + inferensi pasien
├── tests/                         # Unit + smoke test (pytest)
├── artifacts/
│   └── metrics_summary.json       # Ringkasan metrik (model_bundle.joblib di-ignore)
├── assets/                        # Gambar untuk README + font (font di-ignore)
├── heart.csv                      # Dataset mentah 918 x 12
├── requirements.txt
├── .streamlit/config.toml         # Tema klinis terang
├── legacy/                        # Arsip pipeline lama (target leakage, jangan dipakai)
├── agent.md, DESIGN.md, plan.md   # Dokumen kerja pengembangan
├── LICENSE                        # MIT untuk kode
├── DATASET_LICENSE.md             # Atribusi dataset (ODbL 1.0)
└── README.md
```

## Instalasi

Prasyarat: **Python 3.10+**. Dataset `heart.csv` sudah tersedia di repository.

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

## Menjalankan

Latih model dan buat artefak terlebih dahulu:

```bash
python train.py
```

Perintah ini mencetak leaderboard CV dan metrik test, lalu menulis:

- `artifacts/model_bundle.joblib`
- `artifacts/metrics_summary.json`

Jalankan aplikasi:

```bash
streamlit run app.py
```

Buka `http://localhost:8501`.

> `model_bundle.joblib` sengaja di-ignore. Tanpa `python train.py`, aplikasi menampilkan pesan bahwa artefak belum siap.

## Test

```bash
python -m pytest -q
```

Test mencakup validasi skema, jaminan tanpa leakage, pemilihan threshold, klasifikasi 3 pita risiko, round-trip bundle, dan smoke test Streamlit. Jalankan `python train.py` sebelum test karena smoke test membutuhkan `model_bundle.joblib`.

## Output

| Path | Isi | Status |
|---|---|---|
| `artifacts/model_bundle.joblib` | Pipeline, threshold, model name, metrik, feature importance, metadata | Di-ignore (dibuat `train.py`) |
| `artifacts/metrics_summary.json` | Ringkasan semua metrik tanpa objek model | Tracked |
| `heart_cleaned.csv` dan turunannya | Output pipeline arsip | Di-ignore |

## Arsip Riset

`legacy/data_preparation.py`, `legacy/modeling.py`, dan `legacy/riset_model.py` adalah eksperimen awal yang dipertahankan untuk riwayat. Pipeline tersebut melakukan scaling sebelum split dan, yang lebih penting, **mengimputasi `RestingBP`/`Cholesterol` dengan median per kelas target** sehingga mengandung target leakage. Angkanya **tidak valid** dan tidak dipakai di aplikasi, README, laporan, atau poster.

Sumber angka resmi: `train.py` → `artifacts/metrics_summary.json`. Detail peringatan: [`legacy/README.md`](legacy/README.md).

Gambar `assets/roc_baseline.png` dan `assets/recall_comparison.png` juga berasal dari eksperimen awal. Untuk angka terbaru, gunakan `artifacts/metrics_summary.json` atau tab **Evaluasi Model** di aplikasi.

## Limitasi

- Dataset hanya 918 baris dan dievaluasi pada satu split 80:20; hasil bisa bergeser pada populasi atau rumah sakit lain.
- Threshold dipilih dari OOF data latih, bukan dari data eksternal; belum ada validasi eksternal atau kalibrasi probabilitas.
- Hyperparameter belum dioptimasi menyeluruh.
- Aplikasi adalah alat bantu skrining, bukan pengganti diagnosis dokter.
- Font display `Grozen Medical` tidak disertakan karena lisensi; aplikasi otomatis memakai IBM Plex Sans.

## Lisensi

- **Kode** — [MIT](LICENSE). Bebas dipakai, diubah, dan didistribusikan dengan mencantumkan atribusi.
- **Dataset** — [ODbL 1.0](DATASET_LICENSE.md). Hak cipta milik penulis asli; atribusi ke [fedesoriano](https://www.kaggle.com/fedesoriano/heart-failure-prediction) dan UCI Heart Disease.

## Author

**Fattih Kuwaka Bekti** — NRP 241111005  
GitHub: [@Ribersa](https://github.com/Ribersa)

Kontributor MVP Streamlit dan pipeline leakage-free: **Deswiryawan Saragih**.
