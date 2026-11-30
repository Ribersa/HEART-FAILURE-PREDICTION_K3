# Heart Failure Prediction

Klasifikasi risiko penyakit jantung menggunakan dataset klinis **Heart Failure Prediction** (918 baris, 12 kolom). Proyek membandingkan enam model baseline dengan empat model perluasan, lalu mengevaluasi performa pada data uji yang sama.

> Repository ini berisi **kode analisis saja**. Dataset dan laporan tidak disertakan.

## Dataset

Dataset tidak di-upload ke repository. Unduh dari Kaggle:

**Heart Failure Prediction Dataset** — https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction

Letakkan file `heart.csv` di root repository sebelum menjalankan pipeline.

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

## Alur Pipeline

1. **Data preparation** (`data_preparation.py`)
   - Nilai `0` pada `RestingBP` dan `Cholesterol` dianggap tidak valid, diubah menjadi `NaN`.
   - Imputasi median **per kelas target** agar distribusi tiap kelas tetap terjaga.
   - Encoding: `Sex` dan `ExerciseAngina` menjadi biner; `ChestPainType`, `RestingECG`, `ST_Slope` one-hot.
   - Scaling lima fitur numerik kontinu dengan `RobustScaler` (tahan terhadap outlier).
   - Split 80:20 **stratified**, `random_state=42`.
2. **Modeling baseline** (`modeling.py`) — Logistic Regression, KNN, SVM RBF, Decision Tree, Random Forest, HistGradientBoosting. Evaluasi 5-fold stratified cross-validation + test set.
3. **Model perluasan** (`riset_model.py`) — XGBoost, LightGBM, MLP, AdaBoost pada split yang identik.
4. **Visualisasi** (`buat_gambar_riset_id.py`) — regenerasi kurva ROC dan grafik recall dengan judul bahasa Indonesia.

## Hasil

### Model baseline (test set, n = 184)

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| **RandomForest** | **0.908** | **0.931** | **0.918** | 0.938 |
| LogisticRegression | 0.897 | 0.912 | 0.907 | 0.934 |
| HistGradientBoosting | 0.886 | 0.892 | 0.897 | 0.938 |
| SVM_RBF | 0.870 | 0.882 | 0.882 | 0.940 |
| KNN | 0.864 | 0.863 | 0.876 | 0.933 |
| DecisionTree | 0.793 | 0.784 | 0.808 | 0.808 |

### Model perluasan (test set, n = 184)

| Model | Accuracy | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|
| **XGBoost** | 0.908 | 0.912 | 0.916 | **0.951** |
| AdaBoost | 0.908 | 0.902 | 0.915 | 0.946 |
| LightGBM | 0.886 | 0.902 | 0.898 | 0.941 |
| MLP | 0.864 | 0.912 | 0.882 | 0.940 |

**Temuan utama:** Random Forest memberi recall tertinggi di kelompok baseline (0.931), sedangkan XGBoost memberi ROC-AUC tertinggi secara keseluruhan (0.951). Recall diprioritaskan karena kasus penyakit jantung yang lolos (false negative) lebih berisiko daripada alarm palsu.

## Struktur Repository

```
.
├── data_preparation.py       # Imputasi, encoding, scaling, split
├── modeling.py               # 6 model baseline + evaluasi + gambar
├── riset_model.py            # 4 model perluasan + evaluasi + gambar
├── buat_gambar_riset_id.py   # ROC & recall versi bahasa Indonesia
├── requirements.txt
└── README.md
```

Output yang dihasilkan saat pipeline dijalankan:

```
heart_cleaned.csv               # setelah imputasi, sebelum encoding
heart_prepared.csv              # siap modeling (encoded + scaled)
X_train.csv, X_test.csv         # fitur split
y_train.csv, y_test.csv         # target split
ringkasan_data_preparation.txt  # ringkasan tahap persiapan
tabel_perbandingan_model.csv    # hasil 6 model baseline
tabel_riset_model.csv           # hasil 4 model perluasan
feature_importance_rf.csv       # importance Random Forest
03_Gambar/*.png                 # kurva ROC, confusion matrix, importance
```

## Cara Menjalankan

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

Unduh `heart.csv` dari Kaggle dan letakkan di root repository, lalu jalankan berurutan dari root:

```bash
python data_preparation.py
python modeling.py
python riset_model.py
python buat_gambar_riset_id.py   # opsional, butuh output dua skrip sebelumnya
```

## Teknologi

- Python 3.10+
- pandas, NumPy
- scikit-learn
- XGBoost, LightGBM
- Matplotlib

## Author

**Fattih Kuwaka Bekti** — NRP 241111005
