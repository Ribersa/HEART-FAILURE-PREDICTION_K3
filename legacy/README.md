# Legacy: skrip riset sebelum pipeline bebas leakage

Folder ini berisi arsip eksperimen lama sebelum `src/` dan `train.py` di root
repository. Skrip di folder ini **bukan** sumber angka resmi. Semua metrik yang
dipublikasikan di README berasal dari `train.py`
(`artifacts/metrics_summary.json`).

## Kenapa diarsipkan

`legacy/data_preparation.py` mengisi nilai nol pada `RestingBP` dan
`Cholesterol` dengan **median per kelas `HeartDisease`**. Karena median
dihitung memakai kolom target, informasi label bocor ke data latihan
(target leakage). Skrip yang sama juga meng-fit `RobustScaler` pada seluruh
dataset sebelum split, sehingga statistik data uji ikut masuk ke scaler.

`legacy/modeling.py` dan `legacy/riset_model.py` membaca CSV hasil
`data_preparation.py` (`X_train.csv`, `X_test.csv`, dst). Angka pada README lama
dan tiga gambar di folder `assets/` (feature importance, recall comparison,
ROC baseline) berasal dari rangkaian skrip ini, karena itu gambarnya sudah
dihapus dari repository.

## Pengganti

- `train.py`: satu-satunya entry point training resmi. Menghasilkan
  `artifacts/model_bundle.joblib` dan `artifacts/metrics_summary.json`.
- `src/schema.py`: kontrak fitur dan validasi input, termasuk
  `validate_blood_pressure`.
- `src/pipeline.py`: imputasi, encoding, scaling di dalam
  `sklearn.pipeline.Pipeline`, hanya di-fit pada data latih.

## Reproduksi arsip (tidak disarankan untuk hasil baru)

Dari root repository, urutan lama jalannya:

```bash
python legacy/data_preparation.py
python legacy/modeling.py
python legacy/riset_model.py
```

Urutan ini dipertahankan hanya agar eksperimen lama bisa dibuka kembali guna
audit. Jangan gunakan angka dari reproduksi ini untuk laporan atau poster.
