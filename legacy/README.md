# Legacy — Pipeline Awal (Jangan Dipakai untuk Hasil)

Folder ini menyimpan eksperimen awal untuk riwayat, bukan pipeline aktif.

## Isi

| File | Peran lama |
|---|---|
| `data_preparation.py` | Imputasi, encoding, scaling, split |
| `modeling.py` | 6 model baseline |
| `riset_model.py` | 4 model perluasan |

## Kenapa Dipindahkan

`data_preparation.py` mengimputasi `RestingBP` dan `Cholesterol` dengan **median per kelas `HeartDisease`**:

```python
medians = df.groupby('HeartDisease')[col].median()
df[col] = df[col].fillna(df['HeartDisease'].map(medians))
```

Label target ikut menentukan nilai imputasi. Ini **target leakage**. `modeling.py` dan `riset_model.py` membaca CSV hasil skrip tersebut, sehingga seluruh metrik lama ikut tercemar dan tidak boleh dipakai.

## Aturan

- Jangan memakai angka dari skrip ini di README, laporan, poster, atau presentasi.
- Jangan menjalankan skrip ini untuk menghasilkan artefak baru.
- Sumber angka resmi hanya `train.py` dan `artifacts/metrics_summary.json`.
- Pipeline aktif: `src/schema.py`, `src/pipeline.py`, `src/inference.py`, `train.py`, `app.py`.

## Catatan Teknis

Skrip di folder ini masih memakai path relatif dan mengharapkan `heart.csv` di working directory. Struktur output lamanya (`X_train.csv`, `tabel_perbandingan_model.csv`, `03_Gambar/`, dan seterusnya) tidak lagi menjadi bagian pipeline. Tidak ada jaminan skrip ini masih berjalan setelah repository dirapikan.
