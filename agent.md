# AGENT.md - Heart Failure Prediction MVP

Pedoman kerja agen untuk pengembangan MVP Web App Skrining Risiko Penyakit Jantung berbasis Streamlit pada repository `HEART-FAILURE-PREDICTION_K3`.

## 1. Prinsip Utama Pengembangan Kode

Setiap kode, konfigurasi, dan pengujian wajib mengikuti empat prinsip berikut:

- **KISS (Keep It Simple, Stupid)**: pilih desain paling sederhana yang menyelesaikan masalah secara utuh dan mudah dibaca tanpa abstraksi berlebihan.
- **DRY (Don't Repeat Yourself)**: simpan kontrak fitur, rentang validasi, daftar kategori, dan aturan pembersihan data di satu sumber kebenaran (`src/schema.py`) agar training dan inference tidak pernah menyimpang.
- **YAGNI (You Aren't Gonna Need It)**: bangun hanya fitur yang diminta dalam lingkup MVP. Jangan menambahkan wrapper, konfigurasi spekulatif, atau fitur "untuk nanti" tanpa permintaan eksplisit.
- **SOLID**: pisahkan tanggung jawab secara tegas antar modul (skema dan validasi data, konstruksi dan evaluasi pipeline ML, inferensi, CLI training, dan antarmuka Streamlit), serta pastikan seluruh kandidat model mematuhi kontrak evaluasi dan ekstraksi kepentingan fitur yang konsisten.

## 2. Perancangan dengan Logika Komputasional Ketat

Setiap keputusan teknis dan analitis harus dapat dibuktikan secara logis dan empiris:

1. **Zero Data Leakage**: transformasi *stateless* (seperti aturan klinis `0 -> NaN` untuk `RestingBP` dan `Cholesterol`) boleh dijalankan sebelum split. Seluruh transformasi *stateful* (imputasi, encoding, scaling, pemilihan model, dan penentuan *decision threshold*) wajib di-fit hanya pada data latih (`X_train`) di dalam `sklearn.pipeline.Pipeline` dan `StratifiedKFold`.
2. **Evaluasi Jujur & Deterministik**: gunakan `random_state=42` untuk split dan cross-validation. `X_test` terkunci dan hanya dievaluasi satu kali pada model dan threshold final.
3. **Kontrak & Validasi Batas Input**: validasi tipe data, kelengkapan kolom, kategori yang diizinkan, dan rentang nilai klinis sebelum data masuk ke model. Kegagalan validasi harus menghasilkan pesan error eksplisit, bukan nilai diam-diam.
4. **Kejujuran Fakta**: jangan memalsukan metrik, klaim medis, atau data sampel. Setiap angka performa di UI dan dokumentasi harus berasal langsung dari artefak hasil training.
5. **Pelestarian Arsip Riset**: script eksperimen lama (`data_preparation.py`, `modeling.py`, `riset_model.py`) diarsipkan di folder `legacy/` bersama `legacy/README.md` yang menjelaskan kebocoran label pada imputasi median per kelas. Isinya tidak diubah, dan angka dari skrip tersebut tidak boleh dikutip sebagai hasil resmi; sumber angka yang sah adalah `train.py` (`artifacts/metrics_summary.json`).

## 3. Protokol Klarifikasi Pendekatan dan Asumsi

- Selalu tanyakan dan konfirmasi terlebih dahulu kepada pengguna setiap kali harus menentukan **pendekatan teknis**, **asumsi domain/statistik**, **perubahan struktur file/dependensi**, atau **keputusan desain** yang belum disepakati.
- Jangan mengambil asumsi diam-diam saat ada lebih dari satu opsi yang berdampak signifikan. Sajikan opsi secara ringkas beserta alasan teknisnya, lalu tunggu keputusan pengguna sebelum mengeksekusi.

## 4. Protokol Perbaikan Minor dan Error

Jika ditemukan minor error atau kebutuhan perbaikan minor:

1. **Audit**: baca pesan error, stack trace, dan kode terkait secara langsung untuk memastikan lokasi sumber masalah.
2. **Telusuri**: identifikasi akar masalah (*root cause*) dan cek pemanggil (*callers*) yang terdampak langsung.
3. **Perbaiki Secara Terlokalisasi**: ubah hanya area yang menyebabkan error beserta pengujiannya. Dilarang melakukan refactor meluas, mengganti gaya penulisan, atau menyentuh modul lain yang tidak berkaitan dengan error tersebut.

## 5. Pengaturan Skills dan Matriks Aktivasi

| Skill | Status Aktivasi | Lingkup & Aturan Ketat |
|---|---|---|
| **AntiSlop** | **Aktif (Mode `DURING`)** | Wajib aktif sejak tahap perancangan hingga implementasi UI Streamlit, copywriting, aksesibilitas, layout responsif, dan komentar kode. Arah desain merujuk pada `DESIGN.md`. |
| **Writing-plans** | **Aktif saat Planning** | Wajib digunakan saat menyusun atau memperbarui `plan.md` dengan rincian file, antarmuka, langkah TDD, dan perintah verifikasi konkret tanpa placeholder. |
| **Ponytail (`full`)** | **HANYA saat Eksekusi Plan** | Aktif pada level `full` **hanya ketika sedang mengeksekusi tugas di `plan.md`**. **NONAKTIF** di luar eksekusi plan (diskusi, brainstorming, penyusunan plan, atau tanya jawab biasa). |
| **Caveman** | **HANYA saat Eksekusi Plan** | Aktif untuk respons chat **hanya ketika sedang mengeksekusi tugas di `plan.md`**. **NONAKTIF** di luar eksekusi plan. Tidak berlaku untuk teks persisten (kode, komentar, dokumen Markdown, dan pesan commit tetap menggunakan bahasa profesional normal). |

<!-- antislop:start -->
## antislop
For UI, copy, people, mobile layout, or code comments work, read `DESIGN.md` for direction, then `antislop` (core, mode `during`) and the skill for the task:
- UI / visual: `antislop-ui`
- Copy & text: `antislop-copywriting`
- People / accessibility: `antislop-human`
- Mobile / responsive: `antislop-layoutmobile`
- Code comments: `antislop-code`

Mode for this project is resolved as `during`. Apply the rules while planning and building, avoid em dashes in generated UI/product text (R-02), verify WCAG AA contrast (R-25), cover empty/loading/error states (R-27), and pass the Delivery Gate (R-35) before delivering any UI work.
<!-- antislop:end -->
