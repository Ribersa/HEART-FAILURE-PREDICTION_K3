# DESIGN.md - Skrining Risiko Penyakit Jantung (MVP)

Dokumen arah desain visual untuk aplikasi web Streamlit `HEART-FAILURE-PREDICTION_K3`. Seluruh keputusan di bawah menjadi rujukan tunggal untuk antarmuka pengguna pada mode AntiSlop `DURING`.

## Design Read

Reading this as: clinical heart-disease screening web app for Indonesian clinicians and medical reviewers, in a calm structured medical-instrument style, dial ENERGY 1 / RHYTHM 2 / MOTION 1.

- **Dial:** `ENERGY 1 / RHYTHM 2 / MOTION 1`
- **ENERGY 1 (Calm):** antarmuka tenang, berfokus pada keterbacaan parameter klinis dan kejelasan ambang risiko tanpa elemen promosi.
- **RHYTHM 2 (Structured with functional breaks):** header ringkas tanpa ornamen, berlanjut ke komposisi dua kolom asimetris (`1.15 : 0.85`) antara form input terkelompok dan panel keputusan hasil, serta tab terpisah untuk tabel evaluasi dan grafik kepentingan fitur.
- **MOTION 1 (Hover and focus states only):** umpan balik interaktif terbatas pada perubahan hover, active, focus, dan indikator spinner saat inferensi. Tidak ada animasi loop, fade-up, atau transisi dekoratif.

## Identitas & Karakter Produk

- **Pengguna utama:** peninjau klinis / tenaga kesehatan yang melakukan skrining awal risiko penyakit jantung berbasis 11 parameter klinis.
- **Bahasa antarmuka:** Bahasa Indonesia klinis yang ringkas, langsung, dan faktual. Istilah medis (`RestingBP`, `Oldpeak`, `ST_Slope`, `mm Hg`, `mg/dL`) disertai keterangan singkat yang akurat.
- **Titik fokus tunggal per layar:**
  - Tab `Skrining Pasien`: Panel Keputusan Risiko (probabilitas + pita risiko + perbandingan threshold aktif) sebagai fokus utama yang merespons langsung tombol `"Hitung Risiko Jantung"`.
  - Tab `Evaluasi Model`: ringkasan metrik jujur pada test set terkunci (`n=184`) dan grafik kepentingan 11 fitur klinis.
- **Motif identitas:** garis batas atas tegas `3px` berwarna `#0F5C63` (atau warna semantik risiko saat hasil muncul) pada Panel Keputusan Risiko, dipadukan dengan angka tabular (`font-variant-numeric: tabular-nums`) dan tajuk utama berkarakter instrumen medis.

## Palet Warna (Terverifikasi WCAG AA)

Palet dibatasi pada 1 permukaan netral terang, 1 permukaan sekunder, 1 warna aksen inti, dan warna semantik hanya untuk status risiko nyata (selalu berpasangan dengan label teks).

| Peran | Hex | Pasangan Latar | Rasio Kontras | Status WCAG |
|---|---|---|---|---|
| Canvas utama | `#F7F8F6` | - | - | Permukaan dasar |
| Surface sekunder (panel/form) | `#EEF1EE` | - | - | Permukaan sekunder |
| Teks utama | `#1B242B` | `#F7F8F6` | `14.78:1` | PASS AA/AAA |
| Teks sekunder / keterangan | `#4B5963` | `#F7F8F6` | `6.78:1` | PASS AA |
| Teks sekunder di atas surface | `#4B5963` | `#EEF1EE` | `6.34:1` | PASS AA |
| Aksen inti (Deep Clinical Teal) | `#0F5C63` | `#F7F8F6` | `7.22:1` | PASS AA/AAA |
| Teks tombol utama | `#FFFFFF` | `#0F5C63` | `7.69:1` | PASS AA/AAA |
| Semantik: Risiko Tinggi | `#9E1F32` | `#FDF2F4` | `7.12:1` | PASS AA/AAA |
| Semantik: Perlu Pemantauan | `#8A4B08` | `#FFF8EB` | `6.43:1` | PASS AA |
| Semantik: Risiko Rendah | `#1B5E3A` | `#EFF8F3` | `7.16:1` | PASS AA/AAA |
| Border input & kontrol | `#6B7A85` | `#F7F8F6` | `4.15:1` | PASS WCAG 1.4.11 (>= 3:1) |

## Tipografi

- **Display / Judul Utama (H1 aplikasi saja):** `Grozen Medical` bobot `Bold` (aset lokal `assets/fonts/GROZEN-MEDICAL-Bold.otf`, disalin dari `D:\Grozen Medical Font\GROZEN-MEDICAL-Bold-BF65d7e7a42d2f4.otf`).
  - Ukuran responsif: `clamp(1.25rem, 2.1vw, 1.85rem)`, `line-height: 1.25`, `letter-spacing: 0.02em`.
  - Batasan penggunaan: **hanya untuk judul utama aplikasi (H1)**. Tidak digunakan untuk body text, label form, satuan medis, tabel, atau disclaimer karena sifatnya all-caps dan berproporsi lebar (*extended*).
  - Catatan lisensi: berkas berakhiran `-BF65d7e7...otf` berasal dari distribusi BeFonts (personal/non-commercial use). Untuk rilis komersial, ganti fallback H1 ke `IBM Plex Sans` bobot `700`.
- **Body, Subheading, Form, Tabel, dan Angka Klinis:** `IBM Plex Sans`, fallback `-apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif`.
  - Bobot: `400` (teks biasa & keterangan), `500` (label field & tab), `600` (subbagian & judul panel), `700` (angka probabilitas utama).
  - Angka klinis & tabel: wajib mengaktifkan `font-variant-numeric: tabular-nums` agar nilai persen, threshold, dan kolom metrik sejajar vertikal.

## Komponen, Radius, Elevasi, dan Tata Letak

- **Skala radius terukur:** `6px` pada input dan tombol aksi, `8px` pada panel keputusan dan kotak status, `4px` pada label pita risiko. Tidak menggunakan bentuk pill seragam.
- **Elevasi:** seluruh permukaan duduk rata (*flat*) dengan pemisahan berbasis kontras permukaan (`#F7F8F6` vs `#EEF1EE`) dan garis tipis `1px solid #C8D1D0` (`#6B7A85` pada kontrol input). Tidak ada bayangan besar, glassmorphism, glow, atau gradien latar.
- **Tata letak responsif (3 rentang lebar):**
  - Desktop (`>= 960px`): dua kolom asimetris `[1.15, 0.85]` pada tab `Skrining Pasien` (form kiri, hasil kanan).
  - Tablet / laptop kecil (`600px` sampai `959px`): kolom utama bertumpuk secara teratur sementara sub-field numerik tetap berpasangan dua kolom agar tidak membentang terlalu lebar.
  - Mobile (`< 600px`): tumpukan satu kolom penuh, ukuran H1 turun lewat `clamp()`, tombol submit selebar kontainer dengan tinggi minimal `44px`, dan nol horizontal overflow.
- **Navigasi & kontrol:** hanya dua tab aktif (`Skrining Pasien` dan `Evaluasi Model`) dan satu tombol utama `"Hitung Risiko Jantung"`. Tidak ada sidebar dekoratif, tautan mati, atau tombol kosong.
- **Aksesibilitas keyboard & zoom:** seluruh kontrol dapat dicapai lewat `Tab` mengikuti urutan visual, fokus ditandai jelas dengan `2px solid #0F5C63` (`outline-offset: 2px`), tidak ada `outline: none`, dan teks tetap terbaca hingga pembesaran 200%.

## Tiga State Antarmuka Wajib

1. **Empty state (sebelum prediksi pertama):** panel hasil menampilkan judul `"Belum ada hasil skrining"` beserta satu kalimat petunjuk mengisi 11 parameter di sisi kiri lalu menekan `"Hitung Risiko Jantung"`.
2. **Loading state:** `st.spinner("Menghitung probabilitas risiko...")` tampil selama validasi dan inferensi berjalan.
3. **Error state:** pesan berbingkai jelas (label teks + warna `#9E1F32`) yang menyebutkan penyebab spesifik dan tindakan lanjut, baik saat artefak `artifacts/model_bundle.joblib` belum tersedia (`Jalankan python train.py terlebih dahulu`) maupun saat nilai input berada di luar rentang klinis.

## Batasan Copywriting & Aset

- Tidak ada emoji dekoratif pada judul, label, tombol, maupun grafik.
- Tidak ada karakter em dash pada teks antarmuka; gunakan koma, titik, titik dua, atau tanda kurung.
- Tidak ada istilah buzzword AI (`AI Powered`, `Seamless`, `Revolutionary`, `Cutting Edge`, dan sejenisnya) dan tidak ada angka/statistik tanpa sumber dari `artifacts/metrics_summary.json`.
- Setiap hasil prediksi wajib menyertakan disclaimer klinis ringkas: `"Hasil ini merupakan dukungan skrining awal, bukan diagnosis medis."`

## Ringkasan Alasan Keputusan Desain (R-31)

| Keputusan | Alasan Satu Baris |
|---|---|
| Canvas `#F7F8F6` dan tema terang | Lingkungan pembacaan klinis membutuhkan keterbacaan tinggi di ruang terang tanpa silau putih murni. |
| Aksen tunggal `#0F5C63` | Deep clinical teal memberi karakter medis yang tenang dan memusatkan perhatian hanya pada aksi utama dan motif panel hasil. |
| Pairing `Grozen Medical` (H1) + `IBM Plex Sans` (body) | Memberi identitas visual instrumen medis yang khas pada judul tanpa mengorbankan keterbacaan satuan dan angka klinis pada isi halaman. |
| Layout asimetris `[1.15, 0.85]` | Form 11 parameter membutuhkan ruang lebih lega di kiri sementara panel keputusan di kanan cukup padat sebagai fokus tunggal. |
| Tanpa emoji, gradien, dan badge AI | Menjaga kredibilitas antarmuka skrining medis dan menghilangkan ornamen yang tidak membawa informasi klinis. |
| Grafik batang horizontal di tab `Evaluasi Model` | Menjawab langsung pertanyaan klinisi mengenai fitur yang paling memengaruhi model dengan label teks yang mudah dibaca horizontal. |
