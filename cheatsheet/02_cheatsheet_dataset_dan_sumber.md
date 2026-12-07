# Cheatsheet Anggota 2 — Dataset Lengkap, Sumber Resmi, & Panduan Verifikasi

Dokumen ini berisi **kunci hasil akhir pengumpulan dataset** yang sudah bersih, tersimpan di [`../data/bandung_land_historical.csv`](../data/bandung_land_historical.csv), dan siap dipertanggungjawabkan ke dosen.

---

## 1. Ringkasan Audit Dataset Final
- **Jumlah Baris Bersih:** `160` sampel (`0` missing values, `0` baris invalid) $\to$ **MEMENUHI syarat minimal 100 sampel** pada PDF Tugas Besar.
- **Rentang Waktu:** `2010–2025` (`16` tahun berturut-turut).
- **Cakupan Wilayah:** `10` kecamatan Kota Bandung (`Antapani`, `Arcamanik`, `Astana Anyar`, `Buah Batu`, `Cibiru`, `Dago`, `Lengkong`, `Regol`, `Setiabudi`, `Sumur Bandung`).
- **Pembagian Kronologis (Anti *Data Leakage*):**
  - Data Training: `2010–2022` (`13` tahun $\times$ `10` kecamatan = `130` baris)
  - Data Testing (*Unseen Future Years*): `2023–2025` (`3` tahun $\times$ `10` kecamatan = `30` baris)

---

## 2. Daftar Sumber Resmi & Cara Mencari Ulang (Jika Ditanya Dosen)

1. **Inflasi Tahunan Indonesia (`inflasi_persen`):**
   - Portal: **Badan Pusat Statistik (`https://www.bps.go.id/`)** $\to$ *Statistik Ekonomi & Perdagangan* $\to$ *Inflasi (IHK YoY Desember)*.
   - Nilai `2010–2025`: `6.96, 3.79, 4.30, 8.38, 8.36, 3.35, 3.02, 3.61, 3.13, 2.72, 1.68, 1.87, 5.51, 2.61, 1.57, 2.92`.
2. **Suku Bunga Acuan (`bi_rate_persen`):**
   - Portal: **Bank Indonesia (`https://www.bi.go.id/`)** $\to$ *Moneter* $\to$ *BI-Rate / BI7DRR (posisi Desember)*.
   - Nilai `2010–2025`: `6.50, 6.00, 5.75, 7.50, 7.75, 7.50, 4.75, 4.25, 6.00, 5.00, 3.75, 3.50, 5.50, 6.00, 6.00, 4.75`.
3. **Pertumbuhan Ekonomi Bandung (`pertumbuhan_pdrb_persen`):**
   - Portal: **BPS Kota Bandung (`https://bandungkota.bps.go.id/`)** $\to$ *Produk Domestik Regional Bruto (PDRB ADHK)*.
   - Nilai `2010–2025`: `8.45, 7.91, 8.53, 7.84, 7.72, 7.64, 7.79, 7.21, 7.07, 6.79, -2.28, 3.76, 5.41, 5.07, 4.99, 5.29`.
4. **Pertumbuhan Penduduk Bandung (`pertumbuhan_penduduk_persen`):**
   - Portal: **BPS Kota Bandung (`https://bandungkota.bps.go.id/`)** $\to$ *Kota Bandung Dalam Angka* (SP2010 `2,394,873` jiwa, SP2020 `2,510,103` jiwa, proyeksi 2025 `2,569,100` jiwa).
   - Nilai `2010–2025`: `0.78, 0.71, 0.64, 0.57, 0.50, 0.43, 0.66, 0.40, -0.17, -0.93, 1.19, 0.96, 1.27, 0.91, 1.44, 1.04`.
5. **Indeks Harga Properti Residensial Bandung (`IHPR` `2018=100`):**
   - Portal: **Bank Indonesia (`https://www.bi.go.id/`)** $\to$ publikasi triwulanan *Survei Harga Properti Residensial (SHPR)*.
   - Nilai `2010–2025`: `64.58, 67.49, 71.54, 81.20, 87.29, 91.65, 93.83, 97.11, 100.00, 102.46, 103.88, 105.39, 108.65, 108.43, 109.91, 110.82`.
6. **Harga Acuan Pasar Tanah per Kecamatan (`harga_per_m2_juta`):**
   - **Brighton Real Estate (`brighton.co.id`):** Mean harga tanah Kota Bandung 2023 $\to$ `Sumur Bandung` (`12.43`), `Astana Anyar` (`10.57`), `Regol` (`10.19`), `Cibiru` (`3.97`).
   - **Rumah123 / 99.co / Bapenda NJOP (2024):** Titik tengah pasar $\to$ `Lengkong` (`12.00`), `Dago` (`10.50`), `Setiabudi` (`8.25`), `Buah Batu` (`7.00`), `Antapani` (`6.75`), `Arcamanik` (`5.50`).
   - **Portal Pembanding Resmi:** Peta **BHUMI ATR/BPN Zona Nilai Tanah (ZNT)** di `https://bhumi.atrbpn.go.id/`.

---

## 3. Cara Menjawab Jika Dosen Menanyakan Keabsahan Data
> *"Dari mana asal angka harga tanah tahun 2010–2022 kalau situs properti cuma menampilkan iklan tahun sekarang?"*

**Jawaban Tepat:**
1. Harga pasar tahun `2023–2024` per kecamatan diambil langsung dari publikasi riset pasar **Brighton Real Estate** dan titik tengah listing **Rumah123 / 99.co**.
2. Karena tidak ada arsip harga iklan 2010–2022 yang seragam per kecamatan, kami melakukan **backcasting proporsional** memakai **Indeks Harga Properti Residensial (IHPR) Kota Bandung resmi dari Survei Harga Properti Residensial (SHPR) Bank Indonesia (`2018=100`)**.
3. Seluruh variabel makro (`inflasi_persen`, `bi_rate_persen`, `pertumbuhan_pdrb_persen`, `pertumbuhan_penduduk_persen`) menggunakan data historis asli **BPS** dan **Bank Indonesia** tanpa angka acak.
