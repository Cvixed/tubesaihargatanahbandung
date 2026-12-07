# Panduan Mengambil Dataset Harga Tanah & Faktor Makro Secara Manual dari Internet

Dokumen ini menjelaskan langkah demi langkah cara mengumpulkan data **asli dari internet secara manual**, menyusunnya ke dalam file CSV, lalu melatih model AI pada proyek ini (`run_forecast.py`).

---

## 1. Struktur Kolom CSV yang Dibutuhkan

Anda bisa menggunakan [`data/template_input_manual.csv`](data/template_input_manual.csv) sebagai cetakan awal di Excel / Google Sheets.

| Kolom | Wajib? | Satuan / Format | Penjelasan |
| :--- | :---: | :--- | :--- |
| `tahun` | **Wajib** | Bilangan bulat (mis. `2018`) | Tahun pengamatan data |
| `kecamatan` | **Wajib** | Teks (mis. `Dago`) | Nama kecamatan/zona di Bandung |
| `harga_per_m2_juta` | **Wajib** | Angka desimal (mis. `14.50`) | Harga tanah per $\text{m}^2$ dalam **Juta Rupiah** (`14.50` = Rp 14.500.000/m²) |
| `inflasi_persen` | Sangat Dianjurkan | Persen (mis. `3.13`) | Inflasi tahunan (YoY) pada tahun tersebut |
| `bi_rate_persen` | Opsional | Persen (mis. `6.00`) | Suku bunga acuan Bank Indonesia (BI-Rate) |
| `pertumbuhan_pdrb_persen` | Opsional | Persen (mis. `5.41`) | Laju pertumbuhan ekonomi / PDRB Kota Bandung |
| `pertumbuhan_penduduk_persen` | Opsional | Persen (mis. `1.20`) | Laju pertumbuhan penduduk / urbanisasi |
| `indeks_infrastruktur` | Opsional | Skala `1.0` – `10.0` | Skor akses jalan/tol/stasiun/fasilitas wilayah |
| `sumber_data` | Opsional | Teks bebas | Catatan asal data (mis. `Rumah123 + BPS`) |

> **Catatan:**
> - Sesuai syarat **Tugas Besar Kecerdasan Buatan**, dataset akhir yang digunakan saat pengumpulan/presentasi **minimal harus berisi 100 sampel** (misalnya 10 kecamatan × 10 tahun = 100 baris, atau 8 kecamatan × 15 tahun = 120 baris).
> - Jika Anda hanya sempat mengumpulkan `tahun`, `kecamatan`, `harga_per_m2_juta`, dan `inflasi_persen`, script Python tetap dapat berjalan karena kolom makro opsional akan diisi nilai default/median secara otomatis.

---

## 2. Cara Mengambil Data Harga Tanah Bandung dari Internet

### A. Data Harga Tanah Saat Ini (Listing Properti Online)
1. Buka situs listing properti seperti **Rumah123**, **Lamudi**, atau **OLX Properti**.
2. Pasang filter pencarian:
   - Jenis properti: **Tanah** (bukan rumah/bangunan, agar nilai bangunan tidak mencampur harga tanah murni).
   - Lokasi: **Bandung** -> pilih per kecamatan (misalnya `Coblong/Dago`, `Setiabudi`, `Lengkong`, `Buah Batu`, `Antapani`, `Arcamanik`, `Bojongsoang`, `Cibiru`).
3. Ambil **5–10 listing** per kecamatan di tahun berjalan, catat di Excel:
   $$\text{Harga per }\text{m}^2\text{ (Juta Rp)} = \frac{\text{Harga Jual Total (Rp)}}{\text{Luas Tanah (m}^2\text{)} \times 1.000.000}$$
4. Gunakan **Median** (nilai tengah) dari 5–10 listing tersebut agar listing yang terlalu mahal/murah (outlier) tidak merusak pola.

### B. Data Pembanding Nilai Resmi (Peta ZNT BHUMI ATR/BPN)
1. Kunjungi situs resmi Kementerian ATR/BPN: **`https://bhumi.atrbpn.go.id/`**.
2. Buka peta -> aktifkan layer **Zona Nilai Tanah (ZNT)**.
3. Arahkan ke wilayah Bandung yang diteliti untuk melihat **Nilai Indikasi Rata-Rata (NIR)** per $\text{m}^2$ di zona tersebut sebagai pembanding harga wajar tanah.

### C. Bagaimana Mendapatkan Data Historis Tahun-Tahun Sebelumnya (2010–2024)?
Situs jual-beli properti umumnya hanya menampilkan iklan tahun berjalan. Untuk mengisi deret waktu historis di CSV, gunakan salah satu dari 3 cara berikut:
1. **Laporan Indeks Harga Properti Residensial (IHPR) Bank Indonesia (`https://www.bi.go.id/`):**
   - Cari publikasi **"Survei Harga Properti Residensial (SHPR)"** Bank Indonesia.
   - Ambil data indeks atau pertumbuhan tahunan harga properti khusus wilayah **Bandung**.
   - Jika Anda punya harga median listing tahun 2025 ($P_{2025}$) dan nilai indeks IHPR tiap tahun, estimasi harga tahun $t$ dapat dihitung mundur:
     $$P_t = P_{2025} \times \frac{\text{IHPR}_t}{\text{IHPR}_{2025}}$$
2. **NJOP Bumi (PBB Kota Bandung) / Arsip Berita Properti:**
   - Cari informasi NJOP tanah per kelurahan/kecamatan dari peraturan daerah / portal Bapenda atau arsip artikel riset properti Bandung dari tahun ke tahun.
3. **Wayback Machine (`web.archive.org`) / Dataset Publik (Kaggle):**
   - Bisa juga mengambil arsip halaman listing properti lama atau menggabungkan dataset properti Bandung yang memiliki kolom tahun transaksi/listing.

---

## 3. Cara Mengambil Data Faktor Makroekonomi (Inflasi & Lainnya)

| Faktor | Sumber Resmi di Internet | Cara Mengambilnya |
| :--- | :--- | :--- |
| **`inflasi_persen`** | **BPS (`https://www.bps.go.id/`)** atau **BI (`https://www.bi.go.id/`)** | Menu *Statistik Ekonomi & Perdagangan -> Inflasi* -> pilih **Inflasi Tahunan (YoY) Desember** per tahun (atau inflasi Kota Bandung di `bandungkota.bps.go.id`). |
| **`bi_rate_persen`** | **Bank Indonesia (`https://www.bi.go.id/`)** | Menu *Moneter -> BI-Rate* -> catat rata-rata atau posisi suku bunga acuan akhir tahun untuk tiap tahun. |
| **`pertumbuhan_pdrb_persen`** | **BPS Kota Bandung (`https://bandungkota.bps.go.id/`)** | Menu *Produk Domestik Regional Bruto* -> ambil **Laju Pertumbuhan PDRB ADHK (%)** per tahun. |
| **`pertumbuhan_penduduk_persen`** | **BPS Kota Bandung (`https://bandungkota.bps.go.id/`)** | Menu *Kependudukan* -> ambil **Laju Pertumbuhan Penduduk Tahunan (%)** Kota Bandung atau per kecamatan. |
| **`indeks_infrastruktur`** | Penilaian terstruktur dari berita/peta pembangunan daerah | Beri skor konsisten `1–10` per kecamatan & tahun (mis. kenaikan skor di Gedebage/Cibiru/Bojongsoang saat akses Tol/Kereta Cepat Whoosh beroperasi). |

---

## 4. Tips Format CSV Sebelum Menjalankan Script Python

1. Gunakan **titik (`.`)** untuk angka desimal (contoh: `14.50`, `3.13`), **jangan** koma (`14,50`), dan **jangan** tulis `"Rp"` atau titik pemisah ribuan di dalam kolom angka.
2. Pastikan pemisah kolom adalah koma (`,`) dan encoding `UTF-8` (*CSV UTF-8 (Comma delimited)* di Excel).
3. Semakin banyak tahun historis yang diisi (idealnya minimal 8–15 tahun ke belakang per kecamatan), semakin stabil pola pertumbuhan jangka panjang yang dipelajari model AI.
4. Jalankan model dengan dataset Anda:
   ```bash
   python run_forecast.py --dataset data/file_manual_anda.csv
   ```
