# BumiPrice Long-Horizon — Prediksi Pola & Proyeksi Harga Tanah Bandung (Python + Streamlit)

Proyek **Tugas Besar Kecerdasan Buatan (Semester Ganjil 2026/2027)** — Topik **Pengenalan Pola berbasis Pembelajaran Mesin (Regresi)** untuk mengenali pola historis harga tanah per $\text{m}^2$ di Kota Bandung (`2010–2025`, `160` sampel) dengan faktor makroekonomi (**inflasi, BI-Rate, PDRB, pertumbuhan penduduk, dan indeks infrastruktur**), membandingkan **harga saat beli sekarang vs 5 hingga 100+ tahun ke depan**, serta menyediakan **script CLI Python** dan **website interaktif Streamlit**.

---

## 1. Pembagian Tugas Tim (3 Orang) & Panduan Kerja Lengkap

> **Folder Kunci Jawaban Kelompok:** Seluruh hasil akhir perhitungan manual, tabel dataset mentah terverifikasi, metrik evaluasi, dan jawaban presentasi UAS sudah tersedia di folder [`cheatsheet/`](cheatsheet/README.md). Gunakan panduan di bawah untuk memahami **caranya dari awal**, lalu cocokkan hasilnya dengan file di `cheatsheet/`.

| Peran | Fokus Utama | Mulai Dari Mana & Cheatsheet |
| :--- | :--- | :--- |
| **Anggota 1** | **Perhitungan Manual & Teori Semua Aspek** (Laporan Bab Metodologi & Evaluasi) | Baca bagian **1.A** di bawah $\to$ cocokkan dengan [`cheatsheet/01_cheatsheet_perhitungan_manual.md`](cheatsheet/01_cheatsheet_perhitungan_manual.md) |
| **Anggota 2** | **Pencarian Sumber & Kurasi Dataset** (Laporan Bab Data & Verifikasi Dosen) | Baca bagian **1.B** & **Bagian 2** $\to$ cocokkan dengan [`cheatsheet/02_cheatsheet_dataset_dan_sumber.md`](cheatsheet/02_cheatsheet_dataset_dan_sumber.md) |
| **Anggota 3 (Saya)** | **Model Training AI & Website Interaktif** (Kode Python, CLI, Web Streamlit, Demo UAS) | Baca bagian **1.C** & **Bagian 4** $\to$ cocokkan dengan [`cheatsheet/03_cheatsheet_training_dan_web.md`](cheatsheet/03_cheatsheet_training_dan_web.md) |

---

### A. Instruksi Lengkap untuk Anggota 1 — Perhitungan Manual & Teori Semua Aspek

#### Mulai dari mana?
1. Buka [`data/bandung_land_historical.csv`](data/bandung_land_historical.csv) di Excel/Google Sheets, ambil sampel `Dago` (`2010–2025`), dan pahami [`land_forecast_pipeline.py`](land_forecast_pipeline.py).
2. Siapkan kalkulator/Excel untuk menurunkan rumus satu per satu, lalu verifikasi hasil akhirnya menggunakan [`cheatsheet/01_cheatsheet_perhitungan_manual.md`](cheatsheet/01_cheatsheet_perhitungan_manual.md).

#### Cara Menghitung Semua Aspek Secara Manual:
1. **Rekonstruksi Harga Tanah Historis (*Backcasting* IHPR):**
   $$P_{t,k} = P_{\text{acuan}, k} \times \frac{\text{IHPR}_t}{\text{IHPR}_{\text{tahun acuan } k}}$$
   *Contoh:* Untuk `Dago` (acuan 2024 = `10.50` Juta/$\text{m}^2$, $\text{IHPR}_{2024} = 109.91$), pada tahun 2010 ($\text{IHPR}_{2010} = 64.58$): $10.50 \times \frac{64.58}{109.91} = \mathbf{6.17\text{ Jt/m}^2}$.
2. **Indeks Inflasi Kumulatif ($I_t$) & Harga Riil ($P^{\text{riil}}_t$):**
   $$I_{2010} = 1.0, \qquad I_t = I_{t-1} \times \left(1 + \frac{\pi_t}{100}\right), \qquad P^{\text{riil}}_t = \frac{P^{\text{nominal}}_t}{I_t}$$
   *Contoh:* $I_{2011} = 1.0 \times 1.0379 = 1.0379$, lalu transformasi logaritmik $\ln(P^{\text{riil}}_t)$ dipakai oleh model utama.
3. **Empat Algoritma Regresi yang Wajib Dijelaskan:**
   - **Regresi Linier Sederhana:** $\hat{y} = b_0 + b_1 t_{\text{relatif}}$ dengan solusi OLS:
     $$b_1 = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}, \qquad b_0 = \bar{y} - b_1 \bar{x}$$
   - **Regresi Linier Berganda (OLS):** $\hat{\mathbf{y}} = X\hat{\mathbf{b}}, \quad \hat{\mathbf{b}} = (X^T X)^{-1} X^T \mathbf{y}$ (menggabungkan waktu, 5 faktor makro, dan *One-Hot Encoding* kecamatan).
   - **Regresi Polinomial Derajat 2:** memperluas fitur numerik dengan suku kuadratik ($x_j^2$) dan interaksi ($x_j x_m$) + regularisasi Ridge ($\alpha = 15$). Jelaskan temuan kritis bahwa suku kuadratik negatif membuat kurva **turun tidak realistis pada tahun 2126** (`Rp 10 Juta`).
   - **Regresi Log-Linear Makro (Model Utama):**
     - Tahap 1: $\ln(\hat{P}^{\text{riil}}_{t,k}) = \beta_0 + \beta_k + (\gamma_0 + \gamma_k)(t - t_0)$ $\implies$ $\text{CAGR Riil}_k = (e^{\gamma_0 + \gamma_k} - 1) \times 100\%$.
     - Tahap 2: Menambahkan deviasi faktor makro (`bi_rate_persen`, `pertumbuhan_pdrb_persen`, `pertumbuhan_penduduk_persen`, `indeks_infrastruktur`) dengan Ridge ($\alpha = 5$).
     - Tahap 3: Mengalikan kembali dengan inflasi majemuk: $\hat{P}^{\text{nom}}_T = \hat{P}^{\text{riil}}_T \times I_{2025} \times (1 + \pi_{\text{asumsi}}/100)^{T - 2025}$.
4. **4 Metrik Evaluasi Model (Hitung Manual pada Sampel Test `Dago 2023–2025`):**
   $$\text{MSE} = \frac{1}{n}\sum (y_i - \hat{y}_i)^2, \quad \text{RMSE} = \sqrt{\text{MSE}}, \quad \text{MAE} = \frac{1}{n}\sum |y_i - \hat{y}_i|, \quad R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$
5. **Proyeksi Jangka Panjang (`2026` $\to$ `2126`) & Daya Beli Riil:**
   $$V_{\text{riil}, h} = \frac{V_{\text{nom}, h}}{(1 + \pi_{\text{asumsi}}/100)^h}, \qquad \text{CAGR} = \left(\frac{V_h}{V_0}\right)^{1/h} - 1$$
   *(Seluruh angka hitungan manual lengkap ada di [`cheatsheet/01_cheatsheet_perhitungan_manual.md`](cheatsheet/01_cheatsheet_perhitungan_manual.md) dan [`cheatsheet/hasil_proyeksi_dago_200m2.csv`](cheatsheet/hasil_proyeksi_dago_200m2.csv).)*

---

### B. Instruksi Lengkap untuk Anggota 2 — Pencarian Sumber & Kurasi Dataset

#### Mulai dari mana?
1. Pelajari struktur kolom wajib di [`data/template_input_manual.csv`](data/template_input_manual.csv) dan panduan lengkap di [`PANDUAN_AMBIL_DATASET.md`](PANDUAN_AMBIL_DATASET.md).
2. Pastikan jumlah sampel akhir **minimal 100 baris** sesuai syarat PDF Tugas Besar (dataset final kita memiliki **160 baris = 16 tahun × 10 kecamatan**).

#### Cara Mengambil Dataset dari Internet Langkah demi Langkah:
1. **Data Makroekonomi Nasional (`2010–2025`):**
   - Buka **`https://www.bps.go.id/`** $\to$ *Statistik Ekonomi & Perdagangan* $\to$ catat **Inflasi Tahunan IHK (YoY Desember)** untuk tahun `2010–2025`.
   - Buka **`https://www.bi.go.id/`** $\to$ *Moneter* $\to$ catat posisi **BI-Rate / BI7DRR akhir Desember** untuk tahun `2010–2025`.
2. **Data Makroekonomi Daerah Kota Bandung (`2010–2025`):**
   - Buka **`https://bandungkota.bps.go.id/`** $\to$ menu *PDRB* $\to$ catat **Laju Pertumbuhan PDRB ADHK Kota Bandung (%)**.
   - Pada portal yang sama $\to$ menu *Kependudukan* / publikasi *Kota Bandung Dalam Angka* $\to$ catat jumlah & **Laju Pertumbuhan Penduduk Kota Bandung (%)**.
3. **Indeks Harga Properti Residensial (`IHPR` Bandung):**
   - Buka **`https://www.bi.go.id/`** $\to$ cari laporan triwulanan **Survei Harga Properti Residensial (SHPR)** $\to$ catat indeks komposit & pertumbuhan YoY Kota Bandung (`2018=100`).
4. **Harga Tanah per Kecamatan Bandung:**
   - Ambil rata-rata (mean) harga tanah Bandung per kecamatan dari artikel riset pasar **Brighton Real Estate (`https://www.brighton.co.id/`)** (tersedia langsung untuk `Sumur Bandung`, `Astana Anyar`, `Regol`, `Cibiru`).
   - Ambil median/titik tengah listing tanah kosong per kecamatan di **Rumah123 (`https://www.rumah123.com/`)** & **99.co (`https://www.99.co/id/`)** untuk `Dago`, `Lengkong`, `Setiabudi`, `Buah Batu`, `Antapani`, `Arcamanik`, lalu cek kesesuaiannya terhadap peta **Zona Nilai Tanah (ZNT) BHUMI ATR/BPN (`https://bhumi.atrbpn.go.id/`)**.
5. **Gabungkan ke CSV & Audit:**
   - Pastikan pemisah desimal memakai titik (`.`), tidak ada missing value, dan simpan ke CSV UTF-8.
   - *(Seluruh tabel angka bersih dan daftar tautan verifikasi sudah dirangkum siap pakai di [`cheatsheet/02_cheatsheet_dataset_dan_sumber.md`](cheatsheet/02_cheatsheet_dataset_dan_sumber.md).)*

---

### C. Instruksi Lengkap untuk Anggota 3 (Saya) — Model Training & Website Interaktif

#### Mulai dari mana?
1. Pahami alur kode di [`land_forecast_pipeline.py`](land_forecast_pipeline.py) (pembersihan data, split kronologis anti-*data leakage*, 4 model Regresi, 5-Fold CV, dan proyeksi jangka panjang).
2. Pahami antarmuka CLI di [`run_forecast.py`](run_forecast.py) dan antarmuka website interaktif di [`app.py`](app.py).
3. Siapkan materi demo live dan jawaban pertanyaan UAS menggunakan [`cheatsheet/03_cheatsheet_training_dan_web.md`](cheatsheet/03_cheatsheet_training_dan_web.md).

#### Alur Implementasi & Pengujian yang Dikerjakan:
1. **Instalasi Environment:** `pip install -r requirements.txt`.
2. **Training & Validasi via CLI (`run_forecast.py`):**
   - Menjalankan training 4 model Regresi dengan pembagian kronologis (`2010–2022` Train = 130 baris, `2023–2025` Unseen Test = 30 baris) + `5-Fold Cross-Validation`.
   - Menghasilkan grafik `outputs/proyeksi_dago_2026.png` dan `outputs/evaluasi_validasi_model.png` untuk lampiran laporan.
3. **Menjalankan Website Interaktif (`app.py`):**
   - Menjalankan `streamlit run app.py` yang memiliki 3 tab interaktif:
     - **Tab 1:** Simulasi beli sekarang vs 5–200 tahun ke depan, slider inflasi & makro, input harga penjual manual, grafik logaritmik, dan tombol download CSV.
     - **Tab 2:** Tabel evaluasi 4 model Regresi, *Actual vs Predicted*, *Residual Plot*, CAGR per kecamatan, dan bobot faktor makro.
     - **Tab 3:** Eksplorasi dataset (upload CSV baru lewat sidebar), grafik tren historis 10 kecamatan, dan rumus LaTeX.
4. **Verifikasi Otomatis:** Menjalankan `python -m unittest discover -s tests -v` sebelum push ke GitHub dan sebelum presentasi UAS.

---

## 2. Dataset yang Diambil & Sumber Resmi untuk Verifikasi Dosen

Seluruh data pada [`data/bandung_land_historical.csv`](data/bandung_land_historical.csv) (**160 baris**) dikumpulkan dari publikasi resmi pemerintah/bank sentral dan portal analisis properti Indonesia, sehingga **dapat diverifikasi langsung oleh dosen**.

### A. Tabel Nilai Makroekonomi & IHPR Bandung (`2010–2025`)

| Tahun | Inflasi YoY BPS (%) | BI-Rate / BI7DRR Des (%) | PDRB ADHK Bandung (%) | Pertumbuhan Penduduk Bandung (%) | IHPR Bandung / BI SHPR (`2018=100`) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2010** | `6.96` | `6.50` | `8.45` | `0.78` | `64.58` *(backcast yoy SHPR)* |
| **2011** | `3.79` | `6.00` | `7.91` | `0.71` | `67.49` *(+4.50% yoy)* |
| **2012** | `4.30` | `5.75` | `8.53` | `0.64` | `71.54` *(+6.00% yoy)* |
| **2013** | `8.38` | `7.50` | `7.84` | `0.57` | `81.20` *(+13.50% yoy puncak boom BI)* |
| **2014** | `8.36` | `7.75` | `7.72` | `0.50` | `87.29` *(+7.50% yoy)* |
| **2015** | `3.35` | `7.50` | `7.64` | `0.43` | `91.65` *(+5.00% yoy)* |
| **2016** | `3.02` | `4.75` | `7.79` | `0.66` | `93.83` *(+2.38% yoy TW IV BI)* |
| **2017** | `3.61` | `4.25` | `7.21` | `0.40` | `97.11` *(+3.50% yoy TW IV BI)* |
| **2018** | `3.13` | `6.00` | `7.07` | `-0.17` | **`100.00`** *(Tahun Dasar SHPR BI; +2.98% yoy)* |
| **2019** | `2.72` | `5.00` | `6.79` | `-0.93` | **`102.46`** *(rata-rata 3 tipe Bandung TW IV BI)* |
| **2020** | `1.68` | `3.75` | `-2.28` | `1.19` | **`103.88`** *(rata-rata 3 tipe Bandung TW IV BI)* |
| **2021** | `1.87` | `3.50` | `3.76` | `0.96` | **`105.39`** *(rata-rata 3 tipe Bandung TW IV BI)* |
| **2022** | `5.51` | `5.50` | `5.41` | `1.27` | **`108.65`** *(rata-rata 3 tipe Bandung TW IV BI)* |
| **2023** | `2.61` | `6.00` | `5.07` | `0.91` | **`108.43`** *(komposit Bandung TW IV BI)* |
| **2024** | `1.57` | `6.00` | `4.99` | `1.44` | **`109.91`** *(komposit Bandung TW IV BI)* |
| **2025** | `2.92` | `4.75` | `5.29` | `1.04` | **`110.82`** *(`109.91 × 1.0083`, yoy TW IV 2025 BI)* |

### B. Harga Acuan Tanah 10 Kecamatan Bandung & Sumber Verifikasinya

| Kecamatan | Tahun Acuan | Harga Acuan ($\text{Jt Rp}/\text{m}^2$) | Rentang / Nilai Sumber Asli | Sumber Verifikasi |
| :--- | :---: | :---: | :--- | :--- |
| **Sumur Bandung** | `2023` | `12.43` | Mean terpublikasi **Rp 12.425.000/$\text{m}^2$** | **Brighton Real Estate** (`https://www.brighton.co.id/`) |
| **Astana Anyar** | `2023` | `10.57` | Mean terpublikasi **Rp 10.567.860/$\text{m}^2$** | **Brighton Real Estate** (`https://www.brighton.co.id/`) |
| **Regol** | `2023` | `10.19` | Mean terpublikasi **Rp 10.186.790/$\text{m}^2$** | **Brighton Real Estate** (`https://www.brighton.co.id/`) |
| **Cibiru** | `2023` | `3.97` | Mean terpublikasi **Rp 3.970.130/$\text{m}^2$** | **Brighton Real Estate** (`https://www.brighton.co.id/`) |
| **Lengkong** | `2024` | `12.00` | Titik tengah kisaran NJOP **Rp 6–18 Jt/$\text{m}^2$** | **Bapenda / Rumah123 / 99.co** |
| **Dago** | `2024` | `10.50` | Titik tengah kisaran **Rp 6–15 Jt/$\text{m}^2$** | **Rumah123 & 99.co** |
| **Setiabudi** | `2024` | `8.25` | Titik tengah kisaran **Rp 4.5–12 Jt/$\text{m}^2$** | **Rumah123** |
| **Buah Batu** | `2024` | `7.00` | Titik tengah kisaran **Rp 4–10 Jt/$\text{m}^2$** | **Rumah123 & 99.co** |
| **Antapani** | `2024` | `6.75` | Titik tengah kisaran **Rp 5–8.5 Jt/$\text{m}^2$** | **Rumah123 & 99.co** |
| **Arcamanik** | `2024` | `5.50` | Titik tengah kisaran **Rp 4–7 Jt/$\text{m}^2$** | **Rumah123 & 99.co** |

---

## 3. Struktur Proyek

```text
tubesaihargatanahbandung/
├── cheatsheet/
│   ├── README.md                              # Peta folder cheatsheet tim (3 orang)
│   ├── 01_cheatsheet_perhitungan_manual.md    # Kunci hitung manual & rumus lengkap (Anggota 1)
│   ├── 02_cheatsheet_dataset_dan_sumber.md    # Kunci sumber dataset & verifikasi (Anggota 2)
│   ├── 03_cheatsheet_training_dan_web.md      # Kunci arsitektur kode, web, & Q&A UAS (Anggota 3)
│   ├── ringkasan_evaluasi_4_model.csv         # Tabel metrik akhir 4 model Regresi
│   └── hasil_proyeksi_dago_200m2.csv          # Tabel simulasi beli 2026 vs +5..+100 tahun
├── data/
│   ├── bandung_land_historical.csv            # Dataset terverifikasi (160 baris, 2010–2025)
│   └── template_input_manual.csv              # Template CSV untuk survei manual baru
├── outputs/
│   ├── proyeksi_dago_2026.png                 # Grafik proyeksi jangka panjang & 4 model
│   └── evaluasi_validasi_model.png            # Grafik R², Actual vs Predicted, & Residual Plot
├── tests/
│   └── test_forecast_pipeline.py              # Unit test otomatis pipeline, CLI, & Streamlit
├── app.py                                     # Website interaktif Streamlit (3 tab)
├── land_forecast_pipeline.py                  # Core ML pipeline (4 model Regresi murni)
├── run_forecast.py                            # Script Python CLI & mode interaktif terminal
├── PANDUAN_AMBIL_DATASET.md                   # Panduan pengumpulan data manual dari internet
├── requirements.txt                           # Dependensi Python
└── README.md                                  # Dokumentasi utama & pembagian tugas tim
```

---

## 4. Cara Instalasi & Menjalankan Program

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Website Interaktif (Streamlit)
```bash
streamlit run app.py
```

### 3. Menjalankan Script Python (CLI / Terminal)
Mode interaktif:
```bash
python run_forecast.py
```

Mode CLI langsung dengan ekspor grafik untuk laporan:
```bash
python run_forecast.py --kecamatan Dago --luas 200 --tahun-beli 2026 --horizon 5 10 25 50 100 --inflasi 3.5 --plot --non-interactive
```

### 4. Menjalankan Pengujian Otomatis
```bash
python -m unittest discover -s tests -v
```
