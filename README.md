# BumiPrice Long-Horizon — Prediksi Pola & Proyeksi Harga Tanah Bandung (Python + Streamlit)

Proyek **Tugas Besar Kecerdasan Buatan (Semester Ganjil 2026/2027)** — Topik **Pengenalan Pola berbasis Pembelajaran Mesin (Regresi)** untuk mengenali pola historis harga tanah per $\text{m}^2$ di Kota Bandung (`2010–2025`, `160` sampel) dengan faktor makroekonomi (**inflasi, BI-Rate, PDRB, pertumbuhan penduduk, dan indeks infrastruktur**), membandingkan **harga saat beli sekarang vs 5 hingga 100+ tahun ke depan** (Nilai Nominal vs Daya Beli Riil), serta menyediakan **script CLI Python** dan **website interaktif Streamlit**.

---

## 1. Metodologi, Model Regresi, & Ringkasan Evaluasi

### A. Tahapan Pengolahan Data & Pencegahan *Data Leakage*
1. **Rekonstruksi Harga Tanah Historis (*Backcasting* IHPR):**
   $$P_{t,k} = P_{\text{acuan}, k} \times \frac{\text{IHPR}_t}{\text{IHPR}_{\text{tahun acuan } k}}$$
2. **Indeks Inflasi Kumulatif ($I_t$) & Harga Riil ($P^{\text{riil}}_t$):**
   $$I_{2010} = 1.0, \qquad I_t = I_{t-1} \times \left(1 + \frac{\pi_t}{100}\right), \qquad P^{\text{riil}}_t = \frac{P^{\text{nominal}}_t}{I_t}$$
3. **Split Kronologis & Cross-Validation:**
   - **Data Training:** `2010–2022` (`130` baris = `13` tahun × `10` kecamatan) + `5-Fold Cross-Validation`.
   - **Unseen Future Test:** `2023–2025` (`30` baris = `3` tahun × `10` kecamatan).
   - Seluruh `SimpleImputer`, `StandardScaler`, dan `OneHotEncoder` dibungkus dalam `sklearn.pipeline.Pipeline` dan hanya di-*fit* pada data latih.

### B. Empat Variasi Model Regresi & Hasil Evaluasi
1. **Regresi Log-Linear Makro (Model Utama — `LogLinearMacroRegressor`):** memodelkan $\ln(P^{\text{riil}}_{t,k})$ per kecamatan terhadap tren waktu (`Ridge α=1.0`) + deviasi 4 faktor makro (`Ridge α=5.0`), lalu merekonstruksi harga nominal dengan inflasi majemuk ke tahun target.
2. **Regresi Linier Sederhana:** $\hat{y} = b_0 + b_1 \cdot (\text{tahun} - 2010)$ sebagai baseline 1 fitur waktu.
3. **Regresi Linier Berganda (OLS):** menggabungkan `tahun_relatif`, 5 faktor makroekonomi, dan *One-Hot Encoding* `10` kecamatan.
4. **Regresi Polinomial Derajat 2:** memperluas fitur numerik dengan suku kuadratik & interaksi (`Ridge α=15.0`).

| Model Regresi | Train $R^2$ | 5-Fold CV $R^2$ | Test $R^2$ | Test MSE | Test RMSE ($\text{Jt/m}^2$) | Test MAE ($\text{Jt/m}^2$) | Status Generalisasi |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Regresi Log-Linear Makro (Utama)** | **`0.9969`** | **`0.9941`** | **`0.9308`** | **`0.5176`** | **`0.7195`** | **`0.6654`** | **Good Fit (Stabil)** |
| Regresi Linier Sederhana | `0.1898` | `0.1124` | `-0.0961` | `8.1954` | `2.8628` | `2.4567` | Underfitting |
| Regresi Linier Berganda (OLS) | `0.9730` | `0.9626` | `0.8532` | `1.0979` | `1.0478` | `0.9243` | Good Fit (Stabil) |
| Regresi Polinomial (Deg 2) | `0.7528` | `0.6123` | `0.5767` | `3.1651` | `1.7791` | `1.5166` | Indikasi Overfitting |

---

## 2. Dataset & Sumber Resmi untuk Verifikasi

Seluruh data utama pada [`Datafix/Tabel_Bab_Data_BumiPrice_Bandung.xlsx`](Datafix/Tabel_Bab_Data_BumiPrice_Bandung.xlsx) (sheet `Dataset_160_Baris`) dan catatan sumber [`Datafix/Sumber_Data.txt`](Datafix/Sumber_Data.txt) (**160 baris = 16 tahun `2010–2025` × 10 kecamatan**) berasal dari publikasi resmi pemerintah, bank sentral, dan riset pasar properti Indonesia. Parameter makro pada simulasi web dan CLI dikalibrasi otomatis dari dataset historis ini (`inflasi majemuk 2010–2025 = 3.77%/thn`; data aktual terakhir `2025`: BI-Rate `4.75%`, PDRB `5.29%`, pertumbuhan penduduk `1.04%`).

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
├── Datafix/
│   ├── Tabel_Bab_Data_BumiPrice_Bandung.xlsx  # Workbook Excel sumber data utama (160 baris)
│   └── Sumber_Data.txt                        # Daftar rujukan resmi sumber dataset
├── data/
│   ├── bandung_land_historical.csv            # Cadangan CSV historis (160 baris, 2010–2025)
│   └── template_input_manual.csv              # Template kolom CSV untuk unggah dataset kustom
├── hitunganmanual/
│   └── Perhitungan_Manual_BumiPrice.xlsx      # Dokumen Excel perhitungan manual 4 model
├── outputs/
│   ├── proyeksi_dago_2026.png                 # Grafik proyeksi jangka panjang & 4 model
│   └── evaluasi_validasi_model.png            # Grafik R², Actual vs Predicted, & Residual Plot
├── tests/
│   └── test_forecast_pipeline.py              # Unit test otomatis pipeline, CLI, & Streamlit
├── .streamlit/
│   └── config.toml                            # Konfigurasi tema Light Mode aplikasi Streamlit
├── Analisis_Regresi_BumiPrice_Bandung.pptx    # Slide presentasi hasil analisis & proyeksi
├── app.py                                     # Website interaktif Streamlit (4 tab)
├── generate_ppt.py                            # Script generator slide presentasi tersinkronisasi
├── land_forecast_pipeline.py                  # Core ML pipeline (4 model Regresi murni)
├── run_forecast.py                            # Script Python CLI & mode interaktif terminal
├── requirements.txt                           # Dependensi Python
└── README.md                                  # Dokumentasi proyek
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
Aplikasi menyediakan 4 tab utama: **Simulasi Beli vs Masa Depan**, **Validasi & Evaluasi Model Regresi**, **Eksplorasi Dataset & Rumus Teori**, dan **Kamus Istilah**.

### 3. Menjalankan Script Python (CLI / Terminal)
Mode interaktif:
```bash
python run_forecast.py
```

Mode CLI langsung dengan ekspor grafik untuk laporan:
```bash
python run_forecast.py --kecamatan Dago --luas 200 --tahun-beli 2026 --horizon 5 10 25 50 100 --plot --non-interactive
```

### 4. Menjalankan Pengujian Otomatis
```bash
python -m unittest discover -s tests -v
```
