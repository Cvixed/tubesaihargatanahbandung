# Cheatsheet Anggota 1 — Perhitungan Manual & Landasan Teoritis Lengkap

Dokumen ini berisi **semua rumus matematis beserta hasil hitungan manual yang sudah diverifikasi 100% cocok** dengan kode Python pada [`land_forecast_pipeline.py`](../land_forecast_pipeline.py).

---

## 1. Rumus & Contoh Hitung Manual Rekonstruksi Harga Historis (*Backcasting* IHPR)

**Rumus:**
$$\text{Harga}_{t,k} = \text{Harga Acuan}_{k} \times \frac{\text{IHPR}_t}{\text{IHPR}_{\text{tahun acuan } k}}$$

**Contoh Uji (Kecamatan `Dago`, acuan 2024 = `10.50` Juta/$\text{m}^2$, $\text{IHPR}_{2024} = 109.91$):**
- **Tahun 2010** ($\text{IHPR}_{2010} = 64.58$):
  $$\text{Harga}_{2010,\text{Dago}} = 10.50 \times \frac{64.58}{109.91} = 6.1695 \approx \mathbf{6.17\text{ Juta/m}^2}$$
- **Tahun 2018** ($\text{IHPR}_{2018} = 100.00$):
  $$\text{Harga}_{2018,\text{Dago}} = 10.50 \times \frac{100.00}{109.91} = 9.5533 \approx \mathbf{9.55\text{ Juta/m}^2}$$
- **Tahun 2025** ($\text{IHPR}_{2025} = 110.82$):
  $$\text{Harga}_{2025,\text{Dago}} = 10.50 \times \frac{110.82}{109.91} = 10.5869 \approx \mathbf{10.59\text{ Juta/m}^2}$$

*(Semua angka cocok persis dengan baris `Dago` di `data/bandung_land_historical.csv`!)*

---

## 2. Rumus & Tabel Eksak Indeks Inflasi Kumulatif ($I_t$) dan Harga Riil

**Rumus:**
$$I_{t_0} = 1.0, \qquad I_t = I_{t-1} \times \left(1 + \frac{\pi_t}{100}\right), \qquad P^{\text{riil}}_t = \frac{P^{\text{nominal}}_t}{I_t}$$

**Contoh Hitung Manual 4 Tahun Pertama:**
- $I_{2010} = 1.000000$
- $I_{2011} = 1.000000 \times (1 + 0.0379) = \mathbf{1.037900}$
- $I_{2012} = 1.037900 \times (1 + 0.0430) = \mathbf{1.082530}$
- $I_{2013} = 1.082530 \times (1 + 0.0838) = \mathbf{1.173246}$

**Daftar Indeks Inflasi Kumulatif Lengkap (`2010–2025`):**
| Tahun | Inflasi $\pi_t$ (%) | $I_t$ Kumulatif | Harga Nominal Dago ($\text{Jt/m}^2$) | Harga Riil Dago $P^{\text{riil}}_t$ ($\text{Jt/m}^2$) | $\ln(P^{\text{riil}}_t)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2010 | 6.96 | `1.000000` | `6.17` | `6.1700` | `1.8197` |
| 2015 | 3.35 | `1.313919` | `8.76` | `6.6671` | `1.8972` |
| 2018 | 3.13 | `1.446361` | `9.55` | `6.6028` | `1.8875` |
| 2020 | 1.68 | `1.510662` | `9.92` | `6.5667` | `1.8820` |
| 2023 | 2.61 | `1.666084` | `10.36` | `6.2182` | `1.8275` |
| 2024 | 1.57 | `1.692241` | `10.50` | `6.2048` | `1.8253` |
| 2025 | 2.92 | `1.741655` | `10.59` | `6.0804` | `1.8051` |

---

## 3. Persamaan & Konsep 4 Model Regresi

### A. Regresi Linier Sederhana (Baseline 1 Fitur Waktu)
$$\hat{y} = b_0 + b_1 \cdot (\text{tahun} - 2010)$$
Hasil OLS pada data training (`2010–2022`, $n=130$):
$$\hat{y} = 5.4274 + 0.2971 \times t_{\text{relatif}}$$
- Uji substitusi tahun `2026` ($t_{\text{relatif}} = 2026 - 2010 = 16$):
  $$\hat{y}_{2026} = 5.4274 + 0.2971(16) = 10.1810\text{ Juta/m}^2 \implies 200\text{ m}^2 = \mathbf{Rp\ 2{,}036.26\text{ Juta}}$$
  *(Mengapa akurasinya buruk / Underfitting dengan Test $R^2 = -0.0961$? Karena semua kecamatan dipaksa memakai garis rata-rata yang sama, padahal `Sumur Bandung` ~Rp 12 Jt/m² dan `Cibiru` ~Rp 4 Jt/m²!)*

### B. Regresi Linier Berganda (OLS)
$$\hat{y} = b_0 + b_1 t_{\text{relatif}} + \sum_{j=1}^{5} b_j x_{\text{makro},j} + \sum_{k} b_k D_k$$
Parameter dicari dengan meminimalkan *Sum of Squared Errors*: $\hat{\mathbf{b}} = (X^T X)^{-1} X^T \mathbf{y}$.
- Akurasi bagus pada rentang historis (`Test R² = 0.8722`), namun proyeksi 100 tahun hanya naik **aditif (garis lurus)** sehingga kurang mencerminkan sifat majemuk (*compounding*) inflasi.

### C. Regresi Polinomial (Derajat $d = 2$ + Ridge $\alpha = 15$)
$$\hat{y} = b_0 + \sum_{j} b_j z_j + \sum_{j} b_{jj} z_j^2 + \sum_{j<m} b_{jm} z_j z_m + \sum_k b_k D_k$$
- **Temuan Penting untuk Presentasi:** Pada data uji 2023–2025, Test $R^2 = 0.7497$ (*Indikasi Overfitting* vs Train $R^2 = 0.9438$). Karena suku kuadratik $t^2$ bernilai negatif (efek melambatnya IHPR 2018–2022), jika diekstrapolasi ke tahun `2126` (`+100 thn`), kurvanya **berbalik turun drastis** hingga batas bawah `Rp 10.00 Juta`! Ini bukti kuat mengapa Polinomial derajat $\ge 2$ berbahaya untuk ekstrapolasi jangka sangat panjang.

### D. Regresi Log-Linear Makro (Model Utama — `LogLinearMacroRegressor`)
- **Tahap 1 (Tren Eksponensial Riil per Kecamatan):**
  $$\ln(\hat{P}^{\text{riil}}_{t,k}) = \beta_0 + \beta_k + (\gamma_0 + \gamma_k)(t - t_0)$$
  Dari kemiringan $\text{slope}_k = \gamma_0 + \gamma_k$, laju pertumbuhan riil per tahun (**CAGR Riil**) diperoleh melalui:
  $$\text{CAGR Riil}_k = \left(e^{\text{slope}_k} - 1\right) \times 100\%$$
  Untuk **Dago**, model mempelajari $\text{CAGR Riil} = \mathbf{+0.41\%/\text{tahun}}$ di atas inflasi.
- **Tahap 2 (Penyesuaian Deviasi Makro dengan Ridge $\alpha=5.0$):**
  Menambahkan koreksi residual dari `bi_rate_persen` (`+0.628%`), `pertumbuhan_pdrb_persen` (`-0.107%`), `pertumbuhan_penduduk_persen` (`-1.494%`), dan `indeks_infrastruktur` (`+1.592%` per +1 poin skor).
- **Tahap 3 (Rekonstruksi Nominal Jangka Panjang):**
  $$\hat{P}^{\text{nominal}}_{T} = \exp\left(\widehat{\ln P^{\text{riil}}_T}\right) \times I_{2025} \times \left(1 + \frac{\pi_{\text{asumsi}}}{100}\right)^{T - 2025}$$

---

## 4. Hitung Manual Metrik Evaluasi (Contoh Sampel Dago Test 2023–2025)

**Rumus 4 Metrik Wajib:**
$$\text{MSE} = \frac{1}{n}\sum_{i=1}^n (y_i - \hat{y}_i)^2, \quad \text{RMSE} = \sqrt{\text{MSE}}, \quad \text{MAE} = \frac{1}{n}\sum_{i=1}^n |y_i - \hat{y}_i|, \quad R^2 = 1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$$

**Contoh Hitung Manual pada 3 Data Unseen Test `Dago` (`2023–2025`) untuk Model Utama:**
| Tahun | Aktual $y_i$ | Prediksi $\hat{y}_i$ | Error $e_i = y_i - \hat{y}_i$ | $|e_i|$ | $e_i^2$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2023 | `10.36` | `11.1566` | `-0.7966` | `0.7966` | `0.634572` |
| 2024 | `10.50` | `11.2977` | `-0.7977` | `0.7977` | `0.636325` |
| 2025 | `10.59` | `11.6595` | `-1.0695` | `1.0695` | `1.143830` |

- $\text{MAE}_{\text{Dago Test}} = \frac{0.7966 + 0.7977 + 1.0695}{3} = \mathbf{0.8879\text{ Juta/m}^2}$
- $\text{MSE}_{\text{Dago Test}} = \frac{0.634572 + 0.636325 + 1.143830}{3} = \mathbf{0.8049\text{ (Juta/m}^2)^2}$
- $\text{RMSE}_{\text{Dago Test}} = \sqrt{0.8049} = \mathbf{0.8972\text{ Juta/m}^2}$

**Hasil Lengkap Seluruh 30 Data Unseen Test (`2023–2025 × 10 Kecamatan`):**
| Model Regresi | Train $R^2$ | 5-Fold CV $R^2$ | Test $R^2$ | Test MSE | Test RMSE ($\text{Jt/m}^2$) | Test MAE ($\text{Jt/m}^2$) | Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Regresi Log-Linear Makro (Utama)** | **`0.9967`** | **`0.9938`** | **`0.9181`** | **`0.6123`** | **`0.7825`** | **`0.7355`** | **Good Fit (Stabil)** |
| Regresi Linier Sederhana | `0.1898` | `0.1124` | `-0.0961` | `8.1954` | `2.8628` | `2.4567` | Underfitting |
| Regresi Linier Berganda (OLS) | `0.9893` | `0.9854` | `0.8722` | `0.9556` | `0.9776` | `0.9243` | Good Fit (Stabil) |
| Regresi Polinomial (Deg 2) | `0.9438` | `0.9178` | `0.7497` | `1.8716` | `1.3680` | `1.0654` | Indikasi Overfitting |

---

## 5. Hitung Manual Proyeksi 100 Tahun (Kasus Beli Dago $200\text{ m}^2$ Tahun `2026`, Inflasi `3.5%/thn`)

1. **Modal Beli Awal (`2026`, $h=0$):**
   - Estimasi model = `Rp 12.16585 Jt/m²` $\times 200\text{ m}^2 = \mathbf{Rp\ 2{,}433.17\text{ Juta}}$ (**Rp 2.43 Miliar**).
2. **Pertumbuhan Majemuk Tahunan Model:**
   - Pertumbuhan riil Dago $\approx 0.405\%/\text{thn}$, Inflasi asumsi $= 3.50\%/\text{thn}$.
   - **CAGR Nominal:** $(1 + 0.035) \times (1 + 0.00405) - 1 = \mathbf{3.92\%/\text{tahun}}$.
3. **Verifikasi Nilai Tahun `2126` ($h = 100$ tahun):**
   - **Nilai Nominal:**
     $$V_{\text{nom}, 2126} = 2{,}433.17 \times (1.0392)^{100} \approx \mathbf{Rp\ 114{,}188.66\text{ Juta}} = \mathbf{Rp\ 114.19\text{ Miliar}}\quad (\mathbf{46.93\times}\text{ lipat})$$
   - **Diskonto ke Daya Beli Riil Tahun `2026`:**
     $$V_{\text{riil}, 2126} = \frac{114{,}188.66}{(1 + 0.035)^{100}} = \frac{114{,}188.66}{31.1914} = \mathbf{Rp\ 3{,}660.90\text{ Juta}} = \mathbf{Rp\ 3.66\text{ Miliar}}\quad (\mathbf{1.50\times}\text{ lipat})$$
   - **Skenario Konservatif ($-1.2\%/\text{thn}$) & Optimis ($+1.2\%/\text{thn}$):**
     - Konservatif: $114{,}188.66 \times (0.988)^{100} = \mathbf{Rp\ 34{,}144.24\text{ Juta}}$ (**Rp 34.14 Miliar**)
     - Optimis: $114{,}188.66 \times (1.012)^{100} = \mathbf{Rp\ 376{,}421.32\text{ Juta}}$ (**Rp 376.42 Miliar**)

Semua hasil di atas tersedia dalam format CSV siap salin di [`hasil_proyeksi_dago_200m2.csv`](hasil_proyeksi_dago_200m2.csv).
