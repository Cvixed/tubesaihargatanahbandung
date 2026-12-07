# Cheatsheet Anggota 3 (Anda) — Model Training, Website Interaktif, & Q&A UAS

Dokumen ini adalah pegangan lengkap untuk **Anggota 3** yang bertanggung jawab atas kode program Python, proses training & validasi model Regresi, website interaktif Streamlit, dan demo saat presentasi / UAS.

---

## 1. Arsitektur Kode yang Sudah Dibangun

1. [`../land_forecast_pipeline.py`](../land_forecast_pipeline.py) — **Mesin AI & Pipeline Regresi**:
   - `load_and_clean_dataset()`: validasi kolom wajib (`tahun`, `kecamatan`, `harga_per_m2_juta`), mengisi kolom makro opsional jika ada CSV baru yang belum lengkap, dan menghitung `indeks_inflasi_kumulatif`, `harga_riil_juta`, dan `log_harga_riil`.
   - `_split_train_test_chronological()`: membagi dataset **secara kronologis** (`2010–2022` Train vs `2023–2025` Unseen Test) **sebelum** `StandardScaler` / `OneHotEncoder` di-fit, sehingga **0% data leakage**.
   - `LogLinearMacroRegressor`: estimator kustom kompatibel Scikit-Learn (`BaseEstimator`, `RegressorMixin`) dengan 2 tahap (*time-trend per kecamatan* + *macro residual Ridge*) agar koefisien tren waktu tidak rusak oleh multikolinearitas makro.
   - `train_and_evaluate_models()`: melatih dan mengevaluasi 4 model Regresi (`Regresi Log-Linear Makro`, `Regresi Linier Sederhana`, `Regresi Linier Berganda OLS`, `Regresi Polinomial Deg 2`) dengan **5-Fold Cross-Validation** dan **4 metrik** (`MSE`, `RMSE`, `MAE`, `R²`).
   - `project_land_horizon()`: menghitung proyeksi dari `buy_year` hingga `+5..+200` tahun ke depan (Nominal, Daya Beli Riil, Kelipatan, CAGR, Konservatif–Optimis, serta perbandingan 4 model).
2. [`../run_forecast.py`](../run_forecast.py) — **Script CLI / Terminal**:
   - Bisa dijalankan interaktif (`python run_forecast.py`) atau langsung via flag (`--kecamatan Dago --luas 200 --horizon 5 10 25 50 100 --inflasi 3.5 --plot --non-interactive`).
   - Menghasilkan 2 grafik siap laporan di folder `outputs/`: `proyeksi_<kecamatan>_<tahun>.png` dan `evaluasi_validasi_model.png`.
3. [`../app.py`](../app.py) — **Website Interaktif (100% Python + Streamlit)**:
   - Jalankan dengan `streamlit run app.py`.
   - Tab 1: Simulasi interaktif beli sekarang vs masa depan (slider inflasi, BI-Rate, PDRB, penduduk, infrastruktur, input harga penjual manual, download CSV).
   - Tab 2: Evaluasi 4 model Regresi, *Actual vs Predicted*, *Residual Plot*, CAGR riil per kecamatan, bobot makro.
   - Tab 3: Eksplorasi dataset, grafik tren historis 10 kecamatan, unduh dataset bersih, dan rumus LaTeX.

---

## 2. Skenario Demo Live Saat Video Presentasi & UAS

1. **Tunjukkan CLI (`run_forecast.py`):**
   ```bash
   python run_forecast.py --kecamatan Dago --luas 200 --tahun-beli 2026 --horizon 5 10 25 50 100 --inflasi 3.5 --plot --non-interactive
   ```
   Soroti `Test R² = 0.9181`, `5-Fold CV R² = 0.9938`, dan perbandingan `2026 (Rp 2.43 Miliar)` vs `2126 (Rp 114.19 Miliar nominal / Rp 3.66 Miliar riil)`.
2. **Tunjukkan Website (`streamlit run app.py`):**
   - Ubah slider **Inflasi** dari `3.5%` menjadi `5.5%` untuk membuktikan perubahan langsung harga nominal 100 tahun ke depan sedangkan daya beli riil tetap stabil.
   - Buka **Tab 2** dan tunjukkan *Actual vs Predicted* serta alasan *Polinomial Deg 2* gagal di tahun `2126`.
3. **Tunjukkan Unit Test (`python -m unittest discover -s tests -v`):**
   - Membuktikan seluruh logika proyeksi, diskonto inflasi, syarat $\ge 100$ sampel, dan rendering Streamlit teruji otomatis (`6/6 OK`).

---

## 3. Bank Tanya-Jawab UAS dengan Dosen

- **T: Mengapa tidak memakai Random Forest atau Neural Network?**
  **J:** Pertama, sesuai ketentuan PDF Tugas Besar topik Pengenalan Pola wajib menggunakan algoritma materi kelas (**Regresi**). Kedua, model pohon seperti Random Forest tidak bisa mengekstrapolasi nilai di luar tahun latih maksimum (`2025`), sehingga prediksinya akan datar sampai tahun `2126`.
- **T: Mengapa Regresi Log-Linear lebih baik daripada Linier Berganda dan Polinomial untuk 100 tahun?**
  **J:** Inflasi dan pertumbuhan ekonomi bekerja secara **majemuk (eksponensial)**, bukan aditif. Regresi Linier Berganda hanya membentuk garis lurus, sedangkan Regresi Polinomial derajat 2 melengkung turun akibat melambatnya IHPR 2018–2022 hingga memprediksi harga jatuh di tahun `2126`. Log-Linear pada $\ln(\text{harga\_riil})$ menjamin pertumbuhan majemuk yang positif dan stabil secara matematis.
- **T: Bagaimana mencegah *data leakage* saat preprocessing dan validasi?**
  **J:** Split data dilakukan secara **kronologis** (`2010–2022` Train vs `2023–2025` Unseen Test) sebelum melakukan `StandardScaler` maupun `OneHotEncoder`, dan seluruh transformasi dibungkus di dalam `sklearn.pipeline.Pipeline` saat `5-Fold Cross-Validation`.
- **T: Mengapa nilai nominal tahun 2126 terlihat sangat besar (`Rp 114.19 Miliar`), padahal nilai riilnya `Rp 3.66 Miliar`?**
  **J:** Karena efek inflasi majemuk $3.5\%/\text{tahun}$ selama 100 tahun ($1.035^{100} \approx 31.19\times$). Memisahkan **Nilai Nominal** dan **Daya Beli Riil** membantu pengguna memahami nilai aset sebenarnya tanpa tertipu ilusi inflasi.
