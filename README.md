# BumiPrice — Sistem Prediksi Harga Tanah & Rumah di Bandung Berbasis Regresi Terawasi (*White-Box Machine Learning*)

> **Tugas Besar Mata Kuliah Kecerdasan Buatan — Pengenalan Pola**  
> **Topik:** Valuasi Harga Properti (Tanah & Rumah) Wilayah Kota dan Kabupaten Bandung Menggunakan *Multiple Linear Regression*, *Polynomial Regression (Degree 2)*, dan *Ridge Regression (L2)*

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?logo=fastapi&logoColor=white)
![Plotly.js](https://img.shields.io/badge/Plotly.js-2.35.2-3F4F75?logo=plotly&logoColor=white)
![Model](https://img.shields.io/badge/Best%20Model-Polynomial%20Degree%202%20(R%C2%B2%20%3D%200.9403)-0F766E)

---

## Abstrak

Penentuan nilai pasar wajar properti (tanah dan rumah) di wilayah Bandung Raya memiliki tingkat kompleksitas tinggi karena dipengaruhi oleh interaksi non-linear antara faktor lokasi antar-kecamatan, dimensi fisik (luas tanah, luas bangunan, jumlah kamar), tipe properti, serta status legalitas sertifikat. **BumiPrice** adalah sistem prediksi harga properti berbasis pembelajaran mesin terawasi (*supervised machine learning*) yang dirancang khusus menggunakan keluarga algoritma regresi *white-box* yang transparan dan dapat diaudit secara matematis: **Multiple Linear Regression (OLS)** sebagai *baseline* utama, **Polynomial Regression (Degree 2)** untuk menangkap kurvatur kuadratik dan interaksi fitur numerik, serta **Ridge Regression (L2)** dengan seleksi hyperparameter $\alpha$ melalui *5-Fold Cross-Validation* (`RidgeCV`) untuk meredam multikolinearitas.

Seluruh eksperimen dijalankan pada dataset `data/bandung_property.csv` ($N = 500$ sampel, 12 kecamatan Bandung, 8 kolom fitur dan target) dengan penerapan ketat prinsip *Strict Featurization Ordering* (*stratified train–test split* 80:20 sebelum *fitting* seluruh transformer untuk mencegah *data leakage*) dan validasi silang 5-Fold pada partisi latih ($N_{\text{train}} = 400$, $N_{\text{test}} = 100$). Hasil evaluasi menunjukkan ketiga model melampaui *Naive Mean Baseline* (`DummyRegressor`, Test $R^2 = -0{,}000024$, RMSE = Rp 1.255,92 Juta, MAPE = 35,50%) dengan penurunan RMSE sebesar ~75,5%. Berdasarkan kriteria *Lowest Test RMSE* (*Highest Test $R^2$*), **Polynomial Regression (Degree 2)** terpilih sebagai model utama dengan **Test $R^2 = 0{,}9403$**, **Test RMSE = Rp 306,92 Juta**, **Test MAE = Rp 248,93 Juta**, dan **Test MAPE = 8,70%**, sementara **Ridge Regression ($\alpha^* = 0{,}5$)** mencatatkan stabilitas validasi silang tertinggi (**5-Fold CV $R^2 = 0{,}9236 \pm 0{,}0072$**) serta Test MAE dan MAPE terendah (**Rp 247,08 Juta** dan **8,70%**). Sistem disajikan secara *end-to-end* melalui REST API **FastAPI**, antarmuka web interaktif berbasis **Tailwind CSS + Plotly.js**, serta modul narasi analitik opsional (`/explain-ai`) yang terikat penuh (*grounded*) pada keluaran deterministik Scikit-Learn.

---

## Daftar Isi

1. [Latar Belakang, Rumusan Masalah, & Tujuan](#1-latar-belakang-rumusan-masalah--tujuan)
2. [Sumber Data, Skema Fitur, & Transparansi Metodologi](#2-sumber-data-skema-fitur--transparansi-metodologi)
3. [Arsitektur Sistem & Alur Pembelajaran Mesin](#3-arsitektur-sistem--alur-pembelajaran-mesin)
4. [Landasan Teori & Formulasi Matematis](#4-landasan-teori--formulasi-matematis)
5. [Hasil Eksperimen & Analisis Mendalam](#5-hasil-eksperimen--analisis-mendalam)
6. [Dokumentasi REST API & Antarmuka Web](#6-dokumentasi-rest-api--antarmuka-web)
7. [Panduan Instalasi, Penggunaan, & Pengujian Otomatis](#7-panduan-instalasi-penggunaan--pengujian-otomatis)
8. [Keterbatasan (*Limitations*) & Rencana Pengembangan (*Future Work*)](#8-keterbatasan-limitations--rencana-pengembangan-future-work)
9. [Daftar Pustaka](#9-daftar-pustaka)

---

## 1. Latar Belakang, Rumusan Masalah, & Tujuan

### 1.1 Latar Belakang Konteks Valuasi Properti Bandung

Kota Bandung dan kawasan penyangga Kabupaten Bandung (Bandung Raya) merupakan salah satu pusat pertumbuhan ekonomi, pendidikan tinggi, pariwisata, dan hunian terpadat di Jawa Barat sebagaimana tercermin pada data statistik kewilayahan Badan Pusat Statistik (BPS) Kota Bandung. Kondisi geografis dan tata ruang Bandung memunculkan disparitas nilai lahan yang tajam antar-koridor: kawasan Bandung Utara dan pusat kota seperti **Dago, Cidadap, Setiabudi, dan Lengkong** memiliki nilai tanah premium karena faktor aksesibilitas, prestise lingkungan, dan ketersediaan lahan terbatas; sedangkan koridor pengembangan Bandung Timur dan Selatan seperti **Antapani, Buah Batu, Arcamanik, Gedebage, hingga Bojongsoang** memiliki rentang valuasi lebih terjangkau dengan dinamika pertumbuhan infrastruktur yang tinggi.

Dalam praktik penilaian properti konvensional, estimasi harga sering kali bergantung pada perbandingan subjektif (*comparable sales*) atau sekadar mengacu pada Nilai Jual Objek Pajak (NJOP) dan peta Zona Nilai Tanah (ZNT) Kementerian ATR/BPN yang bersifat agregat per zona. Pembeli, penjual, maupun analis properti membutuhkan sistem pendukung keputusan yang objektif, cepat, terukur kesalahannya (*quantified uncertainty*), dan mampu menjelaskan secara transparan kontribusi setiap atribut properti terhadap estimasi harga.

### 1.2 Alasan Pemilihan Model Regresi *White-Box* Dibanding *Black-Box*

Sejalan dengan ruang lingkup mata kuliah **Kecerdasan Buatan — Pengenalan Pola**, BumiPrice secara sadar memilih keluarga algoritma **regresi parametrik *white-box*** (*Multiple Linear*, *Polynomial Degree 2*, dan *Ridge L2*) dibandingkan model *black-box* (seperti *Random Forest*, *Gradient Boosting/XGBoost*, atau *Deep Neural Networks*) atas empat pertimbangan akademik dan praktis:

1. **Interpretabilitas Langsung (*Intrinsic Explainability*):** Setiap parameter bobot $\hat{\beta}_j$ memiliki makna kuantitatif eksplisit dalam satuan Rupiah (misalnya kenaikan nilai per 1 m² luas tanah, premi legalitas SHM terhadap HGB, maupun perbedaan nilai dasar antar-kecamatan).
2. **Auditabilitas Matematis:** Solusi *closed-form* (*Normal Equation* pada OLS dan solusi terregularisasi $L_2$ pada Ridge) memungkinkan verifikasi analitis yang utuh terhadap sifat konveksitas fungsi objektif, kondisi multikolinearitas matriks desain $\mathbf{X}^\top \mathbf{X}$, serta mekanisme *bias–variance trade-off*.
3. **Efisiensi & Stabilitas pada Ukuran Sampel Menengah ($N = 500$):** Model berbasis pohon atau jaringan saraf berisiko mengalami *overfitting* pada dataset tabular berukuran ratusan baris, sedangkan model linear dan polinomial berderajat rendah memiliki kompleksitas terkontrol (*low variance*).
4. **Dekomposisi Prediksi Individual:** Untuk setiap permintaan prediksi di REST API (`POST /predict`), kontribusi lokal setiap fitur dapat dihitung secara eksak melalui hasil kali $\hat{\beta}_j \cdot x_{ij}$ tanpa aproksimasi heuristik.

### 1.3 Rumusan Masalah & Tujuan

**Rumusan Masalah:**
1. Bagaimana merancang *pipeline* pemrosesan data dan pelatihan model regresi untuk memprediksi harga tanah dan rumah di 12 kecamatan Bandung secara bebas *data leakage*?
2. Bagaimana perbandingan performa kuantitatif (*R²*, *MAE*, *RMSE*, *MAPE*, *5-Fold CV*, dan *overfitting gap*) antara *Multiple Linear Regression*, *Polynomial Regression (Degree 2)*, dan *Ridge Regression (L2)*?
3. Faktor atribut properti apa saja yang paling dominan memengaruhi valuasi properti di Bandung, dan bagaimana dampak multikolinearitas terhadap stabilitas koefisien regresi?
4. Bagaimana mengintegrasikan model terlatih ke dalam sistem web interaktif (*FastAPI* + *Plotly.js*) yang mampu menyajikan prediksi, interval kepercayaan $\pm\text{MAE}$, evaluasi model, serta penjelasan interpretatif?

**Tujuan:**
- Membangun *pipeline* pembelajaran mesin terawasi yang reprodusibel (*reproducible*) dengan audit data otomatis dan pencegahan *data leakage*.
- Melakukan studi komparatif objektif terhadap tiga algoritma regresi *white-box* beserta *Naive Mean Baseline*.
- Menyediakan aplikasi web penuh (*full-stack*) dan dokumentasi ilmiah yang siap digunakan untuk evaluasi akademik maupun prototipe estimasi properti Bandung.

---

## 2. Sumber Data, Skema Fitur, & Transparansi Metodologi

### 2.1 Skema Dataset (`data/bandung_property.csv`)

Dataset utama terdiri atas **500 baris** dan **8 kolom** (7 fitur prediktor + 1 variabel target):

| No | Nama Kolom | Tipe Data | Kategori Fitur | Satuan / Domain Nilai | Aturan Domain & Keterangan |
|---:|---|---|---|---|---|
| 1 | `kecamatan` | `string` | Kategorikal | 12 kecamatan Bandung | Lokasi administratif properti (`Dago`, `Cidadap`, `Setiabudi`, `Lengkong`, `Cibeunying`, `Sukajadi`, `Cicendo`, `Buah Batu`, `Antapani`, `Arcamanik`, `Gedebage`, `Bojongsoang`). |
| 2 | `luas_tanah_m2` | `int` / `float` | Numerik | $\text{m}^2$ ($> 0$) | Luas kavling tanah. Pada dataset: rentang 60–450 $\text{m}^2$ (`Rumah`) dan 80–650 $\text{m}^2$ (`Tanah`), rata-rata **176,4 $\text{m}^2$**. |
| 3 | `luas_bangunan_m2` | `int` / `float` | Numerik | $\text{m}^2$ ($\ge 0$) | Luas bangunan rumah (rata-rata khusus `Rumah`: **159,6 $\text{m}^2$**). Otomatis bernilai **`0`** untuk `tipe_properti == "Tanah"`. |
| 4 | `kamar_tidur` | `int` | Numerik | Unit ($0$–$6$) | Jumlah kamar tidur (`Rumah`: 2–6 unit; `Tanah`: **`0`**). |
| 5 | `kamar_mandi` | `int` | Numerik | Unit ($0$–$5$) | Jumlah kamar mandi (`Rumah`: 1–5 unit, $\le$ kamar tidur; `Tanah`: **`0`**). |
| 6 | `sertifikat` | `string` | Kategorikal | `SHM`, `HGB` | Status legalitas hak atas tanah. Distribusi aktual: **SHM = 374 (74,8%)**, **HGB = 126 (25,2%)**. |
| 7 | `tipe_properti` | `string` | Kategorikal | `Rumah`, `Tanah` | Klasifikasi objek properti (sekaligus kunci stratifikasi split 80:20). Distribusi aktual: **Rumah = 374 (74,8%)**, **Tanah = 126 (25,2%)**. |
| 8 | `harga_rp` | `int` / `float` | **Target ($y$)** | Rupiah (Rp) | Harga properti dalam Rupiah. Rentang aktual: **Rp 613 Juta – Rp 9,055 Miliar** (Mean: **Rp 3,046 Miliar**, Median: **Rp 2,786 Miliar**, SD: **Rp 1,377 Miliar**). |

### 2.2 Profil 12 Kecamatan Bandung & Statistik Aktual Dataset

Tabel berikut menyajikan parameter profil harga per kecamatan (`ml/generate_sample_data.py`) beserta statistik deskriptif aktual yang terekam pada `ml/artifacts/metrics.json` (`eda_summary.by_kecamatan`), diurutkan dari rata-rata harga tertinggi hingga terendah:

| Peringkat | Kecamatan | Tarif Dasar Tanah (Rp/m²) | Tarif Bangunan (Rp/m²) | Premi Lokasi (Rp) | Jumlah Sampel ($n$) | Rata-Rata Harga (Rp) | Median Harga (Rp) | Rata-Rata Harga/m² Tanah (Rp/m²) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Dago** | 14.500.000 | 6.800.000 | 380.000.000 | 36 | 4.189.000.000 | 3.792.500.000 | 24.893.978 |
| 2 | **Lengkong** | 12.000.000 | 6.000.000 | 240.000.000 | 42 | 3.804.500.000 | 3.375.000.000 | 21.997.760 |
| 3 | **Setiabudi** | 12.500.000 | 6.200.000 | 260.000.000 | 50 | 3.739.920.000 | 3.440.000.000 | 21.287.337 |
| 4 | **Cidadap** | 13.500.000 | 6.500.000 | 320.000.000 | 40 | 3.580.725.000 | 3.282.500.000 | 23.393.370 |
| 5 | **Cibeunying** | 11.200.000 | 5.800.000 | 200.000.000 | 35 | 3.393.057.143 | 3.430.000.000 | 20.676.541 |
| 6 | **Sukajadi** | 10.800.000 | 5.800.000 | 185.000.000 | 52 | 3.206.980.769 | 3.083.500.000 | 19.942.262 |
| 7 | **Cicendo** | 10.200.000 | 5.600.000 | 150.000.000 | 33 | 3.010.878.788 | 3.021.000.000 | 17.664.427 |
| 8 | **Antapani** | 8.000.000 | 5.200.000 | 95.000.000 | 49 | 2.518.285.714 | 2.377.000.000 | 13.933.813 |
| 9 | **Buah Batu** | 8.500.000 | 5.300.000 | 110.000.000 | 55 | 2.496.618.182 | 2.356.000.000 | 17.818.610 |
| 10 | **Gedebage** | 6.500.000 | 5.000.000 | 55.000.000 | 35 | 2.447.000.000 | 2.492.000.000 | 14.683.517 |
| 11 | **Arcamanik** | 7.000.000 | 5.000.000 | 70.000.000 | 39 | 2.155.205.128 | 2.141.000.000 | 13.535.692 |
| 12 | **Bojongsoang** | 5.200.000 | 4.700.000 | 30.000.000 | 34 | 1.968.735.294 | 1.852.500.000 | 10.746.804 |

> **Catatan Statistik:** Nilai rata-rata harga/m² tanah efektif pada tabel EDA dihitung sebagai $\text{harga\_rp} / \text{luas\_tanah\_m2}$ (mencakup nilai bangunan pada segmen `Rumah`), sehingga angkanya lebih tinggi daripada tarif tanah kosong murni.

### 2.3 Audit Kualitas Data & Analisis Korelasi Numerik

Fungsi `load_and_audit_data()` pada `ml/train_and_evaluate.py` menjalankan audit kualitas data secara otomatis setiap kali pelatihan dijalankan:

- **Jumlah baris mentah (`raw_rows`):** `500`
- **Jumlah baris bersih (`clean_rows`):** `500`
- **Baris tidak valid yang dihapus (`dropped_invalid_rows`):** `0` (validasi `harga_rp > 0`, `luas_tanah_m2 > 0`, fitur bangunan/kamar $\ge 0$)
- **Baris duplikat (`duplicate_rows`):** `0`
- **Total nilai hilang (`total_missing_values`):** `0` pada seluruh 8 kolom
- **Normalisasi konsistensi domain:** Properti bertipe `Tanah` dipastikan memiliki `luas_bangunan_m2 = 0`, `kamar_tidur = 0`, dan `kamar_mandi = 0`.

**Matriks Korelasi Pearson ($r$) Fitur Numerik terhadap Harga (Aktual dari `metrics.json`):**

| Variabel | Luas Tanah ($\text{m}^2$) | Luas Bangunan ($\text{m}^2$) | Kamar Tidur | Kamar Mandi | Harga (Rp) |
|---|---:|---:|---:|---:|---:|
| **Luas Tanah ($\text{m}^2$)** | 1,0000 | 0,1123 | -0,0853 | -0,1453 | **0,6024** |
| **Luas Bangunan ($\text{m}^2$)** | 0,1123 | 1,0000 | **0,9212** | **0,8690** | **0,6353** |
| **Kamar Tidur** | -0,0853 | **0,9212** | 1,0000 | **0,9637** | 0,4886 |
| **Kamar Mandi** | -0,1453 | **0,8690** | **0,9637** | 1,0000 | 0,4226 |
| **Harga (Rp)** | **0,6024** | **0,6353** | 0,4886 | 0,4226 | 1,0000 |

Temuan kunci dari matriks korelasi adalah **multikolinearitas kuat** antar-fitur hunian: `kamar_tidur`–`kamar_mandi` ($r = 0{,}9637$), `luas_bangunan_m2`–`kamar_tidur` ($r = 0{,}9212$), dan `luas_bangunan_m2`–`kamar_mandi` ($r = 0{,}8690$). Secara teoretis, kondisi ini secara langsung melatarbelakangi perlunya pengujian **Ridge Regression (L2)** dan analisis hati-hati terhadap tanda koefisien regresi.

### 2.4 Transparansi Penuh Metodologi Data & Panduan Substitusi Dataset Riil

> **Pernyataan Transparansi Akademik:**  
> Dataset `data/bandung_property.csv` yang disertakan pada repositori ini **dihasilkan secara sintetis terkontrol** oleh skrip [`ml/generate_sample_data.py`](ml/generate_sample_data.py) (`n_rows=500`, `seed=42`) berbasis profil harga pasar riil 12 kecamatan di Kota/Kabupaten Bandung. Penggunaan generator sintetis terkontrol dipilih untuk prototipe akademik ini karena:
> 1. **Kepatuhan Etika & Legalitas Data:** Menghindari pelanggaran *Terms of Service* (*scraping* ilegal) portal iklan properti komersial maupun isu privasi transaksi pribadi.
> 2. **Reprodusibilitas Penuh:** `seed=42` menjamin setiap penguji/dosen memperoleh angka eksperimen yang 100% identik.
> 3. **Pengujian Sifat Matematis Model:** Proses generatif sengaja memuat struktur ekonomi properti yang realistis—distribusi luas *log-normal* condong kanan (*right-skewed*), efek *diminishing marginal return* kuadratik pada kavling luas ($-2.200 \cdot \text{LT}^2$), efek sinergi properti besar ($+3.200 \cdot \text{LT} \times \text{LB}$), premi legalitas SHM ($+5\%$ harga dasar + Rp 120 Juta), serta derau pasar (*market noise*) Gaussian $\mathcal{N}(1{,}0;\; 0{,}075^2)$ yang terpotong di $[0{,}78;\; 1{,}26]$—sehingga menjadi *benchmark* ideal untuk menguji kemampuan *Linear*, *Polynomial*, dan *Ridge Regression*.

#### Cara Mengganti Dataset dengan Data Riil (Tanpa Mengubah Kode Pelatihan)

Arsitektur *pipeline* BumiPrice sepenuhnya agnostik terhadap sumber data. Anda dapat mengganti dataset dengan data transaksi riil (hasil kurasi **Zona Nilai Tanah / ZNT ATR-BPN**, data **NJOP Bapenda Kota Bandung**, atau ekspor CSV riset portal properti) hanya dalam **3 langkah** tanpa memodifikasi kode `ml/train_and_evaluate.py` maupun `backend/main.py`:

1. Siapkan file CSV dengan **8 header kolom persis** berikut dan simpan ke `data/bandung_property.csv`:
   ```csv
   kecamatan,luas_tanah_m2,luas_bangunan_m2,kamar_tidur,kamar_mandi,sertifikat,tipe_properti,harga_rp
   Dago,220,250,4,3,SHM,Rumah,5250000000
   Bojongsoang,180,0,0,0,HGB,Tanah,1050000000
   ```
   *(Catatan: nilai hilang minor pada kolom numerik/kategorikal akan ditangani otomatis oleh `SimpleImputer`, dan baris tidak valid dengan `harga_rp <= 0` atau `luas_tanah_m2 <= 0` akan diaudit serta dibersihkan otomatis oleh `load_and_audit_data()`).*
2. Jalankan ulang pelatihan dan validasi model:
   ```bash
   python ml/train_and_evaluate.py
   ```
3. Mulai ulang server FastAPI (`uvicorn backend.main:app --reload`) — seluruh artefak `.joblib`, `metrics.json`, 5 grafik PNG, opsi dropdown kecamatan, serta metrik evaluasi pada antarmuka web akan **otomatis menyesuaikan** dataset riil baru tersebut.

---

## 3. Arsitektur Sistem & Alur Pembelajaran Mesin

### 3.1 Diagram Alur End-to-End (*ML Pipeline* & *Web Architecture*)

```mermaid
flowchart TD
    A["Dataset CSV (data/bandung_property.csv, N=500)"] --> B["Audit Kualitas Data & Normalisasi Domain (load_and_audit_data)"]
    B --> C["Stratified Train-Test Split 80:20 (Train=400, Test=100, stratify=tipe_properti)"]

    C --> D1["Pipeline 1: Multiple Linear (Imputer + StandardScaler + OneHotEncoder -> 20 Fitur)"]
    C --> D2["Pipeline 2: Polynomial Deg 2 (Imputer + Poly Deg 2 + StandardScaler + OneHot -> 30 Fitur)"]
    C --> D3["Pipeline 3: Ridge L2 (Imputer + StandardScaler + OneHot -> RidgeCV 5-Fold)"]
    C --> D0["Pembanding: Naive Mean Baseline (DummyRegressor)"]

    D1 --> E["5-Fold Cross-Validation pada Training Set + Evaluasi Hold-out Test Set"]
    D2 --> E
    D3 --> E
    D0 --> E

    E --> F["Seleksi Model Terbaik (Lowest Test RMSE / Highest Test R2)"]
    F --> G["Simpan Artefak ML (model.joblib, preprocessor.joblib, all_models.joblib, metrics.json, 5 PNG)"]

    G --> H["Backend FastAPI (backend/main.py + Pydantic v2 Validation)"]
    H --> I1["Endpoint Prediksi & Evaluasi (/predict, /metrics, /feature-importance, /eda-summary)"]
    H --> I2["Modul Narasi Grounded (/explain-ai via OpenAI Responses API + Fallback Deterministik)"]

    I1 --> J["Frontend SPA (frontend/index.html: Tailwind CSS + Plotly.js 2.35.2)"]
    I2 --> J
```

### 3.2 Struktur Direktori Proyek

```text
tubesaihargatanahbandung/
├── data/
│   └── bandung_property.csv           # Dataset 500 properti Bandung (8 kolom)
├── ml/
│   ├── generate_sample_data.py        # Generator dataset terkontrol berbasis profil 12 kecamatan
│   ├── train_and_evaluate.py          # Pipeline pelatihan, 5-Fold CV, evaluasi, & generator plot
│   └── artifacts/
│       ├── preprocessor.joblib        # ColumnTransformer model terbaik (Polynomial Degree 2)
│       ├── model.joblib               # Regressor model terbaik terlatih
│       ├── all_models.joblib          # Ketiga pipeline terlatih (Linear, Polynomial, Ridge)
│       ├── metrics.json               # Laporan JSON metrik, koefisien, prediksi test, & EDA
│       ├── actual_vs_predicted.png    # Plot Actual vs Predicted (3 model berdampingan)
│       ├── residual_plot.png          # Plot Residuals vs Predicted & distribusi residual
│       ├── model_comparison.png       # Grafik perbandingan R2, RMSE, dan MAPE
│       ├── feature_importance.png     # Grafik Top 15 koefisien terstandarisasi
│       └── eda_price_by_kecamatan.png # Grafik rata-rata harga & harga/m2 per kecamatan
├── backend/
│   ├── __init__.py
│   ├── main.py                        # Aplikasi REST API FastAPI & static file serving
│   └── openai_explainer.py            # Narasi analitis grounded (OpenAI Responses API + Fallback)
├── frontend/
│   └── index.html                     # Antarmuka web 3 tab (Prediksi, Evaluasi, EDA)
├── tests/
│   └── test_bumiprice.py              # Pengujian otomatis pipeline ML & endpoint REST API
├── requirements.txt                   # Daftar dependensi Python
└── README.md                          # Dokumentasi akademik lengkap
```

---

## 4. Landasan Teori & Formulasi Matematis

### 4.1 Preprocessing & Transformasi Fitur

Seluruh transformasi fitur dienkapsulasi menggunakan `sklearn.compose.ColumnTransformer` di dalam `sklearn.pipeline.Pipeline`:

1. **Imputasi Nilai Hilang (*Missing Value Imputation*):**
   - Fitur numerik (`luas_tanah_m2`, `luas_bangunan_m2`, `kamar_tidur`, `kamar_mandi`) menggunakan **median** partisi latih (`SimpleImputer(strategy="median")`) karena lebih tahan (*robust*) terhadap distribusi miring kanan (*right-skewed*) pada luas kavling.
   - Fitur kategorikal (`kecamatan`, `sertifikat`, `tipe_properti`) menggunakan **modus** partisi latih (`SimpleImputer(strategy="most_frequent")`).

2. ***Z-Score Standardization* (`StandardScaler`):**  
   Setiap fitur numerik (dan suku polinomial pada model derajat 2) distandarisasi agar memiliki rata-rata $0$ dan variansi $1$:
   $$z_{ij} = \frac{x_{ij} - \mu_j}{\sigma_j}$$
   dengan $\mu_j$ adalah rata-rata dan $\sigma_j$ adalah standar deviasi fitur ke-$j$ yang dihitung **eksklusif dari data latih**. Standarisasi ini krusial agar penalti regularisasi $L_2$ pada Ridge Regression berlaku secara adil (*scale-invariant*) dan agar magnitudo koefisien antar-fitur dapat dibandingkan langsung.

3. ***One-Hot Encoding* (`OneHotEncoder`):**  
   Setiap variabel kategorikal dengan $K_c$ kategori unik dipetakan menjadi vektor biner $e \in \{0, 1\}^{K_c}$ dengan opsi `handle_unknown="ignore"` sehingga aman terhadap kategori tak terduga saat inferensi:
   - `kecamatan`: 12 kolom biner
   - `sertifikat`: 2 kolom biner (`HGB`, `SHM`)
   - `tipe_properti`: 2 kolom biner (`Rumah`, `Tanah`)
   - **Total fitur kategorikal:** $12 + 2 + 2 = 16$ fitur.

4. ***Polynomial Feature Expansion* (Derajat $d = 2$ pada $p = 4$ Fitur Numerik):**  
   Pada model polinomial (`PolynomialFeatures(degree=2, include_bias=False)`), vektor numerik $\mathbf{x}_{\text{num}} = [x_1, x_2, x_3, x_4]^\top$ diekspansi menjadi vektor basis $\phi(\mathbf{x}_{\text{num}})$ yang memuat seluruh suku linear ($x_j$), kuadratik ($x_j^2$), dan interaksi berpasangan ($x_j x_k$ untuk $j < k$). Jumlah fitur hasil ekspansi adalah:
   $$M_{\text{poly}} = \binom{p + d}{d} - 1 = \binom{4 + 2}{2} - 1 = \frac{6!}{2!\,4!} - 1 = 14$$
   yang terdiri atas **4 fitur linear + 4 fitur kuadratik + 6 fitur interaksi**. Digabungkan dengan **16 fitur *one-hot***, total dimensi ruang fitur menjadi:
   - **Model Linear & Ridge:** $4 + 16 = \mathbf{20\text{ fitur}}$
   - **Model Polynomial (Degree 2):** $14 + 16 = \mathbf{30\text{ fitur}}$

### 4.2 *Strict Featurization Ordering* & Pencegahan *Data Leakage*

Salah satu kesalahan metodologis paling umum dalam eksperimen pembelajaran mesin adalah menghitung parameter preprocessing ($\mu_j, \sigma_j$, median, kategori) pada keseluruhan dataset sebelum pemisahan latih–uji (*data leakage*), yang menghasilkan estimasi performa terlalu optimistis (Hastie, Tibshirani, & Friedman, 2009). BumiPrice mencegah kebocoran data secara struktural melalui dua mekanisme:

1. **Pemisahan Sebelum *Fitting*:** `train_test_split(..., test_size=0.20, random_state=42, stratify=X["tipe_properti"])` dieksekusi di awal sebelum memanggil `.fit()` pada transformer mana pun. Partisi latih (`400` baris) dan uji (`100` baris) mempertahankan proporsi eksak 75% `Rumah` dan 25% `Tanah`.
2. **Isolasi *Cross-Validation* via `Pipeline`:** Dalam `cross_validate(pipe, X_train, y_train, cv=5)`, setiap lipatan (*fold*) hanya melakukan `fit_transform` pada 4 fold latih (320 baris) dan `transform` pada 1 fold validasi (80 baris).

### 4.3 Multiple Linear Regression (OLS — *Baseline* Utama)

Regresi linear berganda memodelkan target harga properti $\mathbf{y} \in \mathbb{R}^n$ sebagai kombinasi linear dari matriks desain $\mathbf{X} \in \mathbb{R}^{n \times (m+1)}$ (termasuk kolom konstanta $1$ untuk *intercept* $\beta_0$):

$$\hat{y}_i = \beta_0 + \sum_{j=1}^{m} \beta_j x_{ij}, \qquad \mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}$$

Estimasi parameter dengan metode *Ordinary Least Squares* (OLS) meminimalkan *Sum of Squared Errors* (SSE):

$$\hat{\boldsymbol{\beta}}_{\text{OLS}} = \arg\min_{\boldsymbol{\beta}} \; J_{\text{OLS}}(\boldsymbol{\beta}) = \arg\min_{\boldsymbol{\beta}} \sum_{i=1}^{n} \left(y_i - \mathbf{x}_i^\top \boldsymbol{\beta}\right)^2 = \arg\min_{\boldsymbol{\beta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$$

Dengan menurunkan fungsi objektif terhadap $\boldsymbol{\beta}$ dan menyamakannya dengan nol ($\nabla_{\boldsymbol{\beta}} J_{\text{OLS}} = -2\mathbf{X}^\top(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \mathbf{0}$), diperoleh **Normal Equation** (Bishop, 2006; James et al., 2021):

$$\hat{\boldsymbol{\beta}}_{\text{OLS}} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}$$

*(Pada implementasi `sklearn.linear_model.LinearRegression`, solusi dihitung secara stabil secara numerik menggunakan dekomposisi nilai singular / SVD untuk menangani matriks yang mendekati singular akibat one-hot encoding penuh).*

### 4.4 Polynomial Regression (Degree 2)

Hubungan antara dimensi fisik properti dan harga pasar bersifat non-linear: pertambahan luas kavling pada lahan sangat besar mengalami *diminishing marginal return*, sementara kombinasi luas tanah besar dengan bangunan luas menghasilkan sinergi nilai properti mewah. Regresi polinomial derajat 2 memodelkan hubungan ini dengan memetakan fitur numerik melalui fungsi basis non-linear $\phi(\mathbf{x}_{\text{num}})$:

$$\hat{y}_i = \beta_0 + \sum_{j=1}^{4} \beta_j z_{ij} + \sum_{j=1}^{4} \beta_{jj} z_{ij}^2 + \sum_{1 \le j < k \le 4} \beta_{jk} z_{ij} z_{ik} + \sum_{c=1}^{16} \gamma_c d_{ic}$$

dengan $d_{ic} \in \{0,1\}$ adalah indikator *one-hot* fitur kategorikal. Karena model tetap **linear terhadap vektor parameter** $\boldsymbol{\theta} = [\beta_0, \boldsymbol{\beta}, \boldsymbol{\gamma}]^\top$, estimasi parameternya tetap dapat diselesaikan menggunakan kerangka *linear least squares* pada matriks desain tertransformasi $\boldsymbol{\Phi}$ (Bishop, 2006).

### 4.5 Ridge Regression (Regularisasi $L_2$ & Seleksi $\alpha$ via `RidgeCV`)

Ketika prediktor saling berkorelasi sangat kuat (seperti `kamar_tidur` dan `kamar_mandi` dengan $r = 0{,}9637$), matriks $\mathbf{X}^\top \mathbf{X}$ menjadi *ill-conditioned* sehingga variansi estimasi OLS meningkat tajam dan bobot koefisien mudah berosilasi. **Ridge Regression** (Hoerl & Kennard, 1970) menambahkan suku penalti $L_2$ terhadap norma kuadrat koefisien kemiringan (*slope*, tidak termasuk *intercept* $\beta_0$):

$$\hat{\boldsymbol{\beta}}_{\text{ridge}} = \arg\min_{\boldsymbol{\beta}} \left\{ \sum_{i=1}^{n} \left(y_i - \beta_0 - \sum_{j=1}^{m} \beta_j x_{ij}\right)^2 + \alpha \sum_{j=1}^{m} \beta_j^2 \right\}$$

dalam bentuk matriks (untuk fitur terpusat), solusi *closed-form* Ridge adalah:

$$\hat{\boldsymbol{\beta}}_{\text{ridge}} = (\mathbf{X}^\top \mathbf{X} + \alpha \mathbf{I})^{-1} \mathbf{X}^\top \mathbf{y}, \qquad \alpha > 0$$

Penambahan $\alpha \mathbf{I}$ pada diagonal utama menjamin seluruh nilai eigen $(\mathbf{X}^\top \mathbf{X} + \alpha \mathbf{I})$ bernilai positif tegas sehingga matriks selalu *invertible*, sekaligus menyusutkan (*shrinkage*) koefisien menuju nol untuk menurunkan variansi dengan kompensasi bias kecil.

Pada BumiPrice, nilai hyperparameter $\alpha$ dipilih secara otomatis menggunakan **5-Fold `RidgeCV`** dari 10 kandidat skala logaritmik:

$$\alpha \in \{0{,}01;\; 0{,}1;\; 0{,}5;\; 1{,}0;\; 2{,}0;\; 5{,}0;\; 10{,}0;\; 25{,}0;\; 50{,}0;\; 100{,}0\}$$

Dari hasil eksperimen pada partisi latih ($N_{\text{train}} = 400$), nilai hyperparameter optimal terpilih adalah **$\alpha^* = 0{,}5$**.

### 4.6 Metrik Evaluasi Regresi & Validasi Silang

Misalkan $y_i$ adalah harga aktual, $\hat{y}_i$ adalah harga prediksi untuk sampel ke-$i$ ($i = 1, \dots, n$), dan $\bar{y} = \frac{1}{n}\sum_{i=1}^{n} y_i$ adalah rata-rata harga aktual.

| Metrik | Rumus Matematis | Satuan | Arah Optimal & Interpretasi |
|---|---|---|---|
| **Residual ($e_i$)** | $e_i = y_i - \hat{y}_i$ | Rupiah (Rp) | Mendekati $0$. Nilai positif ($e_i > 0$) berarti *underestimation* (aktual > prediksi); nilai negatif berarti *overestimation*. |
| **Koefisien Determinasi ($R^2$)** | $R^2 = 1 - \dfrac{\sum_{i=1}^{n} (y_i - \hat{y}_i)^2}{\sum_{i=1}^{n} (y_i - \bar{y})^2}$ | Tanpa satuan ($-\infty, 1]$ | **Semakin tinggi semakin baik ($\uparrow$).** Proporsi variansi harga properti yang berhasil dijelaskan oleh model dibanding rata-rata konstan. |
| **Mean Absolute Error (MAE)** | $\text{MAE} = \dfrac{1}{n} \sum_{i=1}^{n} \lvert y_i - \hat{y}_i \rvert$ | Rupiah (Rp) | **Semakin rendah semakin baik ($\downarrow$).** Rata-rata kesalahan absolut dalam Rupiah; dipakai BumiPrice sebagai margin rentang estimasi ($\hat{y} \pm \text{MAE}$). |
| **Root Mean Squared Error (RMSE)** | $\text{RMSE} = \sqrt{\dfrac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2}$ | Rupiah (Rp) | **Semakin rendah semakin baik ($\downarrow$).** Menghukum kesalahan besar secara kuadratik; dijadikan kriteria seleksi utama model terbaik. |
| **Mean Absolute Percentage Error (MAPE)** | $\text{MAPE} = \dfrac{100\%}{n} \sum_{i=1}^{n} \left\lvert \dfrac{y_i - \hat{y}_i}{y_i} \right\rvert$ | Persen (%) | **Semakin rendah semakin baik ($\downarrow$).** Kesalahan relatif terhadap nilai properti, memudahkan perbandingan antara properti kelas Rp 1 M vs Rp 8 M. |
| **$K$-Fold Cross-Validation ($K = 5$)** | $\overline{S}_{\text{CV}} = \dfrac{1}{K}\sum_{k=1}^{K} S_k, \quad \sigma_{\text{CV}} = \sqrt{\dfrac{1}{K}\sum_{k=1}^{K} (S_k - \overline{S}_{\text{CV}})^2}$ | Sesuai metrik ($R^2$, RMSE, MAE) | Mengukur daya generalisasi dan stabilitas (*variance*) model pada 5 partisi validasi berbeda dari data latih (`KFold(n_splits=5, shuffle=True, random_state=42)`). |

---

## 5. Hasil Eksperimen & Analisis Mendalam

Seluruh angka pada bagian ini diambil langsung dari artefak evaluasi aktual [`ml/artifacts/metrics.json`](ml/artifacts/metrics.json) (partisi latih $N_{\text{train}} = 400$, partisi uji $N_{\text{test}} = 100$, validasi silang 5-Fold).

### 5.1 Tabel Perbandingan Performa Model

| Model | Jumlah Fitur | Train $R^2$ | Test $R^2$ ($\uparrow$) | Overfitting Gap ($R^2_{\text{train}} - R^2_{\text{test}}$) | 5-Fold CV $R^2$ ($\mu \pm \sigma$) | Test MAE (Rp) ($\downarrow$) | Test RMSE (Rp) ($\downarrow$) | Test MAPE (%) ($\downarrow$) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Naive Mean Baseline** (`DummyRegressor`) | 0 | — | -0,000024 | — | — | Rp 948.215.250 | Rp 1.255.921.584 | 35,50% |
| **Multiple Linear Regression** (OLS — *Baseline*) | 20 | 0,935290 | 0,939840 | -0,004550 | 0,923433 ± 0,006833 | Rp 248.637.474 | Rp 308.042.120 | 8,80% |
| **Polynomial Regression (Degree 2)** **[TERBAIK]** | 30 | **0,938420** | **0,940276** | -0,001856 | 0,912929 ± 0,014477 | Rp 248.930.696 | **Rp 306.924.938** | 8,70% |
| **Ridge Regression (L2, $\alpha^* = 0{,}5$)** | 20 | 0,935228 | 0,939837 | -0,004609 | **0,923593 ± 0,007186** | **Rp 247.082.884** | Rp 308.049.421 | **8,70%** (8,6965%) |

**Metrik Tambahan 5-Fold Cross-Validation (pada 400 data latih):**
- **Multiple Linear Regression:** CV RMSE = Rp 385.592.364 | CV MAE = Rp 282.314.691
- **Polynomial Regression (Degree 2):** CV RMSE = Rp 408.743.152 | CV MAE = Rp 288.705.102
- **Ridge Regression ($\alpha^* = 0{,}5$):** CV RMSE = **Rp 385.229.340** | CV MAE = **Rp 280.419.180**

### 5.2 Analisis *Bias–Variance Trade-off* & *Overfitting Gap*

1. **Lompatan Signifikan dari *Naive Mean Baseline*:**  
   Ketiga model regresi memangkas Test RMSE sebesar **~75,5%** (dari Rp 1,256 Miliar menjadi ~Rp 306,9–308,0 Juta) dan menurunkan Test MAPE dari **35,50%** menjadi **~8,70%–8,80%**. Perlu dicatat bahwa proses generatif data memiliki derau acak (*irreducible market noise*) sekitar $\sigma = 7{,}5\%$, sehingga MAPE 8,70% membuktikan model telah mendekati batas akurasi teoretis (*Bayes error floor*) dari data.
2. **Evaluasi Kritis Polynomial Degree 2 vs Ridge Regression ($\alpha^* = 0{,}5$):**  
   - **Polynomial Regression (Degree 2)** unggul pada kriteria seleksi otomatis *hold-out test set* (**Test $R^2 = 0{,}940276$**, **Test RMSE = Rp 306,92 Juta**) dan memiliki Train $R^2$ tertinggi (`0,938420`) karena kapasitas representasi 30 fiturnya menangkap kelengkungan luas tanah kuadratik dan interaksi dimensi hunian (*lower bias*).
   - Namun, pada **5-Fold Cross-Validation**, ekspansi 14 suku polinomial tanpa regularisasi menyebabkan sedikit peningkatan variansi antar-fold (**CV $R^2 = 0{,}9129 \pm 0{,}0145$**, lebih berfluktuasi dibanding **Ridge CV $R^2 = 0{,}9236 \pm 0{,}0072$**). Selain itu, **Ridge Regression ($\alpha^* = 0{,}5$)** mencatatkan **Test MAE terbaik (Rp 247,08 Juta)** dan **Test MAPE terbaik (8,6965%)**.
   - Fenomena ini merupakan ilustrasi empiris yang sangat jelas atas teori ***Bias–Variance Trade-off*** (Bishop, 2006; James et al., 2021): menambah derajat polinomial menurunkan bias pelatihan namun meningkatkan sensitivitas terhadap sampel ekstrem, sedangkan penalti $L_2$ menstabilkan generalisasi antar-fold.
3. **Analisis *Overfitting Gap*:**  
   Seluruh model memiliki nilai `overfitting_gap_r2` ($R^2_{\text{train}} - R^2_{\text{test}}$) bernilai negatif sangat kecil (`-0,001856` hingga `-0,004609`), yang berarti **tidak ada gejala *overfitting***. Skor test set yang sedikit lebih tinggi daripada training set terjadi secara wajar pada partisi acak berukuran $N = 500$ karena beberapa transaksi properti ekstrem kelas Rp 8–9 Miliar (yang memiliki variansi residu absolut lebih lebar) sedikit lebih banyak terdistribusi pada partisi latih 80%.

### 5.3 Analisis Residual (*Test Set*, $n = 100$)

| Model | Mean Residual (Rp) | Median Residual (Rp) | Std Residual (Rp) | Min Residual (Rp) | Max Residual (Rp) |
|---|---:|---:|---:|---:|---:|
| **Multiple Linear Regression** | +18.662.731 | +25.022.995 | 307.476.260 | -861.456.995 | +986.386.869 |
| **Polynomial Regression (Degree 2)** | +22.706.571 | +52.770.081 | **306.083.860** | **-714.077.553** | +1.086.442.902 |
| **Ridge Regression (L2, $\alpha^* = 0{,}5$)** | **+18.274.390** | **+24.496.382** | 307.506.898 | -879.419.729 | +1.011.344.385 |

**Interpretasi Diagnostik Residual:**
- Rata-rata residual ketiga model berada pada kisaran **+Rp 18,3 Juta hingga +Rp 22,7 Juta**—kurang dari **0,75%** terhadap rata-rata harga properti (Rp 3,05 Miliar)—menunjukkan estimasi nyaris tak bias (*unbiased*).
- Sebaran residual berpusat simetris di sekitar nol (terlihat pada `ml/artifacts/residual_plot.png`), dengan sedikit pelebaran variansi pada properti bernilai di atas Rp 5 Miliar (heteroskedastisitas alami akibat *multiplicative noise* 7,5% pada harga properti).

### 5.4 Evaluasi per Segmen (`Rumah` vs `Tanah` pada *Test Set*)

| Model | Segmen | Jumlah ($n$) | Segment $R^2$ | Segment MAE (Rp) | Segment RMSE (Rp) | Segment MAPE (%) |
|---|---|---:|---:|---:|---:|---:|
| **Multiple Linear** | `Rumah` | 75 | 0,928801 | 262.027.776 | 323.594.943 | 8,90% |
| **Multiple Linear** | `Tanah` | 25 | **0,961015** | 208.466.570 | **255.770.854** | **8,49%** |
| **Polynomial (Deg 2)** | `Rumah` | 75 | **0,929721** | 262.599.484 | **321.497.747** | 8,76% |
| **Polynomial (Deg 2)** | `Tanah` | 25 | 0,960234 | **207.924.332** | 258.320.083 | 8,51% |
| **Ridge (L2, $\alpha^*=0{,}5$)** | `Rumah` | 75 | 0,929243 | **259.168.469** | 322.589.093 | **8,75%** |
| **Ridge (L2, $\alpha^*=0{,}5$)** | `Tanah` | 25 | 0,959842 | 210.826.128 | 259.589.315 | 8,54% |

**Analisis Segmen:**
- Segmen **`Tanah`** secara konsisten mencapai **$R^2 \approx 0{,}960$** dan **MAPE $\approx 8{,}5\%$**, lebih akurat daripada segmen **`Rumah`** ($R^2 \approx 0{,}929$, MAPE $\approx 8{,}75\%\text{–}8{,}90\%$), karena valuasi kavling tanah hanya bergantung pada lokasi kecamatan, luas tanah, dan legalitas sertifikat tanpa keragaman struktur bangunan maupun komposisi kamar.
- Pada segmen **`Rumah`**, **Polynomial Regression (Degree 2)** mencatat RMSE terendah (Rp 321,50 Juta) dan $R^2$ tertinggi (`0,9297`), menegaskan manfaat suku interaksi bangunan–tanah–kamar pada properti hunian.
- Pada tingkat kecamatan di test set (model terbaik Polynomial Degree 2), akurasi persentase terbaik tercatat di **Antapani** (MAPE = 6,84%, $n=10$), **Lengkong** (MAPE = 6,97%, $n=10$), **Buah Batu** (MAPE = 7,53%, $n=14$), dan **Cicendo** (MAPE = 7,55%, $n=7$); sedangkan MAPE relatif lebih tinggi di **Gedebage** (13,39%, $n=7$) dan **Bojongsoang** (12,33%, $n=7$) karena basis harga absolut lebih rendah membuat deviasi Rupiah yang sama tampak lebih besar secara persentase.

### 5.5 Interpretasi Koefisien Fitur & Panduan Penjelasan Akademik

#### A. Top 12 Koefisien Terstandarisasi — Model Terbaik: Polynomial Regression (Degree 2)

*Intercept* model: **Rp 2.967.589.127** (~Rp 2,97 Miliar).

| Peringkat | Fitur / Interaksi | Grup | Koefisien Terstandarisasi (Rp) | Arah Pengaruh |
|---:|---|---|---:|---|
| 1 | `Kamar Tidur × Kamar Mandi` | Numerik / Interaksi | +1.278.953.183 | Positif |
| 2 | `Kecamatan: Bojongsoang` | Kategorikal (One-Hot) | -1.201.273.184 | Negatif |
| 3 | `Kamar Tidur²` | Numerik / Interaksi | -1.165.688.893 | Negatif |
| 4 | `Kecamatan: Dago` | Kategorikal (One-Hot) | +1.156.644.355 | Positif |
| 5 | `Luas Bangunan × Kamar Tidur` | Numerik / Interaksi | +1.111.995.016 | Positif |
| 6 | `Kecamatan: Gedebage` | Kategorikal (One-Hot) | -850.800.282 | Negatif |
| 7 | `Kecamatan: Cidadap` | Kategorikal (One-Hot) | +766.600.829 | Positif |
| 8 | `Kecamatan: Arcamanik` | Kategorikal (One-Hot) | -691.354.980 | Negatif |
| 9 | `Luas Bangunan × Kamar Mandi` | Numerik / Interaksi | -672.642.742 | Negatif |
| 10 | `Luas Bangunan (m²)` | Numerik / Interaksi | +644.333.678 | Positif |
| 11 | `Luas Tanah (m²)` | Numerik / Interaksi | +640.172.406 | Positif |
| 12 | `Kecamatan: Setiabudi` | Kategorikal (One-Hot) | +639.732.258 | Positif |

#### B. Efek Marginal per Satuan Asli — Multiple Linear vs Ridge ($\alpha^* = 0{,}5$)

Karena fitur linear tidak mengandung suku kuadratik, `extract_coefficients()` dapat mengonversi koefisien terstandarisasi kembali ke **efek marginal dalam Rupiah per 1 unit asli** ($\beta_j^{\text{raw}} = \beta_j^{\text{std}} / \sigma_j$):

| Fitur Utama | Multiple Linear (OLS) — Koef. Std / Efek Asli | Ridge (L2, $\alpha^*=0{,}5$) — Koef. Std / Efek Asli | Interpretasi Bisnis & Akademik |
|---|---|---|---|
| **Intercept ($\beta_0$)** | Rp 2.940.880.258 | Rp 2.941.854.911 | Nilai rata-rata dasar properti Bandung sebelum penyesuaian fitur. |
| **Luas Tanah ($\text{m}^2$)** | +Rp 790,01 Jt / **+Rp 9.866.442 / $\text{m}^2$** | +Rp 789,29 Jt / **+Rp 9.857.474 / $\text{m}^2$** | Setiap tambahan $1\;\text{m}^2$ tanah menaikkan estimasi harga rata-rata ~Rp 9,86 Juta (*ceteris paribus*). |
| **Luas Bangunan ($\text{m}^2$)** | +Rp 712,16 Jt / **+Rp 7.382.297 / $\text{m}^2$** | +Rp 706,86 Jt / **+Rp 7.327.408 / $\text{m}^2$** | Setiap tambahan $1\;\text{m}^2$ bangunan menambah nilai rata-rata ~Rp 7,33–7,38 Juta. |
| **Kamar Tidur** | +Rp 88,16 Jt / **+Rp 48.156.779 / unit** | +Rp 94,06 Jt / **+Rp 51.383.941 / unit** | Tambahan 1 kamar tidur memberi kenaikan ~Rp 48,16–51,38 Juta pada spesifikasi luas tetap. |
| **Kecamatan: Dago vs Bojongsoang** | +Rp 1,142 M vs -Rp 1,206 M | +Rp 1,123 M vs -Rp 1,184 M | Selisih premi lokasi efektif ~**Rp 2,31–2,35 Miliar** pada spesifikasi properti identik; Ridge menyusutkan magnitudo ekstrem secara halus (*L2 shrinkage*). |
| **Sertifikat: SHM vs HGB** | +Rp 129,08 Jt vs -Rp 129,08 Jt | +Rp 129,80 Jt vs -Rp 129,80 Jt | Keunggulan legalitas **SHM** dibandingkan **HGB** bernilai efektif sekitar **+Rp 258–260 Juta**. |

> **Catatan Penting untuk Presentasi / Sidang UAS (Mengapa `Kamar Tidur²` atau `Kamar Mandi` Bertanda Negatif?):**  
> Pada `Multiple Linear Regression`, `Kamar Mandi` memiliki koefisien negatif kecil (-Rp 10,03 Juta/unit), dan pada `Polynomial Regression`, `Kamar Tidur × Kamar Mandi` bernilai sangat positif (+Rp 1,28 M) sementara `Kamar Tidur²` bernilai negatif (-Rp 1,17 M). Hal ini **bukan berarti kamar mandi mengurangi harga properti secara kausal**, melainkan merupakan fenomena klasik **multikolinearitas tinggi** ($r_{\text{KT,KM}} = 0{,}9637$ dan $r_{\text{LB,KT}} = 0{,}9212$): ketika dua prediktor hampir kolinear, pasangan koefisien saling mengompensasi (*variance inflation* / efek penyeimbang) agar efek gabungannya tetap akurat. Penjelasan ini mendemonstrasikan pemahaman mendalam atas konsep kolinearitas regresi berganda (James et al., 2021).

### 5.6 Galeri Grafik Evaluasi Artefak (`ml/artifacts/`)

Setiap eksekusi `python ml/train_and_evaluate.py` menghasilkan 5 grafik PNG beresolusi tinggi (150 DPI) yang juga disajikan otomatis melalui endpoint `/artifacts/*.png`:

| No | File Artefak | Deskripsi Visualisasi |
|---:|---|---|
| 1 | [`ml/artifacts/actual_vs_predicted.png`](ml/artifacts/actual_vs_predicted.png) | *Scatter plot* **Actual vs Predicted** ketiga model berdampingan (pembedaan warna `Rumah` vs `Tanah` dan garis ideal $y = x$). |
| 2 | [`ml/artifacts/residual_plot.png`](ml/artifacts/residual_plot.png) | Diagnostik **Residuals vs Predicted** & histogram distribusi residual + kurva KDE untuk model terbaik (*Polynomial Degree 2*). |
| 3 | [`ml/artifacts/model_comparison.png`](ml/artifacts/model_comparison.png) | Grafik batang komparatif **Test $R^2$ vs 5-Fold CV $R^2$**, **Test RMSE**, dan **Test MAPE** ketiga algoritma. |
| 4 | [`ml/artifacts/feature_importance.png`](ml/artifacts/feature_importance.png) | Diagram batang horizontal **Top 15 Koefisien Fitur Terstandarisasi** model terbaik (hijau = positif, merah = negatif). |
| 5 | [`ml/artifacts/eda_price_by_kecamatan.png`](ml/artifacts/eda_price_by_kecamatan.png) | Ringkasan EDA **Rata-Rata Harga Properti** & **Rata-Rata Harga per $\text{m}^2$ Tanah** di 12 kecamatan Bandung. |

---

## 6. Dokumentasi REST API & Antarmuka Web

### 6.1 Spesifikasi Endpoint REST API (`backend/main.py`)

Backend dibangun menggunakan **FastAPI** dengan validasi skema **Pydantic v2** (otomatis menolak input di luar rentang wajar, memvalidasi 12 nama kecamatan resmi, menegakkan aturan domain `Tanah` $\rightarrow$ bangunan & kamar $= 0$, serta memberi batas bawah wajar prediksi Rp 50 Juta apabila input diekstrapolasi jauh di luar distribusi latih). Dokumentasi interaktif Swagger UI tersedia di `http://127.0.0.1:8000/docs`.

| Method | Endpoint | Deskripsi |
|---|---|---|
| `GET` | `/` | Menyajikan antarmuka web utama BumiPrice (`frontend/index.html`). |
| `GET` | `/health` | Pemeriksaan status layanan, model aktif terbaik, dan jumlah baris dataset. |
| `POST` | `/predict` | Menjalankan prediksi harga properti menggunakan model terbaik (atau model pilihan pengguna), mengembalikan interval $\pm\text{MAE}$, harga/$\text{m}^2$, benchmark kecamatan, perbandingan 3 model, serta 8 kontribusi fitur lokal teratas. |
| `POST` | `/explain-ai` | Modul narasi analitis opsional berbasis [`backend/openai_explainer.py`](backend/openai_explainer.py) (OpenAI Responses API + *automatic fallback* deterministik) yang menarasikan keluaran prediksi regresi secara terikat (*grounded*). |
| `GET` | `/metrics` | Mengembalikan ringkasan metrik 3 model + *Naive Baseline*, *overfitting gap*, CV metrics, statistik residual, *slice metrics*, prediksi test set, dan URL 5 grafik artefak. |
| `GET` | `/feature-importance` | Mengembalikan daftar lengkap koefisien fitur terurut (mendukung query `?model=multiple_linear_regression\|polynomial_regression\|ridge_regression`). |
| `GET` | `/eda-summary` | Mengembalikan hasil audit kualitas data, statistik deskriptif, matriks korelasi, histogram harga, agregasi per kecamatan, serta daftar opsi valid untuk formulir UI. |
| `GET` | `/artifacts/{filename}` | Menyajikan 5 grafik evaluasi PNG dan file artefak statis dari `ml/artifacts/`. |
| `GET` | `/docs` | Dokumentasi interaktif OpenAPI / Swagger UI bawaan FastAPI. |

#### Contoh Permintaan `POST /predict`

```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "kecamatan": "Dago",
    "luas_tanah_m2": 200,
    "luas_bangunan_m2": 220,
    "kamar_tidur": 4,
    "kamar_mandi": 3,
    "sertifikat": "SHM",
    "tipe_properti": "Rumah"
  }'
```

**Struktur Respons `POST /predict` (Ringkasan Field Utama):**
- `active_model`: metadata model regresi aktif (`key`, `display_name`, `test_r2`, `test_mae_rp`, `test_rmse_rp`, `test_mape_pct`).
- `predicted_price_rp`: hasil estimasi deterministik dari model Scikit-Learn (dalam Rupiah).
- `confidence_range_rp`: `{ low_rp, high_rp, margin_mae_rp }` berbasis margin kesalahan historis Test MAE.
- `price_per_m2_tanah_rp`: estimasi efektif per $\text{m}^2$ tanah.
- `kecamatan_benchmark`: statistik pasar kecamatan terkait (`avg_price_rp`, `median_price_rp`, `avg_price_per_m2_rp`, `count`).
- `model_comparisons`: perbandingan prediksi dari ketiga model (*Multiple Linear*, *Polynomial Degree 2*, dan *Ridge L2*).
- `explanation`: `{ intercept_rp, top_contributions }` berisi dekomposisi kontribusi lokal $\hat{\beta}_j \cdot x_{ij}$ untuk 8 fitur paling berpengaruh.

### 6.2 Prinsip Akademik Ketat Modul Narasi Analitik (`POST /explain-ai`)

Modul [`backend/openai_explainer.py`](backend/openai_explainer.py) dirancang dengan batas tanggung jawab akademik yang ketat:

- **Pemisahan Tegas Prediksi vs Narasi:** Prediksi harga **100% dihitung secara deterministik oleh model regresi Scikit-Learn**. Modul `/explain-ai` **tidak pernah** menghitung, menebak, atau mengubah angka prediksi harga.
- **Integrasi OpenAI Responses API (Opsional):** Apabila variabel lingkungan `OPENAI_API_KEY` tersedia, modul memanggil endpoint resmi `POST https://api.openai.com/v1/responses` (default model `gpt-4.1-mini`, dapat dikonfigurasi melalui `OPENAI_MODEL` dan `OPENAI_BASE_URL`, dengan `store: false`) menggunakan **Structured Outputs** (`text.format.type = "json_schema"`, `strict: true`) untuk menghasilkan objek terstruktur `{ narrative_summary, bullet_insights, model_comparison_note, source, model_used_for_narrative }` yang 100% terikat (*grounded*) pada angka JSON hasil regresi.
- ***Graceful Fallback* Deterministik:** Apabila `OPENAI_API_KEY` tidak diatur atau terjadi gangguan jaringan/HTTP, sistem secara otomatis beralih tanpa *error* ke mesin analitis deterministik bawaan (`source = "deterministic_academic_engine"`, `model_used_for_narrative = "deterministic-academic-engine-v1"`), sehingga demo presentasi tetap berjalan mulus secara *offline* sekalipun.

### 6.3 Arsitektur Antarmuka Web (`frontend/index.html`)

Antarmuka *Single-Page Application* (SPA) dibangun menggunakan **Tailwind CSS** (tipografi *Plus Jakarta Sans*, palet *Emerald/Teal* `#0F766E` yang bersih dan responsif) dan **Plotly.js v2.35.2** dengan tiga tab utama:

1. **Tab 1 — Prediksi Harga:** Formulir input spesifikasi properti dengan validasi otomatis `Rumah` vs `Tanah`, pemilih algoritma regresi, **4 Preset Simulasi Cepat Presentasi** (*Rumah Dago Premium*, *Rumah Antapani Keluarga*, *Rumah Buah Batu*, *Tanah Kavling Bojongsoang*), kartu estimasi harga + rentang $\pm\text{MAE}$, perbandingan 3 model, grafik kontribusi fitur lokal, dan panel analisis naratif.
2. **Tab 2 — Evaluasi & Validasi Model:** Tabel perbandingan metrik lengkap (termasuk *Naive Baseline*, *Overfitting Gap*, dan *5-Fold CV*), plot interaktif Plotly *Actual vs Predicted*, *Residual Plot*, *Feature Importance*, evaluasi per segmen (`Rumah` vs `Tanah`), serta galeri 5 grafik artefak PNG.
3. **Tab 3 — Eksplorasi Data (EDA):** Ringkasan audit kualitas data, KPI distribusi harga Bandung, grafik rata-rata harga & harga/$\text{m}^2$ per kecamatan, histogram distribusi harga, dan *heatmap* korelasi Pearson antar-fitur numerik.

---

## 7. Panduan Instalasi, Penggunaan, & Pengujian Otomatis

### 7.1 Prasyarat & Instalasi Dependensi

Pastikan **Python 3.10+** sudah terpasang, lalu buat *virtual environment* dan pasang paket dari `requirements.txt`:

```bash
# 1. Buat & aktifkan virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# (Alternatif macOS / Linux)
# python3 -m venv .venv && source .venv/bin/activate

# 2. Pasang seluruh dependensi
pip install -r requirements.txt
```

### 7.2 Menjalankan *Pipeline* Data & Pelatihan Model

```bash
# 1. (Opsional) Generate ulang dataset sintetis terkontrol (500 baris, seed=42)
python ml/generate_sample_data.py --rows 500 --seed 42

# 2. Latih & evaluasi ketiga model regresi (menghasilkan .joblib, metrics.json, dan 5 grafik PNG)
python ml/train_and_evaluate.py
```

### 7.3 Menjalankan Server Aplikasi Web (FastAPI)

```bash
# Jalankan server lokal di port 8000
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
```

Buka peramban (*browser*) ke:
- **Aplikasi Web BumiPrice:** `http://127.0.0.1:8000`
- **Swagger UI / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health Check:** `http://127.0.0.1:8000/health`

*(Opsional)* Untuk mengaktifkan narasi via OpenAI Responses API pada `/explain-ai`, atur *environment variable* sebelum menjalankan `uvicorn` (jangan pernah menyimpan API key di kode sumber atau Git):

```powershell
# Windows PowerShell (opsional — jika dilewati, sistem otomatis memakai fallback deterministik)
$env:OPENAI_API_KEY="sk-..."
$env:OPENAI_MODEL="gpt-4.1-mini"
uvicorn backend.main:app --reload
```

### 7.4 Menjalankan Pengujian Otomatis (*Unit & Integration Tests*)

Untuk memverifikasi integritas *pipeline* pelatihan, validasi input domain, serta seluruh endpoint REST API secara otomatis:

```bash
python -m unittest discover -s tests -v
```

---

## 8. Keterbatasan (*Limitations*) & Rencana Pengembangan (*Future Work*)

### 8.1 Keterbatasan (*Limitations*)

1. **Dataset Sintetis Terkontrol:** Walaupun parameter harga per kecamatan disusun mendekati kondisi pasar properti Bandung, model belum dilatih langsung pada data transaksi riil bersertifikat (PPAT/BPN) atau hasil survei lapangan terbaru.
2. **Keterbatasan Atribut Mikro & Spasial:** Variabel penentu harga di dunia nyata seperti lebar akses jalan (*row* jalan), jarak ke gerbang tol (Pasteur/Buah Batu/Gedebage), jarak ke fasilitas publik/kampus (ITB, Unpad, Telkom University), usia bangunan, kualitas renovasi, serta risiko banjir mikro belum termasuk dalam skema 8 kolom saat ini.
3. **Heteroskedastisitas pada Properti Kelas Atas:** Karena harga properti di Bandung merentang lebar dari Rp 613 Juta hingga Rp 9,06 Miliar dengan derau proporsional (~7,5%), residual absolut dalam Rupiah cenderung lebih lebar pada segmen properti mewah dibandingkan properti menengah.
4. **Ketiadaan Regularisasi pada Model Polinomial:** Pada eksperimen saat ini, `Polynomial Regression (Degree 2)` menggunakan OLS tanpa penalti, sehingga 30 fiturnya mengalami sedikit peningkatan variansi 5-Fold CV (`std = 0,0145`) akibat multikolinearitas suku interaksi.
5. **Ketiadaan Dimensi Temporal:** Model bersifat *cross-sectional* statis dan belum menangkap laju inflasi atau tren apresiasi harga properti antar-tahun.

### 8.2 Rencana Pengembangan (*Future Work*)

1. **Integrasi Data Riil & Geospasial:** Menghubungkan *pipeline* dengan data terbuka Zona Nilai Tanah (ZNT) **BHUMI ATR/BPN** serta fitur jarak berbasis koordinat (*latitude/longitude*) ke *Points of Interest* (POI) Kota Bandung via OpenStreetMap.
2. ***Regularized Polynomial Regression* (Polynomial + Ridge / Lasso / ElasticNet):** Menggabungkan ekspansi polinomial derajat 2 dengan regularisasi $L_2$ atau $L_1/L_2$ (`RidgeCV` / `ElasticNetCV`) untuk meraih *bias* rendah sekaligus *variance* serendah Ridge.
3. **Transformasi Target Logaritmik ($\ln y$):** Menggunakan `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` guna menstabilkan variansi residual (mengatasi heteroskedastisitas) dan mengoptimalkan kesalahan persentase (MAPE) secara langsung.
4. **Validasi Temporal (*Time-Based Split*):** Ketika data transaksi riil bertanggal tersedia, menerapkan *rolling temporal validation* agar model teruji memprediksi harga pada periode masa depan secara realistis.

---

## 9. Daftar Pustaka

1. **Bishop, C. M.** (2006). *Pattern Recognition and Machine Learning*. New York, NY: Springer (Information Science and Statistics). ISBN 978-0-387-31073-2. DOI: [https://doi.org/10.1007/978-0-387-45528-0](https://doi.org/10.1007/978-0-387-45528-0)
2. **James, G., Witten, D., Hastie, T., & Tibshirani, R.** (2021). *An Introduction to Statistical Learning: with Applications in R* (2nd ed.). New York, NY: Springer (Springer Texts in Statistics). ISBN 978-1-0716-1417-4. DOI: [https://doi.org/10.1007/978-1-0716-1418-1](https://doi.org/10.1007/978-1-0716-1418-1)
3. **Hastie, T., Tibshirani, R., & Friedman, J.** (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). New York, NY: Springer (Springer Series in Statistics). ISBN 978-0-387-84858-7. DOI: [https://doi.org/10.1007/978-0-387-84858-7](https://doi.org/10.1007/978-0-387-84858-7)
4. **Hoerl, A. E., & Kennard, R. W.** (1970). Ridge Regression: Biased Estimation for Nonorthogonal Problems. *Technometrics*, 12(1), 55–67. DOI: [https://doi.org/10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
5. **Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., Blondel, M., Prettenhofer, P., Weiss, R., Dubourg, V., Vanderplas, J., Passos, A., Cournapeau, D., Brucher, M., Perrot, M., & Duchesnay, É.** (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research (JMLR)*, 12, 2825–2830. URL: [http://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf](http://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf)
6. **Scikit-learn Developers.** *Linear Models User Guide*, `RidgeCV`, dan `PolynomialFeatures` — Official Documentation. URL: [https://scikit-learn.org/stable/modules/linear_model.html](https://scikit-learn.org/stable/modules/linear_model.html), [https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeCV.html](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.RidgeCV.html), dan [https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.PolynomialFeatures.html)
7. **Ramírez, S.** *FastAPI Framework — Official Documentation*. URL: [https://fastapi.tiangolo.com](https://fastapi.tiangolo.com)
8. **Plotly Technologies Inc.** *Plotly JavaScript Open Source Graphing Library — Official Documentation*. URL: [https://plotly.com/javascript/](https://plotly.com/javascript/)
9. **OpenAI.** *OpenAI Responses API Reference — Official Documentation*. URL: [https://platform.openai.com/docs/api-reference/responses](https://platform.openai.com/docs/api-reference/responses)
10. **Badan Pusat Statistik (BPS) Kota Bandung.** *Portal Resmi Data Statistik Kewilayahan Kota Bandung*. URL: [https://bandungkota.bps.go.id/](https://bandungkota.bps.go.id/)
11. **Kementerian Agraria dan Tata Ruang / Badan Pertanahan Nasional (ATR/BPN).** *BHUMI ATR/BPN — Peta Interaktif dan Katalog Data Zona Nilai Tanah (ZNT)*. URL: [https://bhumi.atrbpn.go.id/](https://bhumi.atrbpn.go.id/)
