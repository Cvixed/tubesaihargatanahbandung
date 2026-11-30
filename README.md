# BumiPrice — Sistem Prediksi Harga Tanah & Rumah di Bandung Berbasis Web (100% Python + Streamlit)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn-F7931E.svg)](https://scikit-learn.org/)

**BumiPrice** adalah aplikasi web minimalis, transparan, dan **100% berbasis Python (Streamlit)** untuk memprediksi harga properti (tanah kosong dan rumah) di wilayah Bandung. Proyek ini disusun untuk memenuhi Tugas Besar mata kuliah **Kecerdasan Buatan / Pengenalan Pola Berbasis Pembelajaran Mesin**, dengan mematuhi batasan kurikulum secara ketat: hanya menggunakan **4 algoritma regresi materi kelas**, **pembagian data 80:20 + 5-Fold Cross-Validation**, serta **4 metrik evaluasi wajib** ($\text{MSE}$, $\text{RMSE}$, $\text{MAE}$, dan $R^2$).

---

## 1. Ringkasan Akademik & Batasan Kurikulum

| Aspek | Spesifikasi Wajib BumiPrice |
| :--- | :--- |
| **Bahasa & Framework** | 100% Python menggunakan **Streamlit** (tanpa FastAPI/HTML/JS terpisah) |
| **Library Resmi** | `streamlit`, `pandas`, `numpy`, `scikit-learn`, `matplotlib` |
| **Algoritma Wajib (4 Model)** | 1. **Regresi Linier Sederhana** (*Simple Linear Regression*, 1 fitur: `luas_tanah`)<br>2. **Regresi Linier Berganda** (*Multiple Linear Regression* — **Model Utama**)<br>3. **Regresi Polinomial** (*Polynomial Regression*, `degree=2`)<br>4. **Support Vector Regression (SVR)** (kernel RBF dengan `StandardScaler`) |
| **Algoritma Terlarang** | Tidak menggunakan Ridge, Lasso, Random Forest, XGBoost, maupun Neural Network |
| **Skema Validasi** | Split **80% Data Training** / **20% Data Testing (Unseen Data)** + **K-Fold Cross-Validation ($K=5$)** untuk mendeteksi *overfitting* |
| **Metrik Evaluasi (4 Metrik)** | **MSE**, **RMSE**, **MAE**, dan **$R^2$** (*Koefisien Determinasi*) |
| **Satuan Target** | `harga_juta` (Juta Rupiah) agar persamaan regresi dan nilai galat mudah dibaca |

---

## 2. Struktur Proyek Minimalis

```text
bumiprice/
├── data/
│   └── bandung_property.csv   # Dataset properti Bandung (250 sampel, 6 kolom)
├── generate_data.py           # Skrip generator dataset realistis sementara (min. 150 sampel)
├── model_pipeline.py          # Preprocessing, training 4 model regresi, 5-Fold CV, & metrik MSE/RMSE/MAE/R²
├── app.py                     # Aplikasi web utama berbasis Streamlit (3 tab interaktif)
├── tests/
│   └── test_pipeline.py       # Unit test otomatis untuk pipeline ML & Streamlit app
├── requirements.txt           # Daftar 5 library Python utama
└── README.md                  # Dokumentasi akademik lengkap
```

---

## 3. Format Dataset & Sumber Data (`data/bandung_property.csv`)

Dataset disimpan dalam format CSV sederhana dengan **6 kolom** (`250` sampel bersih, `0` *missing values*, `183` rumah & `67` tanah kosong):

| Kolom | Tipe | Deskripsi | Contoh Nilai |
| :--- | :--- | :--- | :--- |
| `kecamatan` | Kategorikal | Lokasi properti pada 8 kecamatan Bandung (`Dago`, `Setiabudi`, `Lengkong`, `Buah Batu`, `Antapani`, `Arcamanik`, `Bojongsoang`, `Cibiru`) | `"Antapani"` |
| `luas_tanah` | Numerik | Luas bidang tanah dalam $\text{m}^2$ | `150` |
| `luas_bangunan` | Numerik | Luas bangunan dalam $\text{m}^2$ (`0` jika tanah kosong) | `120` atau `0` |
| `kamar_tidur` | Numerik (int) | Jumlah kamar tidur (`0` jika tanah kosong) | `3` atau `0` |
| `kamar_mandi` | Numerik (int) | Jumlah kamar mandi (`0` jika tanah kosong) | `2` atau `0` |
| `harga_juta` | Target kontinu | Harga properti dalam **Juta Rupiah** (`850` = Rp 850 Juta) | `1850` |

### Transparansi Data & Cara Mengganti dengan Dataset Asli
- Dataset awal dibuat menggunakan `generate_data.py` (`seed=42`) dengan hierarki tarif tanah per $\text{m}^2$ yang mencerminkan gradien spasial nyata Kota & Kabupaten Bandung (Bandung Utara premium seperti Dago/Setiabudi hingga Bandung Timur/Selatan yang lebih terjangkau seperti Bojongsoang/Cibiru, selaras dengan pola Zona Nilai Tanah pada portal BHUMI ATR/BPN).
- **Mengganti dengan data Kaggle / survei lapangan:** Anda dapat langsung menimpa `data/bandung_property.csv` (atau mengunggah file CSV melalui *sidebar* Streamlit `Upload CSV Properti Baru`) selama file CSV memiliki ke-6 nama kolom di atas. Pipeline akan otomatis menjalankan pembersihan, *encoding*, *scaling*, *split* 80:20, dan *5-Fold CV* ulang tanpa mengubah kode.

---

## 4. Alur Pembelajaran Mesin (Framework Kuliah Pengenalan Pola)

```mermaid
flowchart TD
    A["Dataset CSV (data/bandung_property.csv, n=250)"] --> B["Audit & Pembersihan Data (Hapus target tidak valid, normalisasi tanah kosong)"]
    B --> C["Split 80:20 SEBELUM Preprocessing (Mencegah Data Leakage)"]
    C --> D["Data Training 80% (n=200)"]
    C --> E["Data Testing / Unseen 20% (n=50)"]
    D --> F["Preprocessing dalam Pipeline (Imputasi, One-Hot Encoding, StandardScaler / Poly Deg 2)"]
    F --> G["5-Fold Cross-Validation (K=5) pada Data Training"]
    F --> H["Training Penuh 4 Model Regresi (Simple, Multiple, Polynomial Deg 2, SVR RBF)"]
    G --> I["Deteksi Overfitting (Bandingkan Train R² vs CV R² vs Test R²)"]
    H --> J["Evaluasi pada Unseen Data (MSE, RMSE, MAE, R²)"]
    E --> J
    J --> K["Antarmuka Web Streamlit (app.py — 3 Tab)"]
```

> **Prinsip Pencegahan *Data Leakage*:** Pemisahan **80% Training** dan **20% Testing** dilakukan **sebelum** fitting `SimpleImputer`, `OneHotEncoder`, `PolynomialFeatures`, maupun `StandardScaler`. Seluruh transformasi dibungkus di dalam `sklearn.pipeline.Pipeline` sehingga *5-Fold Cross-Validation* melakukan *fit* transformer secara terpisah pada setiap *fold* latih.

---

## 5. Landasan Teori & Rumus Matematis

### A. Empat Algoritma Regresi Wajib

#### 1. Regresi Linier Sederhana (*Simple Linear Regression*)
Memodelkan hubungan linear antara satu fitur utama $x = \text{luas\_tanah}$ terhadap harga $y = \text{harga\_juta}$:

$$\hat{y} = b_0 + b_1 x$$

dengan solusi *Ordinary Least Squares* (OLS):

$$b_1 = \frac{\sum_{i=1}^{n}(x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=1}^{n}(x_i - \bar{x})^2}, \qquad b_0 = \bar{y} - b_1 \bar{x}$$

#### 2. Regresi Linier Berganda (*Multiple Linear Regression* — Model Utama)
Memodelkan harga menggunakan seluruh fitur properti ($p$ fitur hasil penggabungan fitur numerik dan *One-Hot Encoding* `kecamatan` dengan `drop="first"` untuk mencegah *dummy variable trap*):

$$\hat{y} = b_0 + b_1 x_1 + b_2 x_2 + \dots + b_p x_p = \mathbf{x}^T \mathbf{b}$$

Parameter vektor $\hat{\mathbf{b}}$ diperoleh dengan meminimalkan *Sum of Squared Errors* (SSE) melalui *Normal Equation*:

$$\min_{\mathbf{b}} \sum_{i=1}^{n} \left(y_i - \mathbf{x}_i^T \mathbf{b}\right)^2 \implies \hat{\mathbf{b}} = (X^T X)^{-1} X^T \mathbf{y}$$

#### 3. Regresi Polinomial (*Polynomial Regression*, Derajat $d=2$)
Memperluas $m=4$ fitur numerik menjadi fitur kuadratik dan interaksi berpasangan ($\binom{4+2}{2}-1 = 14$ suku numerik) ditambah *One-Hot Encoding* kecamatan, lalu diselesaikan dengan regresi linier:

$$\hat{y} = b_0 + \sum_{j=1}^{m} b_j x_j + \sum_{j=1}^{m} b_{jj} x_j^2 + \sum_{1 \le j < k \le m} b_{jk} x_j x_k + \sum_{c} b_c d_c$$

#### 4. Support Vector Regression (SVR — Kernel RBF)
Mencari fungsi regresi $f(\mathbf{x}) = \langle \mathbf{w}, \phi(\mathbf{x}) \rangle + b$ yang sedatar mungkin dengan toleransi galat $\epsilon$ (*$\epsilon$-insensitive loss*):

$$\min_{\mathbf{w}, b, \xi_i, \xi_i^*} \frac{1}{2}\|\mathbf{w}\|^2 + C \sum_{i=1}^{n}(\xi_i + \xi_i^*)$$

dengan pemetaan non-linear menggunakan *Radial Basis Function* (RBF) Kernel:

$$K(\mathbf{x}, \mathbf{x}') = \exp\!\left(-\gamma \|\mathbf{x} - \mathbf{x}'\|^2\right)$$

Karena jarak Euclidean $\|\mathbf{x} - \mathbf{x}'\|^2$ sensitif terhadap skala fitur, diterapkan *Z-Score Standardization* (`StandardScaler`) pada fitur numerik dan target (`TransformedTargetRegressor`):

$$z = \frac{x - \mu}{\sigma}$$

---

### B. Validasi K-Fold Cross-Validation ($K=5$) & Deteksi *Overfitting*
Data Training (80%) dibagi menjadi $K=5$ lipatan (*fold*) yang sama besar. Pada iterasi ke-$k$, model dilatih pada $K-1$ lipatan dan divalidasi pada lipatan ke-$k$:

$$\text{CV Score} = \frac{1}{K}\sum_{k=1}^{K} \text{Score}_k$$

Deteksi *overfitting* dilakukan dengan membandingkan skor **Training**, **5-Fold CV**, dan **Testing (Unseen Data)**:
- **Underfitting:** Skor Training, CV, dan Testing sama-sama rendah ($R^2 < 0{,}65$).
- **Good Fit:** Skor Training, CV, dan Testing tinggi serta konsisten (selisih $\le 0{,}04$).
- **Overfitting:** Skor Training jauh lebih tinggi daripada skor 5-Fold CV maupun Testing.

---

### C. Empat Metrik Evaluasi Wajib

1. **Mean Squared Error (MSE)** — satuan $(\text{Juta Rp})^2$:
   $$\text{MSE} = \frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2$$
2. **Root Mean Squared Error (RMSE)** — satuan $\text{Juta Rp}$ (sensitif terhadap galat besar):
   $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$
3. **Mean Absolute Error (MAE)** — satuan $\text{Juta Rp}$ (rata-rata selisih absolut):
   $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$
4. **R-Squared / Koefisien Determinasi ($R^2$)** — proporsi varians harga aktual yang dijelaskan model:
   $$R^2 = 1 - \frac{\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}{\sum_{i=1}^{n}(y_i - \bar{y})^2}$$

---

## 6. Hasil Eksperimen Aktual (`python model_pipeline.py`)

Evaluasi pada `data/bandung_property.csv` (`250` baris bersih: **Training = 200**, **Testing Unseen = 50**, `random_state=42`):

### A. Tabel Perbandingan 4 Model Regresi

| Model Regresi | Peran | Train $R^2$ | 5-Fold CV $R^2$ | Test $R^2$ | Test MSE $(\text{Jt})^2$ | Test RMSE (Juta Rp) | Test MAE (Juta Rp) | Status Generalisasi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Regresi Linier Sederhana** | Pembanding (1 fitur) | `0.4299` | `0.3999 (±0.1178)` | `0.4063` | `806.196,19` | `897,88` | `671,34` | *Underfitting* |
| **Regresi Linier Berganda** | **Model Utama** | `0.9354` | **`0.9235 (±0.0146)`** | **`0.9683`** | **`43.025,18`** | **`207,43`** | **`166,95`** | ***Good Fit* (Stabil)** |
| **Regresi Polinomial (Degree 2)** | Pembanding | `0.9407` | `0.8924 (±0.0460)` | `0.9568` | `58.725,51` | `242,33` | `182,79` | *Indikasi Overfitting Ringan* |
| **Support Vector Regression (SVR)** | Pembanding | `0.9917` | `0.9077 (±0.0636)` | `0.9472` | `71.657,64` | `267,69` | `196,46` | *Indikasi Overfitting Ringan* |

### B. Analisis Akademik Hasil Validasi
1. **Regresi Linier Sederhana** menghasilkan persamaan eksplisit $\hat{y} = 692{,}32 + 9{,}84 \times \text{luas\_tanah}$, namun mengalami ***underfitting*** ($R^2 \approx 0{,}41$) karena mengabaikan pengaruh kuat kecamatan dan luas bangunan.
2. **Regresi Linier Berganda (Model Utama)** menghasilkan performa terbaik sekaligus paling stabil pada **5-Fold CV ($R^2 = 0{,}9235 \pm 0{,}0146$)** maupun **Testing Unseen ($R^2 = 0{,}9683$, RMSE = Rp 207,43 Juta, MAE = Rp 166,95 Juta)** dengan selisih Train–CV sangat kecil (`0.0119`), membuktikan generalisasi yang sehat (*Good Fit*).
3. **Regresi Polinomial (Degree 2)** dan **SVR (RBF)** mencapai Train $R^2$ lebih tinggi (`0.9407` dan `0.9917`), tetapi skor 5-Fold CV turun (`0.8924` dan `0.9077`) dengan standar deviasi antar-*fold* lebih lebar — menunjukkan pentingnya **5-Fold Cross-Validation** dalam mendeteksi gejala *overfitting* pada model berkapasitas tinggi.

### C. Persamaan Koefisien Model Utama (`Regresi Linier Berganda`)
Intercept $b_0 = -160{,}14\text{ Juta Rp}$ dengan kecamatan referensi *One-Hot Encoding* = **Antapani**:

| Fitur | Koefisien $b_i$ (Juta Rp) | Interpretasi Marginal (ceteris paribus) |
| :--- | :---: | :--- |
| `Luas Tanah (m²)` | `+8,97` | Setiap tambahan $1\text{ m}^2$ tanah menaikkan harga $\approx\text{Rp }8{,}97\text{ Juta}$ |
| `Luas Bangunan (m²)` | `+5,34` | Setiap tambahan $1\text{ m}^2$ bangunan menaikkan harga $\approx\text{Rp }5{,}34\text{ Juta}$ |
| `Kamar Tidur` | `-37,05` | Efek parsial terpengaruh korelasi tinggi dengan luas bangunan & kamar mandi |
| `Kamar Mandi` | `+158,05` | Kenaikan jumlah kamar mandi berasosiasi kuat dengan segmen rumah menengah-atas |
| `Kecamatan: Dago` | `+1.347,82` | Premi lokasi tertinggi relatif terhadap Antapani |
| `Kecamatan: Setiabudi` | `+1.003,49` | Premi lokasi Bandung Utara relatif terhadap Antapani |
| `Kecamatan: Lengkong` | `+788,51` | Premi lokasi pusat kota relatif terhadap Antapani |
| `Kecamatan: Buah Batu` | `+139,36` | Sedikit di atas Antapani |
| `Kecamatan: Arcamanik` | `-283,19` | Lebih terjangkau dibanding Antapani |
| `Kecamatan: Bojongsoang` | `-499,65` | Bandung Selatan lebih terjangkau dibanding Antapani |
| `Kecamatan: Cibiru` | `-646,74` | Bandung Timur paling terjangkau relatif terhadap Antapani |

---

## 7. Cara Instalasi, Menjalankan, & Pengujian

### Langkah 1: Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### Langkah 2: Generate Dataset (Opsional — Sudah Tersedia)
```bash
python generate_data.py
```

### Langkah 3: Jalankan Aplikasi Web Streamlit
```bash
streamlit run app.py
```
Aplikasi akan terbuka di browser (default `http://localhost:8501`) dengan 3 tab:
1. **Prediksi Harga Properti** (input spesifikasi, mode tanah kosong, preset cepat, perbandingan 4 model, dan tabel substitusi persamaan $y = b_0 + \sum b_i x_i$).
2. **Evaluasi Model & Deteksi Overfitting** (tabel 4 model, 4 metrik wajib MSE/RMSE/MAE/$R^2$, grafik Train vs 5-Fold CV vs Test, grafik 5-Fold per *fold*, *Actual vs Predicted*, *Residual Plot*, garis lurus Regresi Linier Sederhana, dan koefisien Regresi Linier Berganda).
3. **Eksplorasi Dataset & Rumus Kuliah** (audit data, grafik rata-rata per kecamatan, histogram distribusi harga, *heatmap* korelasi Pearson, unduh CSV, dan ringkasan rumus LaTeX).

### Langkah 4: Menjalankan Unit Test Otomatis
```bash
python -m unittest discover -s tests -v
```

---

## 8. Daftar Pustaka (Sumber Akademik & Resmi Terverifikasi)

1. Bishop, C. M. (2006). *Pattern Recognition and Machine Learning*. New York: Springer. DOI: `10.1007/978-0-387-45528-0`.
2. James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021). *An Introduction to Statistical Learning: with Applications in R* (2nd ed.). New York: Springer. DOI: `10.1007/978-1-0716-1418-1`.
3. Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning: Data Mining, Inference, and Prediction* (2nd ed.). New York: Springer. DOI: `10.1007/978-0-387-84858-7`.
4. Smola, A. J., & Schölkopf, B. (2004). A tutorial on support vector regression. *Statistics and Computing*, 14(3), 199–222. DOI: `10.1023/B:STCO.0000035301.49549.88`.
5. Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830. URL: https://www.jmlr.org/papers/volume12/pedregosa11a/pedregosa11a.pdf.
6. Scikit-Learn Documentation — *Linear Models, PolynomialFeatures, Support Vector Regression (SVR), & Cross-Validation*. URL: https://scikit-learn.org/stable/supervised_learning.html.
7. Streamlit Official Documentation. URL: https://docs.streamlit.io/.
8. Badan Pusat Statistik (BPS) Kota Bandung — *Statistik Wilayah & Kependudukan Kota Bandung*. URL: https://bandungkota.bps.go.id/.
9. Kementerian ATR/BPN — *BHUMI Peta Zona Nilai Tanah (ZNT)*. URL: https://bhumi.atrbpn.go.id/.
