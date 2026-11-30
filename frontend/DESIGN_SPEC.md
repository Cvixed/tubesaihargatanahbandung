# BumiPrice — Spesifikasi Desain Visual (Studio Design Specification)

**Proyek:** BumiPrice — Studio Valuasi Properti & Pengenalan Pola Bandung  
**Cakupan:** Antarmuka Web 3 Tab (`Prediksi Harga`, `Evaluasi & Validasi Model`, `Eksplorasi Data`)  
**Pendekatan:** *Two-Pass Studio Design Process* — Kartografi Urban Bandung, Presisi Cetak Biru Arsitektur, dan Jurnalisme Data Indonesia yang Bersih.

---

## 1. Arah Estetika & Prinsip Identitas

### Akar Materi Subjek (Bandung Architectural Cartography)
BumiPrice bukan dasbor SaaS komersial generik; ia adalah **lembar taksiran properti (*appraisal ledger*) dan atlas analisis regresi akademik** untuk wilayah Cekungan Bandung (dari dataran tinggi utara Dago–Setiabudi–Cidadap hingga koridor selatan–timur Buah Batu–Gedebage–Bojongsoang).

Identitas visual diambil langsung dari material dan vernakular dunia nyata tersebut:
- **Kertas kalkir & gambar kerja arsitektur Bandung** (proporsi bersih warisan Art Deco tropis Braga–Isola–Ganesha): bidang datar yang tenang, garis struktur 1px yang tegas, dan hierarki radius sudut yang minimal (`4px` untuk input, `6px` untuk lembar kerja—bukan `rounded-2xl` seragam di segala tempat).
- **Tinta cetak biru (*blueprint cobalt*) & batu andesit**: satu aksen biru kartografis yang berwibawa dipadukan dengan tinta abu-batu pekat di atas kanvas mineral sejuk.
- **Jurnalisme data editorial Indonesia**: angka Rupiah dan metrik evaluasi (`R²`, `MAE`, `RMSE`, `MAPE`) berbicara lewat skala tipografi, angka tabular (*tabular-nums*), dan penanda spasial—bukan lewat bayangan kotak (*card shadow*) atau warna pil pelangi.

### Prinsip Pengendali ("Spend Your Boldness in One Place")
1. **Satu momen visual yang berkesan:** **Lembar Taksiran Properti (*Valuation Dossier*)** pada Tab 1, yang menggabungkan angka taksiran berukuran besar dengan **Pita Skala Valuasi (*Horizontal Valuation Ruler*)**—sebuah penggaris kartografis yang langsung memetakan posisi harga prediksi, rentang wajar `± MAE`, dan rata-rata kecamatan pada satu sumbu visual. Segala elemen di sekitarnya dibuat tenang dan disiplin.
2. **Struktur visual adalah informasi:** Garis tepi, pembagi vertikal (`divide-x`), dan penanda aktif (`2px` atau `4px` datum rule) hanya muncul untuk memisahkan fungsi atau menunjukkan status aktif—bukan hiasan.
3. **Gerak minimal dan responsif:** Tidak ada animasi *fade-and-slide-up* saat memuat halaman dan tidak ada efek melayang (*hover lift*) pada setiap panel. Transisi hanya merespons aksi pengguna (`150ms ease-out` pada perpindahan tab, tombol, dan pembaruan angka/penggaris), serta menghormati `@media (prefers-reduced-motion: reduce)`.
4. **Rata kiri sebagai standar:** Seluruh judul, formulir, narasi analisis, dan label teks rata kiri; angka pada kolom tabel dan nilai komparatif rata kanan dengan `font-variant-numeric: tabular-nums`.

---

## 2. Sistem Warna (5 Token Inti + 2 Token Semantik Data)

### Palet Inti (5 Named Hex Tokens)

| Nama Token | CSS Variable | Hex | Peran Spesifik | Target Kontras WCAG |
| :--- | :--- | :--- | :--- | :--- |
| **Kertas Kalkir** | `--bp-canvas` | `#F3F5F7` | Latar belakang utama halaman (*drafting canvas*). Mineral sejuk, membedakan diri dari `#F8FAFC` bawaan Tailwind maupun `#F4F1EA` krem generik. | Dasar halaman |
| **Kapur Isola** | `--bp-surface` | `#FFFFFF` | Bidang lembar taksiran, panel formulir, tabel perbandingan, dan area grafik Plotly. Dipisahkan dari kanvas oleh garis batas struktural (`#D8E0E8`), bukan *drop shadow* tebal. | Dasar konten |
| **Andesit Cekungan** | `--bp-ink` | `#15202B` | Tinta utama untuk judul, angka harga utama, teks isi, dan nilai sel tabel. | **16.5:1** di `#FFFFFF` (AAA), **15.1:1** di `#F3F5F7` (AAA) |
| **Abu Skala** | `--bp-ink-muted` | `#52606D` | Teks sekunder, label sumbu grafik, keterangan bantu formulir, catatan metodologi, dan footer. | **6.46:1** di `#FFFFFF` (AA+), **5.91:1** di `#F3F5F7` (AA+) |
| **Biru Cetak Biru** | `--bp-accent` | `#1B4D7E` | Satu-satunya warna aksen UI: tombol CTA utama, garis bawah tab aktif, datum rule 4px pada Lembar Taksiran, status fokus keyboard, seri data primer (`Rumah`), dan kontribusi fitur positif. | **8.72:1** teks `#FFFFFF` di atas `#1B4D7E` (AAA); **7.98:1** di atas `#F3F5F7` (AAA) |

### Token Turunan Struktural & Semantik Data (Terbatas pada Grafik & Diagnostik)
- **Garis Struktur (`--bp-border`):** `#D8E0E8` (turunan netral dari `--bp-ink` untuk garis tepi 1px, pembagi tabel, dan *gridline* grafik halus).
- **Lapisan Sorot Halus (`--bp-accent-tint`):** `#EEF3F8` (4–6% tint dari `--bp-accent`, khusus untuk latar panel narasi `/explain-ai` dan baris model aktif pada tabel evaluasi).
- **Kuningan Patok (`--bp-data-secondary`):** `#8F6014` — **khusus data & peringatan ringan:** seri kategori kedua (`Tanah Kavling` pada *scatter plot*), garis tren `MAPE (%)`, dan catatan mode Tanah Kavling. Kontras **5.45:1** di `#FFFFFF` (AA) dan **4.99:1** di `#F3F5F7` (AA).
- **Merah Galat (`--bp-data-negative`):** `#B42334` — **khusus diagnostik & galat:** koefisien/kontribusi fitur negatif, garis referensi ideal `y = x` / `residual = 0`, dan pesan kesalahan koneksi API. Kontras **6.50:1** di `#FFFFFF` (AA+).

> **Aturan Keras Warna:** Tidak ada *linear-gradient* pada kartu KPI, tidak ada *hero gradient wash*, tidak ada warna ungu/teal generik, dan tidak ada 4 warna badge pelangi pada kartu metrik.

---

## 3. Sistem Tipografi (2 Keluarga Google Fonts)

### Pasangan Font & Peran
Muat melalui Google Fonts:
```html
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500;12..96,600;12..96,700&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap" rel="stylesheet" />
```

1. **Display & Identitas Arsitektural — `Bricolage Grotesque`** (`500, 600, 700`)
   - Karakter neo-grotesque berstruktur kuat dengan proporsi skulptural yang khas untuk arsitektur & kartografi modern.
   - **Peran:** Wordmark `BumiPrice`, angka utama hasil prediksi (`Rp 4,62 Miliar`), angka utama KPI evaluasi, dan judul bagian (*section heading* H1/H2).
2. **Teks Kerja, Tabel & Analitik — `IBM Plex Sans`** (`400, 500, 600, 700`)
   - Humanis-teknis dengan keterbacaan prima untuk bahasa Indonesia, angka yang tegas, serta dukungan penuh `font-variant-numeric: tabular-nums`.
   - **Peran:** Seluruh label formulir, input, tab navigasi, tabel evaluasi, narasi `/explain-ai`, dan tipografi grafik Plotly.

### Skala Tipografi (Modular ~1.25 dengan Lompatan Terukur pada Nilai Taksiran)

| Peran | Font Family | Ukuran (`clamp` / rem) | Weight | Line-Height | Tracking | Aturan Pemakaian |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Angka Taksiran Utama** | Bricolage Grotesque | `clamp(2rem, 3.6vw, 3rem)` (32–48px) | `700` | `1.08` | `-0.03em` | `tabular-nums`; hanya untuk nilai estimasi harga utama di Tab 1. |
| **Angka KPI Evaluasi / EDA** | Bricolage Grotesque | `1.75rem` (28px) | `600` | `1.15` | `-0.02em` | `tabular-nums`; digunakan pada *metric ledger strip* Tab 2 & Tab 3. |
| **Judul Tab / Halaman (H2)** | Bricolage Grotesque | `1.375rem` (22px) | `600` | `1.25` | `-0.015em` | *Sentence case*. Tidak boleh memberi warna/italic berbeda pada satu kata di tengah judul. |
| **Judul Panel / Grafik (H3)** | IBM Plex Sans | `0.9375rem` (15px) | `600` | `1.35` | `-0.005em` | *Sentence case*. Selalu lugas menjelaskan isi grafik. |
| **Narasi Analisis (`/explain-ai`)** | IBM Plex Sans | `0.9375rem` (15px) | `400` | `1.65` | `0` | Batas panjang baris wajib `max-width: 65ch` (~60–70 karakter/baris). |
| **Teks Tubuh & Kontrol Input** | IBM Plex Sans | `0.875rem` (14px) | `400 / 500` | `1.5` | `0` | Label formulir memakai `500` *sentence case* — **dilarang** `uppercase tracking-wider`. |
| **Keterangan & Metadata Tabel** | IBM Plex Sans | `0.75rem` (12px) | `400 / 500` | `1.45` | `0` | Warna `--bp-ink-muted` (`#52606D`). Jangan memakai `font-mono` pada label kecil; gunakan `tabular-nums` pada angka. |

### Aturan Tipografi Anti-Slop
- **Dilarang `uppercase` + `tracking-wider`** pada label input, label KPI, *header* tabel, maupun *eyebrow* di atas judul. Gunakan *sentence case* (`Luas tanah (m²)`, `Skor R² uji`, `Tipe properti`).
- **Dilarang pemisah titik tengah (`•` / `·`)** pada string metadata atau footer. Gunakan pemisah spasi lega, garis vertikal tipis (`border-l`), atau koma natural dalam kalimat.
- **Dilarang membedakan gaya satu kata dalam judul** (mis. `Evaluasi Model — Terbaik: <span class="text-accent">Polynomial</span>`). Letakkan informasi model terbaik sebagai metadata struktural terpisah di bawah atau di sisi kanan.
- **Dilarang panah teks (`→` / `↗`)** yang ditempelkan di ujung label tombol atau tautan.

---

## 4. Arsitektur Tata Letak & Wireframe ASCII (Seluruh 3 Tab)

### Kerangka Global & Header
- Lebar maksimum kontainer: `max-w-7xl` (`1280px`), padding horizontal `px-4 sm:px-6 lg:px-8`.
- **Header sticky (`60px`):** Latar `#FFFFFF`, batas bawah `1px solid #D8E0E8` (tanpa shadow).
  - **Kiri:** Monogram SVG geometris kontur Bandung + batas kaveling (`28x28px`, garis 1.75px warna `#1B4D7E`), wordmark `BumiPrice` (`Bricolage Grotesque 700 19px`), dan keterangan singkat `Valuasi Properti Bandung` (tersembunyi di layar sangat sempit).
  - **Tengah/Kanan:** 3 tab navigasi bergaya **garis bawah editorial** (*editorial underline tabs*), tinggi penuh header, garis aktif `2px solid #1B4D7E` di bagian bawah. Tidak dibungkus kotak abu-abu `bg-slate-100 rounded-xl`.
  - **Kanan ujung (desktop `xl`):** Keterangan status teks datar tanpa pil bulat: `Model aktif: Polynomial Degree 2`.

```text
+---------------------------------------------------------------------------------------------------+
| [⊞] BumiPrice  Valuasi Properti Bandung    |  Prediksi Harga   Evaluasi Model   Eksplorasi Data  |
|                                            |  ==============                                      |
|                                                                  Model aktif: Polynomial Degree 2 |
+---------------------------------------------------------------------------------------------------+
```

---

### Tab 1: `Prediksi Harga` (Asymmetric Drafting Workspace — Grid 12 Kolom: 4 : 8)

**Konsep tata letak:** Memisahkan secara tegas **ruang kendali spesifikasi** (kiri, 4 kolom, `lg:sticky lg:top-20`) dari **Lembar Taksiran & Pembuktian Model** (kanan, 8 kolom). Preset simulasi cepat disatukan langsung di bagian atas panel input agar tidak menciptakan kartu mengambang terpisah.

```text
+-----------------------------------+  +------------------------------------------------------------+
| SPESIFIKASI PROPERTI (4 cols)     |  | ============== 4px #1B4D7E DATUM RULE ==================== |
|                                   |  | LEMBAR TAKSIRAN PROPERTI                  [kontur SVG 5%]  |
| Contoh cepat:                     |  |                                                            |
| [Dago] [Antapani] [Buah Batu]     |  | Rp 4,62 Miliar                        Rp 19,2 Juta / m²    |
| [Kavling Bojongsoang]             |  | Rp 4.620.000.000                      Efektif per m² tanah |
| --------------------------------- |  |                                                            |
| Tipe properti                     |  | Pita Rentang Wajar (± MAE Test Set) vs Rata-rata Dago      |
| [ Rumah        | Tanah kavling ]  |  |  4,37 M |---------[  ● 4,62 M  ]---------| 4,87 M          |
|                                   |  |              ▲ Rata-rata Dago: 4,19 M                      |
| Kecamatan            Sertifikat   |  |                                                            |
| [ Dago          v]   [ SHM | HGB] |  | Model: Polynomial Regression (Degree 2) · Terbaik          |
|                                   |  | (catatan: pisahkan label model & status dengan jarak/tag   |
| Luas tanah (m²)  Luas bangunan    |  |  datar, bukan middle-dot; tampilkan warning bila ada)      |
| [ 240          ] [ 220          ] |  +------------------------------------------------------------+
|                                   |  | | RINGKASAN ANALISIS HARGA (/explain-ai)                   |
| Kamar tidur      Kamar mandi      |  | | (3px garis kiri #1B4D7E, latar #EEF3F8, max-w 65ch)      |
| [ 4            ] [ 3            ] |  | |                                                          |
|                                   |  | | Harga taksiran Rp 4,62 Miliar berada 10,3% di atas      |
| Algoritma regresi                 |  | | rata-rata Dago (Rp 4,19 Miliar). Luas tanah 240 m² dan   |
| [ Otomatis (model terbaik)     v] |  | | bangunan 220 m² menjadi pendorong utama kenaikan nilai,  |
|                                   |  | | diperkuat oleh status sertifikat SHM di zona utara.      |
| +-------------------------------+ |  | |                                                          |
| |     Hitung Estimasi Harga     | |  | | Sumber: koefisien Polynomial Degree 2 dan statistik Dago |
| +-------------------------------+ |  | |                                       [Perbarui Analisis]|
+-----------------------------------+  +------------------------------------------------------------+
                                       | PERBANDINGAN 3 MODEL PADA SPESIFIKASI INI (1 Strip 3 Kol)  |
                                       | Multiple Linear    |== Polynomial (Aktif) ==| Ridge (L2)   |
                                       | Rp 4,48 Miliar     | Rp 4,62 Miliar         | Rp 4,45 M    |
                                       | R² 0,940 / MAPE 8,8| R² 0,956 / MAPE 7,4%   | R² 0,939 ... |
                                       +--------------------+------------------------+--------------+
                                       | KONTRIBUSI FITUR TERHADAP ESTIMASI                         |
                                       | Pengaruh tiap spesifikasi dari nilai dasar (Rp 2,94 Miliar)|
                                       |                                                            |
                                       |   Luas Tanah (m²)          ████████████████ +980 Jt        |
                                       |   Kecamatan: Dago          ██████████ +640 Jt              |
                                       |   Luas Bangunan (m²)       ███████ +420 Jt                 |
                                       |   Sertifikat: SHM          ██ +110 Jt                      |
                                       |   Luas Tanah²              ███ -180 Jt                     |
                                       +------------------------------------------------------------+
```

#### Aturan Khusus Panel `/explain-ai` (`Ringkasan Analisis Harga`)
- **Identitas visual:** Bukan kotak chatbot dan tidak memakai ikon bintang/kilat (`✨`/`⚡`). Gunakan panel editorial berlatar `#EEF3F8`, batas kiri `3px solid #1B4D7E`, tanpa border keliling tebal, radius `0 6px 6px 0`.
- **4 Status eksplisit:**
  1. *Idle:* Tombol sekunder `Buat Ringkasan Analisis` + 1 kalimat pengantar singkat (atau otomatis dipanggil setelah `/predict` selesai tanpa memblokir hasil prediksi numerik).
  2. *Loading:* 3 garis skeleton tenang (`width: 92%`, `80%`, `58%`, warna `#D8E0E8`) dan label `Menyusun ringkasan analisis...`.
  3. *Loaded:* 1–2 paragraf singkat (maksimal 65 karakter/baris, `IBM Plex Sans 15px`, `line-height: 1.65`) + baris atribusi sumber di bawahnya (`Disusun dari koefisien model aktif dan statistik kecamatan`) + tombol teks `Perbarui Analisis`.
  4. *Error / Fallback:* Tanpa permintaan maaf. Contoh: `Ringkasan analisis otomatis belum tersedia. Gunakan grafik kontribusi fitur di bawah untuk melihat faktor pendorong harga.` + tombol `Coba Lagi`.

#### Aturan Pita Skala Valuasi (*Horizontal Valuation Ruler*)
- Dibangun dengan HTML/CSS murni (ringan, aksesibel dengan `aria-label`):
  - Batang rel horizontal `4px` warna `#D8E0E8`.
  - Segmen rentang wajar (`low_rp` hingga `high_rp`) diisi warna `#9CC0DF` (`Biru Cetak Biru` tint 35%).
  - Titik penanda estimasi (`predicted_price_rp`) berupa lingkaran padat `10px` warna `#1B4D7E` berbingkai putih `2px`.
  - Penanda pembanding `Rata-rata Kecamatan` berupa garis vertikal `14px` warna `#8F6014` (`Kuningan Patok`) dengan label rata-rata di bawah rel.

---

### Tab 2: `Evaluasi & Validasi Model` (Academic Audit Ledger)

**Konsep tata letak:** Menghilangkan 4 kartu KPI terpisah ber-badge warna-warni. Menggantinya dengan **pita metrik terpadu (*unified metric ledger*)** dan tabel perbandingan lengkap yang menempatkan *Naive Mean Baseline* langsung sebagai baris pembanding di bagian bawah tabel.

```text
+---------------------------------------------------------------------------------------------------+
| Evaluasi dan validasi model                          [ Multiple Linear | Polynomial* | Ridge L2 ] |
| Perbandingan 3 algoritma regresi pada 100 data uji (split 80:20, 5-fold cross-validation).        |
+---------------------------------------------------------------------------------------------------+

+-------------------------+-------------------------+-------------------------+---------------------+
| Skor R² (data uji)      | Galat absolut (MAE)     | Akar galat kuadrat      | Galat relatif (MAPE)|
| 0,9561                  | Rp 218,4 Juta           | Rp 263,2 Juta           | 7,42%               |
| CV 0,9412  Latih 0,9640 | Selisih rata-rata harga | Kriteria seleksi utama  | Galat terhadap harga|
+-------------------------+-------------------------+-------------------------+---------------------+

+---------------------------------------------------------------------------------------------------+
| Tabel perbandingan performa model (klik baris untuk melihat grafik diagnostik)                    |
| Model Regresi                    Peran             Latih R²   5-Fold CV R²   Uji R²     MAE   MAPE|
| ------------------------------------------------------------------------------------------------- |
| Multiple Linear Regression       Baseline utama      0,9353   0,9234 ±0,007  0,9398  248,6 Jt 8,80|
| [■] Polynomial Regression (D2)   Model terbaik       0,9640   0,9412 ±0,009  0,9561  218,4 Jt 7,42|
| Ridge Regression (L2)            Regularisasi L2     0,9351   0,9238 ±0,006  0,9396  249,1 Jt 8,82|
| ------------------------------------------------------------------------------------------------- |
| Pembanding Naive Mean Baseline   DummyRegressor           —               — -0,0000  948,2 Jt 35,5|
+---------------------------------------------------------------------------------------------------+

+------------------------------------------------+  +-----------------------------------------------+
| Aktual vs Prediksi (data uji, n = 100)         |  | Sebaran residual terhadap harga prediksi      |
| (6 cols — Scatter Rumah ● vs Tanah ▲, garis    |  | (6 cols — Scatter terhadap garis 0 putus-putus|
|  ideal y = x warna #B42334 putus-putus)        |  |  warna #B42334 untuk uji homoskedastisitas)   |
+------------------------------------------------+  +-----------------------------------------------+

+---------------------------------------+  +--------------------------------------------------------+
| Distribusi galat residual             |  | Perbandingan skor R² dan MAPE antar model              |
| (5 cols — Histogram #1B4D7E + garis 0)|  | (7 cols — Bar Uji R² & CV R² + garis MAPE #8F6014)     |
+---------------------------------------+  +--------------------------------------------------------+

+---------------------------------------------------------+  +--------------------------------------+
| Koefisien fitur terstandarisasi (15 teratas)            |  | Evaluasi per segmen properti         |
| (8 cols — Bar horizontal #1B4D7E / #B42334)             |  | Segmen    N     R²     MAE    MAPE   |
|                                   [Buka tabel lengkap]  |  | Rumah    75  0,9288  262 Jt   8,90%  |
|                                                         |  | Tanah    25  0,9610  208 Jt   8,49%  |
|                                                         |  +--------------------------------------+
|                                                         |  | Lampiran grafik laporan (PNG 150 DPI)|
|                                                         |  | - Aktual vs Prediksi                 |
|                                                         |  | - Sebaran dan distribusi residual    |
|                                                         |  | - Perbandingan 3 model               |
|                                                         |  | - Koefisien fitur 15 teratas         |
|                                                         |  | - Harga properti per kecamatan       |
+---------------------------------------------------------+  +--------------------------------------+
```

---

### Tab 3: `Eksplorasi Data` (Bandung Cartographic Data Atlas)

**Konsep tata letak:** Memberi bobot visual terbesar (`7 : 5`) pada grafik **Harga per Kecamatan** karena disparitas geografis Cekungan Bandung adalah temuan paling informatif dalam dataset. Mengganti 4 sub-kartu kategori abu-abu dengan **tabel proporsi berbilah rasio inline**.

```text
+---------------------------------------------------------------------------------------------------+
| Eksplorasi data properti Bandung                                                                  |
| Audit kualitas dan sebaran 500 sampel properti di 12 kecamatan Bandung Raya.                      |
+---------------------------------------------------------------------------------------------------+

+-------------------------+-------------------------+-------------------------+---------------------+
| Jumlah sampel           | Rata-rata harga         | Rentang harga           | Rata-rata dimensi   |
| 500 properti            | Rp 3,05 Miliar          | Rp 613 Jt – Rp 9,06 M   | 176,4 m² tanah      |
| 0 kosong, 0 duplikat    | Median Rp 2,79 Miliar   | Minimum hingga maksimum | 159,6 m² bangunan   |
+-------------------------+-------------------------+-------------------------+---------------------+

+---------------------------------------------------------+  +--------------------------------------+
| Disparitas harga rata-rata per kecamatan (12 wilayah)   |  | Distribusi frekuensi harga properti  |
| (7 cols — Bar horizontal terurut Dago → Bojongsoang,    |  | (5 cols — Histogram rentang harga    |
|  tooltip memuat jumlah sampel & harga tanah per m²)     |  |  dalam Miliar Rp, warna #1B4D7E)     |
+---------------------------------------------------------+  +--------------------------------------+

+---------------------------------------------------------+  +--------------------------------------+
| Matriks korelasi fitur numerik (Pearson r)              |  | Komposisi tipe properti & sertifikat |
| (7 cols — Heatmap skala sekuensial Blueprint Cobalt:    |  | (5 cols — Tabel + bilah proporsi)    |
|  #F3F5F7 -> #9CC0DF -> #1B4D7E, label angka jelas)      |  |                                      |
|                                                         |  | Tipe properti                        |
|                                                         |  | Rumah   [███████████████----] 74,8%  |
|                                                         |  |         374 sampel · Median Rp 2,99 M|
|                                                         |  | Tanah   [█████--------------] 25,2%  |
|                                                         |  |         126 sampel · Median Rp 2,28 M|
|                                                         |  |                                      |
|                                                         |  | Sertifikat                           |
|                                                         |  | SHM     [███████████████----] 74,8%  |
|                                                         |  |         374 sampel · Median Rp 2,79 M|
|                                                         |  | HGB     [█████--------------] 25,2%  |
|                                                         |  |         126 sampel · Median Rp 2,78 M|
+---------------------------------------------------------+  +--------------------------------------+
```
*(Catatan implementasi: pada komposisi kategori di atas, pisahkan `374 sampel` dan `Median Rp 2,99 M` ke kolom kiri–kanan, bukan menggunakan `·` di HTML produksi.)*

### Responsivitas & Spesifisitas CSS
- **Mobile (`< 768px`):** Grid jatuh ke 1 kolom; *metric ledger strip* berubah menjadi grid `2 × 2` berbatas garis internal; navigasi tab mendukung *horizontal scroll* tanpa membungkus teks ke 2 baris; grafik Plotly mempertahankan tinggi minimum `280px`.
- **Tablet (`768px – 1023px`):** Tab 1 tumpuk vertikal (Form di atas, Lembar Taksiran di bawah); grafik diagnostik 1 kolom penuh agar sumbu terbaca jelas.
- **Desktop (`≥ 1024px`):** Grid 12 kolom aktif dengan proporsi asimetris (`4:8`, `5:7`, `7:5`, `8:4`) sesuai bobot informasi tiap panel.
- **Disiplin CSS:** Hindari mencampur kelas utilitas spacing dengan selektor kustom yang saling menimpa (`.section` vs `.panel`). Gunakan token CSS variabel (`:root`) untuk warna/border/font dan biarkan utilitas Tailwind mengatur layout grid & padding secara konsisten.

---

## 5. Self-Critique Pass (Audit `index.html` Saat Ini & Revisi Pass-2)

### Audit Pola Generik (*AI-Slop*) yang Ditemukan di `frontend/index.html` Saat Ini
1. **Default Font & Palet SaaS Teal-Slate (`index.html` baris 9, 20–27, 36–37):** Memakai `Plus Jakarta Sans` + `#F8FAFC` + `#0F766E` teal—identik dengan ribuan template dasbor generik.
2. **Kotak Hero Bergradien (`glass-hero`, baris 45–47, 221):** `linear-gradient(135deg, #0F766E 0%, #115E59 55%, #0F172A 100%)` yang memaksa angka utama masuk ke kartu gelap bergradien dengan sub-kotak `bg-white/10`.
3. **SaaS-Card Kit Seragam (`rounded-2xl border-slate-200 p-5 card-shadow` di seluruh 20+ blok):** Setiap komponen—mulai dari tombol preset kecil hingga grafik besar—memakai radius `16px` dan bayangan identik, menghilangkan hierarki visual.
4. **Label `uppercase tracking-wider` di Mana-Mana (baris 136, 151, 157, 173, 177, 185, 189, 200, 223, 305, 314, 323, 332, 463–478):** Semua label input dan label KPI memakai huruf kapital renggang, memberi kesan formulir template yang kaku dan melelahkan dibaca.
5. **Badge Pil Pelangi pada KPI Evaluasi (baris 306, 315, 324, 333):** 4 kartu KPI diberi pil warna acak (`teal`, `sky`, `indigo`, `amber`) tanpa sistem semantik.
6. **Chrome Template Generik:** Ikon kilat `⚡` pada bar preset (baris 106), pemisah middle-dot `•` di header, split badge, kartu perbandingan, dan footer (baris 67, 287, 518–519, 723, 1096), panah `↗` pada tautan artefak (baris 1073), serta pewarnaan satu frasa di tengah judul (`Terbaik: <span class="text-brand-700">`, baris 290).

### Revisi Studio Pass-1 → Pass-2 (Apa yang Ditolak & Diubah Sebelum Implementasi)
- **Penolakan Palet Hangat Krem + Terakota:** Pada eksplorasi awal sempat dipertimbangkan warna bata/terakota (`#9E3E2F`) sebagai aksen kedua arsitektur Braga. **Revisi:** Ditolak keras karena terlalu dekat dengan klise krem + terakota (`#D97757`). Diganti dengan kanvas mineral sejuk `Kertas Kalkir` (`#F3F5F7`) + satu aksen `Biru Cetak Biru` (`#1B4D7E`) + `Kuningan Patok` (`#8F6014`) khusus data sekunder.
- **Penolakan Hero Kotak Biru Gelap:** Pada draf Pass-1, kartu hasil prediksi masih berupa blok berwarna biru solid dengan teks putih. **Revisi:** Diubah menjadi **Lembar Taksiran Putih (`#FFFFFF`)** dengan datum rule `4px` biru di sisi atas, motif kontur Bandung ultra-halus (5%), dan **Pita Skala Valuasi horizontal**—jauh lebih autentik terhadap dunia penaksir properti dan jauh lebih mudah dipindai saat presentasi proyektor kelas.
- **Penggabungan 4 Kartu KPI menjadi Pita Metrik Terpadu:** Pada Pass-1, KPI masih berbentuk 4 kartu terpisah. **Revisi:** Disatukan menjadi 1 *ledger strip* 4 kolom berbatas garis 1px di Tab 2 dan Tab 3 untuk memutus pengulangan grid kartu yang monoton.
- **Penghapusan `font-mono` Acak pada Tabel:** Mengganti pemakaian `font-mono` tercampur di sel tabel dengan `IBM Plex Sans` + `font-variant-numeric: tabular-nums` agar kesatuan tipografi terjaga sementara kolom angka tetap lurus vertikal.

---

## 6. Token Tema Grafik Plotly (`PLOTLY_THEME`)

Seluruh 8 grafik Plotly (Kontribusi Fitur, Aktual vs Prediksi, Residual Plot, Histogram Residual, Komparasi Model, Koefisien Fitur Top 15, Harga per Kecamatan, Histogram Harga, dan Heatmap Korelasi) wajib mengambil dasar layout dari objek konfigurasi terpusat berikut agar seragam dan siap cetak/presentasi:

```javascript
const BP_PLOTLY_TOKENS = {
  colors: {
    primary: '#1B4D7E',          // Biru Cetak Biru (Rumah, bar utama, kontribusi positif, Test R²)
    primaryMuted: '#94B3D1',     // Biru Cetak Biru tint 45% (5-Fold CV R², batang pembanding)
    secondary: '#8F6014',        // Kuningan Patok (Tanah Kavling, garis MAPE)
    negative: '#B42334',         // Merah Galat (kontribusi/koefisien negatif, garis ideal y=x & zero-error)
    ink: '#15202B',              // Andesit Cekungan (judul sumbu, teks hover, label data)
    inkMuted: '#52606D',         // Abu Skala (angka tick sumbu, legenda)
    grid: '#E6ECF1',             // Garis bantu halus 1px
    zeroLine: '#8FA0B0',         // Garis sumbu 0 netral
    surface: '#FFFFFF',
  },
  // Skala sekuensial khusus Heatmap Korelasi (menggantikan 'Teal' bawaan)
  heatmapColorscale: [
    [0.0, '#F3F5F7'],
    [0.35, '#C9DBEC'],
    [0.7, '#5B8CBE'],
    [1.0, '#1B4D7E'],
  ],
  baseLayout: {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: {
      family: '"IBM Plex Sans", system-ui, sans-serif',
      size: 12,
      color: '#15202B',
    },
    hoverlabel: {
      bgcolor: '#15202B',
      bordercolor: '#15202B',
      font: {
        family: '"IBM Plex Sans", system-ui, sans-serif',
        size: 12,
        color: '#FFFFFF',
      },
    },
    xaxis: {
      gridcolor: '#E6ECF1',
      gridwidth: 1,
      zerolinecolor: '#8FA0B0',
      zerolinewidth: 1,
      tickfont: { size: 11, color: '#52606D' },
      titlefont: { size: 12, color: '#52606D' },
      automargin: true,
    },
    yaxis: {
      gridcolor: '#E6ECF1',
      gridwidth: 1,
      zerolinecolor: '#8FA0B0',
      zerolinewidth: 1,
      tickfont: { size: 11, color: '#52606D' },
      titlefont: { size: 12, color: '#52606D' },
      automargin: true,
    },
    legend: {
      orientation: 'h',
      y: 1.12,
      x: 0,
      xanchor: 'left',
      font: { size: 11, color: '#52606D' },
      bgcolor: 'rgba(0,0,0,0)',
    },
  },
  margins: {
    scatter: { l: 56, r: 20, t: 28, b: 48 },
    horizontalBar: { l: 168, r: 56, t: 12, b: 42 },
    verticalBar: { l: 50, r: 24, t: 24, b: 64 },
    dualAxis: { l: 50, r: 54, t: 30, b: 44 },
    heatmap: { l: 128, r: 20, t: 16, b: 76 },
  },
  config: {
    responsive: true,
    displayModeBar: false,
  },
};
```

### Aturan Penanda Grafik (Aksesibilitas Buta Warna)
- Jangan pernah hanya mengandalkan warna pada *scatter plot*: **Rumah** memakai `circle` (`#1B4D7E`, size `8`, opacity `0.85`), sedangkan **Tanah Kavling** memakai `triangle-up` (`#8F6014`, size `9`, opacity `0.90`).
- Garis referensi `y = x` dan `residual = 0` wajib memakai `dash: 'dash'` (`width: 1.75`, `#B42334`) agar terbedakan jelas dari titik observasi.
- Seluruh *bar chart* horizontal diberi `textposition: 'outside'` dan `cliponaxis: false` dengan margin kanan `56px` agar label nominal tidak terpotong.

---

## 7. Pedoman Copywriting UI Bahasa Indonesia (Active Voice & Jelas)

### Prinsip Penulisan Antarmuka
1. **Kalimat aktif & kata kerja spesifik:** Tombol menyatakan aksi yang terjadi saat diklik (`Hitung Estimasi Harga`, `Buat Ringkasan Analisis`, `Tampilkan Tabel Koefisien`).
2. **Bahasa pengguna, bukan jargon sistem:** Gunakan istilah yang dipahami penilai properti maupun dosen penguji tanpa mencampur istilah Inggris secara berlebihan (`Data uji` daripada `Test set` bila konteksnya label antarmuka, sambil mempertahankan istilah baku statistik seperti `R²`, `MAE`, `RMSE`, `MAPE`, `5-Fold CV`, dan nama algoritma regresi).
3. **Sentence case di seluruh UI:** Hanya huruf awal kalimat dan nama diri (`Bandung`, `Dago`, `SHM`, `HGB`, `RMSE`) yang kapital.
4. **Kosong dan galat sebagai arahan, bukan keluhan:** Tidak pernah menulis *"Maaf, terjadi kesalahan..."*. Langsung sebutkan apa yang gagal dan tindakan pemulihannya.
5. **Satu elemen teks, satu fungsi:** Hapus teks pengisi (*filler*) dan tanda baca dekoratif (`⚡`, `•`, `—`, `↗`).

### Tabel Perbandingan Copy (Sebelum vs Sesudah)

| Lokasi UI | Sebelum (`index.html` lama) | Sesudah (Spesifikasi Baru) | Alasan Revisi |
| :--- | :--- | :--- | :--- |
| **Subtitle Header** | `Sistem Prediksi Harga Tanah & Rumah Bandung • Pembelajaran Mesin Regresi` | `Valuasi Properti Bandung` | Ringkas, tanpa middle-dot, fokus pada guna aplikasi. |
| **Label Preset** | `⚡ Preset Simulasi Cepat (Presentasi):` | `Contoh cepat:` | Menghapus emoji & teks kurung yang tidak perlu. |
| **Label Form** | `TIPE PROPERTI`, `LUAS TANAH (M²)`, `ALGORITMA REGRESI AKTIF` | `Tipe properti`, `Luas tanah (m²)`, `Algoritma regresi` | *Sentence case*, lebih cepat dipindai. |
| **CTA Utama** | `Hitung Estimasi Harga` | `Hitung Estimasi Harga` | Sudah aktif dan lugas; dipertahankan dengan status memuat `Menghitung estimasi...`. |
| **Empty State Hasil** | `Klik "Hitung Estimasi Harga" untuk melihat hasil` | `Isi spesifikasi properti di kiri lalu pilih Hitung Estimasi Harga.` | Kalimat aktif dan memberi arah langkah jelas. |
| **Judul Panel `/explain-ai`** | *(baru)* | `Ringkasan analisis harga` | Deskriptif, tidak menjual jargon "AI Insights". |
| **Error `/explain-ai`** | *(baru)* | `Ringkasan analisis otomatis belum tersedia. Gunakan grafik kontribusi fitur di bawah untuk melihat faktor pendorong harga.` | Tanpa permintaan maaf, memberi jalur alternatif segera. |
| **Error Koneksi API** | `Gagal terhubung ke API Backend BumiPrice` | `Server BumiPrice tidak dapat dijangkau. Jalankan backend FastAPI di port 8000 lalu muat ulang halaman.` | Menjelaskan masalah sekaligus solusi konkret. |
| **Judul Tab 2** | `Evaluasi & Validasi Model Regresi — Terbaik: Polynomial...` | `Evaluasi dan validasi model` *(model terbaik tampil di baris tabel & switcher)* | Menghilangkan em-dash fragment dan warna berbeda pada satu kata judul. |
| **Tautan Artefak PNG** | `Actual vs Predicted (PNG)` + `Buka ↗` | `Aktual vs prediksi (PNG)` | Bersih tanpa panah tempelan `↗`. |
| **Footer** | `BumiPrice — Tugas Besar Kecerdasan Buatan (Pengenalan Pola • Regresi)` | `BumiPrice` (kiri) / `Tugas Besar Pengenalan Pola, Regresi Properti Bandung` (kanan) | Menghapus middle-dot dan em-dash template chrome. |

---

## 8. Checklist Kualitas Implementasi (Quality Floor)
Sebelum implementasi `frontend/index.html` dinyatakan selesai, verifikasi setiap butir berikut:
- [ ] Seluruh warna mengambil tepat dari 5 token inti + 2 token semantik data di Bagian 2; nol gradient wash pada hero maupun kartu KPI.
- [ ] Kedua font (`Bricolage Grotesque` & `IBM Plex Sans`) dimuat dan `tabular-nums` aktif pada semua angka harga, tabel metrik, dan sumbu angka.
- [ ] Tidak ada `uppercase tracking-wider` pada label input atau judul KPI; tidak ada middle-dot `•` atau panah `↗` di UI chrome.
- [ ] Pita Skala Valuasi (*Horizontal Valuation Ruler*) tampil proporsional di Lembar Taksiran dan aman untuk kasus ekstrem (mis. harga jauh di atas/bawah rata-rata kecamatan dengan *clamping* posisi 5%–95%).
- [ ] Panel `/explain-ai` menangani 4 state (`idle`, `loading`, `loaded`, `error/fallback`) tanpa memblokir hasil `/predict`.
- [ ] Fokus keyboard terlihat jelas (`outline: 2px solid #1B4D7E; outline-offset: 2px`) pada semua tombol, tab, input, dan baris tabel interaktif.
- [ ] Seluruh 8 grafik Plotly menggunakan `BP_PLOTLY_TOKENS` dan melakukan `Plotly.Plots.resize` dengan bersih saat berpindah tab maupun pada viewport mobile (`375px`).
