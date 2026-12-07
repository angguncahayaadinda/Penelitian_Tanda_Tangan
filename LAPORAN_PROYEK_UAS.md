# LAPORAN PROYEK MATA KULIAH

---

## Cover & Metadata Mandiri

| Metadata | Keterangan |
| :--- | :--- |
| **Judul Proyek** | Klasifikasi Pemilik Tanda Tangan Berbasis Citra Menggunakan Histogram of Oriented Gradients (HOG), Principal Component Analysis (PCA), dan Gaussian Naive Bayes Classifier (NBC) |
| **Nama Mahasiswa** | `[Isi Nama Mahasiswa]` |
| **NIM** | `[Isi NIM]` |
| **Kelas** | `[Isi Kelas]` |
| **Dosen Pengampu** | `[Isi Nama Dosen Pengampu]` |
| **Tanggal** | 5 Desember 2026 |

---

## Abstrak / Ringkasan Eksekutif

Verifikasi dan klasifikasi pemilik tanda tangan merupakan permasalahan penting dalam pengolahan citra digital dan biometrik karena tanda tangan sering digunakan sebagai bukti autentikasi dokumen resmi. Tantangan utama pada citra tanda tangan adalah tingginya dimensi fitur visual serta variasi tipis pada goresan tiap individu. Proyek ini membangun sistem klasifikasi pemilik tanda tangan berbasis citra menggunakan kombinasi ekstraksi fitur **Histogram of Oriented Gradients (HOG)**, reduksi dimensi **Principal Component Analysis (PCA)**, dan algoritma klasifikasi **Gaussian Naive Bayes Classifier (NBC)**.

Dataset terdiri dari **175 citra tanda tangan** dari **5 kelas pemilik** (`anggun`, `aqsya`, `jaki`, `lisa`, dan `mutia`), masing-masing 35 citra. Seluruh citra melalui tahap pra-pemrosesan berupa konversi ke *grayscale* dan perubahan ukuran menjadi `128 × 128` piksel. Ekstraksi fitur HOG dengan `9` *orientation bins*, ukuran *cell* `8 × 8` piksel, ukuran *block* `2 × 2` *cell*, dan normalisasi `L2-Hys` menghasilkan `8.100` fitur per citra. Selanjutnya, dataset dibagi secara *stratified* menjadi 80% data latih (140 citra) dan 20% data uji (35 citra). PCA diterapkan hanya pada data latih dengan target variansi kumulatif minimal `95%`, sehingga dimensi fitur tereduksi menjadi `117` komponen utama (`95,0848%` variansi). Hasil evaluasi pada 35 data uji menunjukkan model **HOG + PCA + NBC** memperoleh **Accuracy 100,00%**, **Precision macro 100,00%**, **Recall macro 100,00%**, dan **F1-Score macro 100,00%**.

---

## Bab 1: Pendahuluan

### 1.1 Latar Belakang
Tanda tangan merupakan salah satu bentuk biometrik perilaku yang paling luas digunakan dalam pengesahan dokumen administratif, perbankan, akademik, dan hukum. Dalam praktiknya, pemeriksaan keaslian atau kepemilikan tanda tangan secara manual oleh mata manusia bersifat subjektif, lambat, dan rentan terhadap kesalahan ketika jumlah dokumen meningkat. Oleh karena itu, diperlukan sistem klasifikasi otomatis berbasis pengolahan citra digital dan *machine learning* yang mampu mengenali pola goresan tanda tangan secara objektif dan konsisten.

Pengolahan citra tanda tangan memiliki tantangan tersendiri dibandingkan citra objek umum. Informasi utama pada tanda tangan tidak terletak pada warna, melainkan pada arah garis, lengkungan, sudut tarikan pena, dan kerapatan tepi (*edge*). Teknik **Histogram of Oriented Gradients (HOG)** sangat sesuai untuk domain ini karena mampu merepresentasikan distribusi orientasi gradien lokal secara terstruktur. Namun, ekstraksi HOG pada citra beresolusi `128 × 128` menghasilkan dimensi fitur yang sangat besar (`8.100` fitur), sementara jumlah sampel latih relatif terbatas. Dimensi yang terlalu tinggi berisiko menimbulkan *noise* serta menurunkan kinerja klasifikasi probabilistik seperti **Gaussian Naive Bayes Classifier (NBC)**. Untuk mengatasi hal tersebut, **Principal Component Analysis (PCA)** digunakan untuk mereduksi dimensi fitur HOG menjadi komponen utama yang paling informatif sebelum diklasifikasikan oleh Gaussian NBC.

### 1.2 Rumusan Masalah
1. Bagaimana melakukan pra-pemrosesan citra tanda tangan agar memiliki format dan ukuran yang seragam sebelum ekstraksi fitur?
2. Bagaimana mengekstrak karakteristik pola goresan tanda tangan menggunakan metode **HOG** serta mereduksi dimensinya secara efektif menggunakan **PCA**?
3. Bagaimana performa metode **HOG + PCA + Gaussian NBC** dalam mengklasifikasikan pemilik tanda tangan pada data uji menggunakan skema pembagian data *holdout* 80:20?

### 1.3 Tujuan Proyek
1. Membangun alur pra-pemrosesan citra tanda tangan menjadi format *grayscale* berukuran `128 × 128` piksel secara otomatis dan tervalidasi.
2. Menerapkan ekstraksi fitur **HOG** (`8.100` fitur) dan reduksi dimensi **PCA** (mempertahankan variansi $\ge 95\%$) tanpa kebocoran data (*data leakage*).
3. Melatih serta mengevaluasi model **Gaussian Naive Bayes Classifier (NBC)** pada data uji menggunakan metrik *Confusion Matrix*, *Accuracy*, *Precision*, *Recall*, *F1-Score*, dan *Macro Average*.

---

## Bab 2: Dataset dan Pra-pemrosesan Data

### 2.1 Sumber & Karakteristik Data
Dataset yang digunakan adalah kumpulan citra tanda tangan pribadi (*self-collected*) yang tersimpan pada direktori `dataset_ttd/` dalam format gambar standar (`.jpg`, `.jpeg`, `.png`, `.bmp`, `.tif`, `.tiff`). Total dataset berjumlah **175 citra** yang terbagi secara seimbang ke dalam **5 kelas pemilik**, masing-masing **35 citra**.

Untuk keperluan evaluasi yang objektif, dataset dibagi menggunakan skema *stratified train-test split* dengan rasio **80% data latih** (`140` citra) dan **20% data uji** (`35` citra). Hasil verifikasi menunjukkan **0 file duplikat** (berdasarkan hash SHA-256) dan **0 tumpang tindih** antara data latih dan data uji.

**Tabel 2.1 Ringkasan Dataset dan Pembagian Train/Test (80:20)**

| No | Kelas Pemilik | Jumlah Total Sampel | Data Latih (80%) | Data Uji (20%) | Format Hasil Pra-pemrosesan |
| :---: | :--- | :---: | :---: | :---: | :--- |
| 1 | `anggun` | 35 | 28 | 7 | Grayscale 8-bit, `128 × 128` (`.png`) |
| 2 | `aqsya` | 35 | 28 | 7 | Grayscale 8-bit, `128 × 128` (`.png`) |
| 3 | `jaki` | 35 | 28 | 7 | Grayscale 8-bit, `128 × 128` (`.png`) |
| 4 | `lisa` | 35 | 28 | 7 | Grayscale 8-bit, `128 × 128` (`.png`) |
| 5 | `mutia` | 35 | 28 | 7 | Grayscale 8-bit, `128 × 128` (`.png`) |
| **Total** | **5 Kelas** | **175** | **140** | **35** | **100% Valid (`128 × 128`, Mode `"L"`)** |

### 2.2 Pra-pemrosesan Data
Tahap pra-pemrosesan diimplementasikan pada `preprocessing.py` dengan langkah-langkah sebagai berikut:
1. **Konversi Grayscale (`mode = "L"`)**: Mengubah citra RGB/warna menjadi citra keabuan 1 kanal (`0–255`) karena klasifikasi tanda tangan berfokus pada intensitas dan struktur goresan, bukan informasi warna.
2. **Normalisasi Ukuran (`128 × 128` piksel)**: Mengubah dimensi seluruh citra secara seragam ke ukuran `128 × 128` piksel menggunakan metode interpolasi **`Image.Resampling.LANCZOS`** agar jumlah fitur HOG yang dihasilkan konsisten untuk setiap gambar.
3. **Standardisasi Format & Validasi**: Seluruh citra hasil disimpan ke `dataset_preprocessing_128/<pemilik>/*.png` dan divalidasi ulang untuk memastikan semua gambar berstatus `mode == "L"` dan `size == (128, 128)`.
4. **Class Balancing & Augmentasi**: Setiap kelas sudah memiliki jumlah sampel yang seimbang secara alami (`35` gambar per kelas; `28` latih dan `7` uji per kelas dengan parameter `stratify=y`), sehingga tidak diperlukan teknik *oversampling/undersampling* maupun augmentasi sintetis. Pada tahap ini juga tidak dilakukan pembersihan *noise* atau *thresholding* tambahan karena ekstraksi HOG sudah dilengkapi normalisasi kontras lokal per *block* (`L2-Hys`).

---

## Bab 3: Ekstraksi Fitur dan Metodologi

### 3.1 Ekstraksi Fitur (HOG) dan Reduksi Dimensi (PCA)

#### A. Histogram of Oriented Gradients (HOG)
Ekstraksi fitur dijalankan oleh `ekstraksi_hog.py` pada citra `128 × 128` menggunakan pustaka `scikit-image` (`skimage.feature.hog`) dengan tahapan matematis sebagai berikut:
1. **Perhitungan Gradien ($G_x$ dan $G_y$)**: Menghitung perubahan intensitas horizontal dan vertikal pada tiap piksel:
   $$G_x(y, x) = I(y, x+1) - I(y, x-1), \qquad G_y(y, x) = I(y+1, x) - I(y-1, x)$$
2. **Magnitude dan Orientation**:
   $$M(y, x) = \sqrt{G_x(y, x)^2 + G_y(y, x)^2}, \qquad \theta(y, x) = \left(\frac{180^\circ}{\pi} \operatorname{atan2}(G_y, G_x)\right) \bmod 180^\circ$$
3. **Pembagian Cell & Histogram Orientasi**: Citra `128 × 128` dibagi menjadi *cell* berukuran `8 × 8` piksel sehingga terbentuk $16 \times 16 = 256$ *cell*. Pada setiap *cell*, magnitudo gradien diakumulasikan ke dalam **9 orientation bins** (`0°–20°`, `20°–40°`, ..., `160°–180°`).
4. **Pembentukan Block & Normalisasi `L2-Hys`**: *Cell* dikelompokkan menjadi *block* berukuran `2 × 2` *cell* dengan pergeseran 1 *cell* (*overlapping*), menghasilkan $(16 - 2 + 1) \times (16 - 2 + 1) = 15 \times 15 = 225$ *block*. Setiap vektor *block* (berukuran $2 \times 2 \times 9 = 36$) dinormalisasi menggunakan metode **L2-Hys** (normalisasi L2, pembatasan nilai maksimum `0,2`, lalu re-normalisasi L2) untuk mengurangi pengaruh variasi pencahayaan.
5. **Pembentukan Vektor Fitur**: Seluruh vektor *block* digabungkan menjadi 1 vektor berdimensi:
   $$\text{Total Fitur} = 225 \text{ block} \times 4 \text{ cell/block} \times 9 \text{ bin} = 8.100 \text{ fitur}$$

Rincian langkah 1–9 pada sampel citra pertama (`anggun/data_anggun_1.png`) juga diekspor ke `hasil_ekstraksi_128/perhitungan_hog_detail.xlsx` untuk pembuktian perhitungan manual.

#### B. Principal Component Analysis (PCA)
Reduksi dimensi dijalankan oleh `pca_nbc.py` **hanya pada 140 data latih** agar tidak terjadi *data leakage*:
1. **Mean & Centering**: Menghitung rata-rata $\mu_j$ tiap fitur latih dan memusatkan data ($X_{\text{centered}} = X_{\text{train}} - \mu_{\text{train}}$).
2. **Matriks Kovarians Dual**: Karena jumlah fitur ($8.100$) jauh lebih besar daripada jumlah sampel latih ($140$), dihitung kovarians dual berukuran $140 \times 140$:
   $$C_{\text{dual}} = \frac{1}{n_{\text{train}} - 1} X_{\text{centered}} X_{\text{centered}}^T$$
3. **Eigenvalue, Eigenvector & Pemilihan Komponen (Target 95%)**: Dari 140 komponen potensial, dipilih $K$ komponen utama dengan nilai eigen terbesar yang menghasilkan variansi kumulatif $\ge 95\%$. Hasil perhitungan memilih **$K = 117$ komponen utama** dengan total *explained variance* sebesar **95,0848%**.
4. **Proyeksi Fitur (`8.100` → `117`)**: Eigenvector dual diubah ke ruang fitur $W$ ($117 \times 8.100$), lalu data latih (`140 × 117`) dan data uji (`35 × 117`) diproyeksikan dengan persamaan:
   $$PC_{i, k} = \sum_{j=1}^{8100} (X_{i, j} - \mu_j) \cdot W_{k, j}$$
   Proses ini juga dituangkan secara langsung menggunakan rumus aktif Excel `=SUMPRODUCT(...)` di dalam file `hasil_perhitungan_pca_nbc/hasil_perhitungan_pca_nbc.xlsx` (sheet `Rumus Reduksi PCA`, `Data PCA Latih`, dan `Data PCA Uji`).

### 3.2 Pemilihan & Tuning Algoritma
Algoritma klasifikasi yang dipilih adalah **Gaussian Naive Bayes Classifier (`GaussianNB`)** dari pustaka `scikit-learn`. Pemilihan ini didasarkan pada kecocokan fitur kontinu hasil proyeksi PCA (yang komponen utamanya tidak saling berkorelasi secara linear sehingga sesuai dengan asumsi independensi Naive Bayes) serta kebutuhan transparansi perhitungan probabilitas untuk laporan penelitian.

**Tabel 3.1 Parameter Model & Konfigurasi Pipeline**

| Komponen | Parameter / Hyperparameter | Nilai |
| :--- | :--- | :--- |
| **HOG** | `orientations` | `9` |
| **HOG** | `pixels_per_cell` | `(8, 8)` |
| **HOG** | `cells_per_block` | `(2, 2)` |
| **HOG** | `block_norm` | `"L2-Hys"` |
| **PCA** | `VARIANSI_DIPERTAHANKAN` | `0.95` (menghasilkan `117` komponen) |
| **GaussianNB** | `priors` | `None` (dihitung dari proporsi kelas: `0,2` per kelas) |
| **GaussianNB** | `var_smoothing` | `1e-9` (*default* `scikit-learn`) |

Gaussian NBC menghitung probabilitas posterior tiap kelas $C_k$ untuk data uji $x$ berdasarkan aturan Bayes:
$$P(C_k \mid x) \propto P(C_k) \prod_{j=1}^{117} \frac{1}{\sqrt{2\pi\sigma_{k,j}^2}} \exp\left(-\frac{(x_j - \mu_{k,j})^2}{2\sigma_{k,j}^2}\right)$$
Nilai $\mu_{k,j}$ (mean per kelas), $\sigma_{k,j}^2$ (varians per kelas), `log_likelihood`, dan `posterior_probability` seluruh data uji diekspor lengkap ke `hasil_perhitungan_pca_nbc.xlsx`.

### 3.3 Skema Evaluasi
Evaluasi model dilakukan menggunakan dua skema pengujian yang saling melengkapi:
1. **Holdout Train/Test Split 80:20** melalui `pembagian_data.py` (`test_size=0.20`, `random_state=42`, `stratify=y`), di mana **140 data latih** digunakan untuk *fitting* PCA dan pelatihan `GaussianNB`, lalu **35 data uji** (7 gambar per kelas, terpisah 100% dari data latih) diuji melalui `evaluasi.py`.
2. **Stratified 5-Fold Cross-Validation** melalui `evaluasi_pca_nbc.py` (`n_splits=5`, `shuffle=True`, `random_state=42`) pada seluruh **175 gambar** untuk memvalidasi kestabilan model pada lima partisi data uji yang berbeda. Di tiap fold, PCA (`n_components=0.95`) dan `GaussianNB` hanya di-fit pada 140 data latih fold tersebut.

Metrik evaluasi yang dihitung meliputi **Confusion Matrix (5 × 5)**, **True Positive (TP)**, **False Positive (FP)**, **False Negative (FN)**, **True Negative (TN)**, **Accuracy**, **Precision**, **Recall**, **F1-Score** per kelas, **Macro Average**, serta **rata-rata & standar deviasi akurasi 5-Fold CV**.

---

## Bab 4: Hasil dan Pembahasan

### 4.1 Metrik Evaluasi
Hasil pengujian model **HOG + PCA + NBC** pada **35 data uji** ditunjukkan pada Tabel 4.1.

**Tabel 4.1 Performa Model HOG + PCA + NBC per Kelas dan Macro Average**

| Kelas | TP | FP | FN | TN | Support | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `anggun` | 7 | 0 | 0 | 28 | 7 | 1,0000 (100%) | 1,0000 (100%) | 1,0000 (100%) |
| `aqsya` | 7 | 0 | 0 | 28 | 7 | 1,0000 (100%) | 1,0000 (100%) | 1,0000 (100%) |
| `jaki` | 7 | 0 | 0 | 28 | 7 | 1,0000 (100%) | 1,0000 (100%) | 1,0000 (100%) |
| `lisa` | 7 | 0 | 0 | 28 | 7 | 1,0000 (100%) | 1,0000 (100%) | 1,0000 (100%) |
| `mutia` | 7 | 0 | 0 | 28 | 7 | 1,0000 (100%) | 1,0000 (100%) | 1,0000 (100%) |
| **Macro Average** | **35** | **0** | **0** | **140** | **35** | **1,0000 (100%)** | **1,0000 (100%)** | **1,0000 (100%)** |
| **Accuracy Keseluruhan** | **35 / 35** | — | — | — | **35** | **100,00%** | **100,00%** | **100,00%** |

Sebagai uji kestabilan tambahan, evaluasi **Stratified 5-Fold Cross-Validation** (`evaluasi_pca_nbc.py`) pada seluruh 175 citra ditunjukkan pada Tabel 4.2.

**Tabel 4.2 Hasil Evaluasi Stratified 5-Fold Cross-Validation (HOG + PCA + NBC)**

| Fold | Jumlah Data Latih | Jumlah Data Uji | Komponen PCA (≥ 95%) | Accuracy |
| :---: | :---: | :---: | :---: | :---: |
| Fold 1 | 140 | 35 | 117 | 100,00% |
| Fold 2 | 140 | 35 | 117 | 100,00% |
| Fold 3 | 140 | 35 | 117 | 100,00% |
| Fold 4 | 140 | 35 | 117 | 100,00% |
| Fold 5 | 140 | 35 | 117 | 100,00% |
| **Rata-rata ± SD** | **140** | **35** | **117,0** | **100,00% ± 0,00%** |

### 4.2 Analisis Performa & Confusion Matrix
Confusion matrix berukuran `5 × 5` pada Tabel 4.3 memperlihatkan distribusi prediksi terhadap label aktual untuk seluruh 35 data uji.

**Tabel 4.3 Confusion Matrix Model HOG + PCA + NBC (35 Data Uji)**

| Aktual \ Prediksi | `anggun` | `aqsya` | `jaki` | `lisa` | `mutia` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`anggun`** | **7** | 0 | 0 | 0 | 0 |
| **`aqsya`** | 0 | **7** | 0 | 0 | 0 |
| **`jaki`** | 0 | 0 | **7** | 0 | 0 |
| **`lisa`** | 0 | 0 | 0 | **7** | 0 |
| **`mutia`** | 0 | 0 | 0 | 0 | **7** |

**Pembahasan:**
- **Kasus Berhasil**: Seluruh **35 data uji** berhasil diklasifikasikan dengan benar pada diagonal utama confusion matrix (`TP = 7` untuk setiap kelas, `FP = 0`, `FN = 0`, `TN = 28`). Hal ini menunjukkan bahwa pola arah gradien HOG yang diringkas oleh 117 komponen PCA mampu menangkap ciri khas bentuk tanda tangan masing-masing dari kelima pemilik secara sangat baik.
- **Kasus Misklasifikasi**: Pada pengujian *holdout* 80:20 ini, **tidak ditemukan kasus misklasifikasi** (`0` kesalahan). Meskipun demikian, pada skenario pengujian citra baru di luar dataset melalui `uji_tanda_tangan_baru.py`, akurasi tetap bergantung pada konsistensi pemotongan (*cropping*) area tanda tangan dan kebersihan latar belakang karena HOG sensitif terhadap pergeseran posisi, skala, serta bayangan.

### 4.3 Visualisasi Hasil
Berikut adalah visualisasi kurva variansi kumulatif PCA (`8.100` fitur menjadi `117` komponen) dan *heatmap* confusion matrix pada data uji:

![Kurva Variansi Kumulatif PCA](hasil_evaluasi/grafik_variansi_pca.png)

![Confusion Matrix HOG + PCA + NBC](hasil_evaluasi/grafik_confusion_matrix.png)

### 4.4 Penelusuran Asal Angka Perhitungan (Contoh Nyata dari Dataset)

Bagian ini menjelaskan asal-usul angka pada setiap tahap menggunakan nilai nyata dari file Excel hasil proyek (`perhitungan_hog_detail.xlsx`, `hasil_perhitungan_pca_nbc.xlsx`, dan `hasil_evaluasi.xlsx`):

1. **Asal Angka HOG (Sampel `anggun/data_anggun_1.png`, piksel `y=8, x=106`)**:
   - Nilai intensitas *grayscale* piksel tetangga: $I(8,107)=217$, $I(8,105)=204$, $I(9,106)=176$, $I(7,106)=203$.
   - Gradien: $G_x = 217 - 204 = 13$, $G_y = 176 - 203 = -27$.
   - Magnitude: $M = \sqrt{13^2 + (-27)^2} = \sqrt{898} \approx 29{,}9666$.
   - Orientation: $\theta = \operatorname{atan2}(-27, 13) \times \frac{180^\circ}{\pi} \bmod 180^\circ \approx 115{,}71^\circ$ (masuk ke **Bin 6**, rentang `100°–120°`).
   - Pada *cell* `(0,0)` (ukuran $8 \times 8 = 64$ piksel), jumlah magnitudo di Bin 1 (`0°–20°`) dibagi 64 menghasilkan `0,328125`.
   - Pada *block* `(0,0)` (gabungan 4 *cell*: `(0,0)`, `(0,1)`, `(1,0)`, `(1,1)`), diperoleh `L2_norm_awal = 1,833300`. Setelah dibagi norma awal (`0,328125 / 1,833300 = 0,178981`), dilakukan *clipping* maksimum `0,2`, lalu dibagi norma akhir `0,850762`, menghasilkan fitur final **`hog_1 = 0,178981 / 0,850762 = 0,210377`**.
   - Jumlah fitur `8.100` berasal dari `16 × 16 = 256` *cell* → `15 × 15 = 225` *block* → `225 × 4 × 9 = 8.100` fitur.

2. **Asal Angka PCA (140 Data Latih → 117 Komponen)**:
   - Pembagian 80:20 dari 175 gambar menghasilkan $20\% \times 175 = 35$ data uji (7 per kelas) dan $175 - 35 = 140$ data latih (28 per kelas).
   - Rata-rata fitur pertama (`hog_1`) dari 140 data latih adalah **`0,232413`**.
   - *Centering* sampel ke-1 (`data_anggun_1.png`) pada `hog_1`: `0,210377 - 0,232413 = -0,022037`.
   - Total jumlah seluruh 140 *eigenvalue* kovarians dual adalah **`91,723448`**.
   - Komponen ke-1 memiliki *eigenvalue* **`8,080505`**, sehingga rasio variansinya adalah $8{,}080505 / 91{,}723448 = 0{,}088096$ (**8,81%**).
   - Penjumlahan rasio variansi hingga komponen ke-116 baru mencapai **`94,8269%`** ($< 95\%$), dan tepat pada komponen ke-117 mencapai **`95,0848%`** ($\ge 95\%$). Oleh karena itu dipilih **117 komponen**.
   - Setiap nilai komponen PCA (contoh `PC_2 = 2,798382` pada sampel ke-1) diperoleh dari penjumlahan hasil kali 8.100 fitur *centered* dengan 8.100 bobot *eigenvector* (`=SUMPRODUCT(Centering!$D$2:$KYQ$2, 'Eigenvector PCA'!$B3:$KYO3)`).

3. **Asal Angka Gaussian NBC (Contoh Data Uji ke-1: `data_anggun_15.png`)**:
   - *Prior probability* tiap kelas: $28 / 140 = 0{,}2$, sehingga $\ln(\text{prior}) = \ln(0{,}2) = -1{,}609438$.
   - Dari distribusi Gaussian (mean dan varians 117 komponen PCA tiap kelas), `data_anggun_15.png` menghasilkan:
     - `anggun`: `log_likelihood = -84,5244` → `log_posterior = -1,6094 + (-84,5244) = -86,1338`
     - `aqsya`: `log_likelihood = -117,0200` → `log_posterior = -118,6295`
     - `lisa`: `log_likelihood = -120,4961` → `log_posterior = -122,1055`
     - `jaki`: `log_likelihood = -124,1936` → `log_posterior = -125,8031`
     - `mutia`: `log_likelihood = -125,5777` → `log_posterior = -127,1871`
   - Karena nilai `log_posterior` kelas `anggun` unggul lebih dari `32` poin ($\exp(-32{,}5) \approx 7{,}7 \times 10^{-15}$), setelah normalisasi probabilitas (*softmax*) diperoleh **`posterior_probability = 0,9999999999999858` (100,00%)** untuk `anggun`.

4. **Asal Angka Evaluasi Model**:
   - Dari Confusion Matrix `5 × 5` (35 data uji): tiap kelas memiliki `TP = 7`, `FP = 0`, `FN = 0`, dan `TN = 35 - (7 + 0 + 0) = 28`.
   - $\text{Precision} = \frac{7}{7+0} = 1{,}00$, $\text{Recall} = \frac{7}{7+0} = 1{,}00$, $\text{F1-Score} = \frac{2 \times 1 \times 1}{1+1} = 1{,}00$.
   - $\text{Macro Average} = \frac{1+1+1+1+1}{5} = 1{,}00$ (**100,00%**) dan $\text{Accuracy} = \frac{7+7+7+7+7}{35} = \frac{35}{35} = 100{,}00\%$.
   - Pada *5-Fold Cross-Validation*, tiap fold menguji $175 / 5 = 35$ gambar dengan $140$ gambar latih. Karena kelima fold tepat `35/35` (`100,00%`), maka rata-rata = $(100+100+100+100+100)/5 = 100{,}00\%$ dengan standar deviasi `0,00%`.

---

## Bab 5: Kesimpulan dan Saran

### 5.1 Kesimpulan
1. Sistem klasifikasi pemilik tanda tangan berbasis citra menggunakan **HOG + PCA + Gaussian NBC** berhasil dibangun secara terstruktur dari tahap pra-pemrosesan (`128 × 128` *grayscale*), ekstraksi `8.100` fitur HOG, pembagian data *stratified* 80:20, reduksi dimensi PCA, hingga klasifikasi dan evaluasi.
2. Penerapan PCA pada `140` data latih berhasil mereduksi dimensi fitur secara signifikan dari **`8.100` fitur menjadi `117` komponen utama** dengan tetap mempertahankan **95,0848%** variansi data, tanpa kebocoran data uji.
3. Evaluasi pada `35` data uji holdout 80:20 menunjukkan performa sempurna dengan **Accuracy 100,00%**, **Precision macro 100,00%**, **Recall macro 100,00%**, dan **F1-Score macro 100,00%** (`TP = 7` dan `FP = FN = 0` di seluruh 5 kelas), serta diperkuat oleh hasil **Stratified 5-Fold Cross-Validation** dengan rata-rata **Accuracy 100,00% (SD 0,00%)**.

### 5.2 Saran Pengembangan
1. Menambahkan tahap **deteksi & pemotongan otomatis (*auto-crop* ROI)** serta **adaptive thresholding** pada pra-pemrosesan agar model lebih tahan terhadap foto tanda tangan dengan latar belakang berbayang, kertas bergaris, atau posisi yang bergeser.
2. Memperluas jumlah pemilik tanda tangan serta menguji dengan data tanda tangan yang diambil pada sesi/waktu berbeda maupun tanda tangan tiruan (*forged signatures*) untuk menguji ketahanan sistem lebih lanjut.

---

## Daftar Pustaka

[1] N. Dalal and B. Triggs, "Histograms of oriented gradients for human detection," in *Proc. IEEE Computer Society Conference on Computer Vision and Pattern Recognition (CVPR)*, San Diego, CA, USA, 2005, pp. 886–893.

[2] I. T. Jolliffe, *Principal Component Analysis*, 2nd ed. New York, NY, USA: Springer, 2002.

[3] C. M. Bishop, *Pattern Recognition and Machine Learning*. New York, NY, USA: Springer, 2006.

[4] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[5] S. van der Walt *et al.*, "scikit-image: Image processing in Python," *PeerJ*, vol. 2, e453, Jun. 2014.

---

## Lampiran (Bukti Pengerjaan Mandiri)

- **Link Repositori (GitHub / Google Colab)**: `[Isi Link Repositori GitHub atau Google Colab]`

### Bukti Eksekusi Program (*Execution Log*)

#### 1. `python preprocessing.py`
```text
Memproses pemilik: anggun
Jumlah file ditemukan: 35
...
Memproses pemilik: mutia
Jumlah file ditemukan: 35

=== HASIL PREPROCESSING ===
Total berhasil: 175
Total gagal: 0
Folder hasil: C:\vscode\Penelitian_Tanda_Tangan\dataset_preprocessing_128

=== VALIDASI UKURAN ===
anggun: 35 dari 35 gambar valid
aqsya: 35 dari 35 gambar valid
jaki: 35 dari 35 gambar valid
lisa: 35 dari 35 gambar valid
mutia: 35 dari 35 gambar valid
```

#### 2. `python ekstraksi_hog.py`
```text
======================================
       HASIL EKSTRAKSI HOG
======================================
Gambar berhasil       : 175
Gambar gagal          : 0
Visualisasi tersimpan : 175
Total fitur HOG       : 8100
Jumlah sheet          : 1
Nama sheet            : Hasil Ekstraksi HOG
Jumlah kolom          : 8102

File Excel:
C:\vscode\Penelitian_Tanda_Tangan\hasil_ekstraksi_128\hasil_ekstraksi_hog_128.xlsx

File Detail Langkah HOG (sampel):
C:\vscode\Penelitian_Tanda_Tangan\hasil_ekstraksi_128\perhitungan_hog_detail.xlsx

Ekstraksi HOG selesai!
```

#### 3. `python pembagian_data.py`
```text
PEMBAGIAN DATA SELESAI
Total gambar : 175
Data latih   : 140
Data uji     : 35
Pembagian per pemilik:
bagian   data_latih  data_uji  total
pemilik
anggun           28         7     35
aqsya            28         7     35
jaki             28         7     35
lisa             28         7     35
mutia            28         7     35
TOTAL           140        35    175
```

#### 4. `python pca_nbc.py`
```text
PROSES PCA DAN GAUSSIAN NAIVE BAYES SELESAI
Data latih: 140 | Data uji: 35
Fitur awal: 8100 | Komponen PCA: 117
Variansi dipertahankan: 95.0848%
Akurasi HOG + PCA + NBC: 100.00%
Excel perhitungan: C:\vscode\Penelitian_Tanda_Tangan\hasil_perhitungan_pca_nbc\hasil_perhitungan_pca_nbc.xlsx
```

#### 5. `python evaluasi.py`
```text
HASIL EVALUASI DATA UJI (HOG + PCA + NBC)
Accuracy: 100.00%
Precision_macro: 100.00%
Recall_macro: 100.00%
F1_macro: 100.00%
Confusion matrix:
               Prediksi_anggun  Prediksi_aqsya  Prediksi_jaki  Prediksi_lisa  Prediksi_mutia
Aktual_anggun                7               0              0              0               0
Aktual_aqsya                 0               7              0              0               0
Aktual_jaki                  0               0              7              0               0
Aktual_lisa                  0               0              0              7               0
Aktual_mutia                 0               0              0              0               7
Rincian TP, FP, FN, TN per kelas:
        Kelas  TP  FP  FN    TN  Support  Precision  Recall  F1_Score
       anggun   7 0.0 0.0  28.0        7        1.0     1.0       1.0
        aqsya   7 0.0 0.0  28.0        7        1.0     1.0       1.0
         jaki   7 0.0 0.0  28.0        7        1.0     1.0       1.0
         lisa   7 0.0 0.0  28.0        7        1.0     1.0       1.0
        mutia   7 0.0 0.0  28.0        7        1.0     1.0       1.0
Macro Average  35 0.0 0.0 140.0       35        1.0     1.0       1.0
     Accuracy  35 NaN NaN   NaN       35        1.0     1.0       1.0

File evaluasi tersimpan: C:\vscode\Penelitian_Tanda_Tangan\hasil_evaluasi\hasil_evaluasi.xlsx
```

#### 6. `python evaluasi_pca_nbc.py` (Stratified 5-Fold Cross-Validation)
```text
=======================================================
EVALUASI STRATIFIED 5-FOLD CV - HOG + PCA + NBC
=======================================================
Fold 1 -> HOG + PCA + NBC: 100.00% | Komponen PCA: 117
Fold 2 -> HOG + PCA + NBC: 100.00% | Komponen PCA: 117
Fold 3 -> HOG + PCA + NBC: 100.00% | Komponen PCA: 117
Fold 4 -> HOG + PCA + NBC: 100.00% | Komponen PCA: 117
Fold 5 -> HOG + PCA + NBC: 100.00% | Komponen PCA: 117

HOG + PCA + NBC       : 100.00% (SD 0.00%)
Fitur HOG awal        : 8100
Rata-rata komponen PCA: 117.0
Hasil detail disimpan di: C:\vscode\Penelitian_Tanda_Tangan\hasil_evaluasi\hasil_cv_hog_pca_nbc.csv
```
