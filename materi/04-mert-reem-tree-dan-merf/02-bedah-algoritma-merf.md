# Modul 4.2: Bedah Algoritma MERF (Step 0 sampai Step 3)

## Respon Terkoreksi, Prediksi *Out-of-Bag*, BLUP, Komponen Ragam, dan Kriteria GLL

**Sumber utama:** `hajjem-2014` (*Mixed-effects random forest for clustered data*, Journal of Statistical Computation and Simulation 84(6), 1313–1328), Bagian 2 sampai Bagian 3, hlm. PDF 3 sampai 5 (hlm. artikel 1314 sampai 1316), serta Bagian 5, hlm. PDF 15 sampai 16 (hlm. artikel 1326 sampai 1327).

---

### 1. Definisi Formal Model MERF dan Asumsi Distribusi

Pada Subtopik 4.1 telah ditunjukkan bahwa *Mixed Effects Regression Tree* (MERT) dan RE-EM *Tree* masih bertumpu pada satu pohon regresi tunggal yang memiliki ragam estimasi tinggi dan rawan berosilasi antar iterasi. Untuk mengatasi keterbatasan tersebut, `hajjem-2014` mengusulkan *Mixed-Effects Random Forest* (MERF) dengan mengganti pohon tunggal di dalam kerangka *Expectation-Maximization* (EM) MERT menjadi ansambel pohon regresi tak terpangkas (*unpruned regression trees*), yaitu *Random Forest* (RF) (`hajjem-2014`, Bagian 2, hlm. PDF 3).

Secara formal, model MERF untuk $n$ klaster didefinisikan sebagai (`hajjem-2014`, Bagian 2, Persamaan (1), hlm. PDF 3):

$$
\mathbf{y}_i = f(\mathbf{X}_i) + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i, \qquad \mathbf{b}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{D}), \qquad \boldsymbol{\epsilon}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_i), \qquad i = 1, \dots, n
$$

dengan arti simbol dan dimensi:
- $\mathbf{y}_i = [y_{i1}, \dots, y_{in_i}]^\top \in \mathbb{R}^{n_i \times 1}$: vektor variabel respon untuk $n_i$ amatan di klaster ke-$i$, dengan total amatan $N = \sum_{i=1}^{n} n_i$.
- $\mathbf{X}_i = [\mathbf{x}_{i1}, \dots, \mathbf{x}_{in_i}]^\top \in \mathbb{R}^{n_i \times p}$: matriks variabel penjelas *fixed effects*.
- $f(\mathbf{X}_i) = [f(\mathbf{x}_{i1}), \dots, f(\mathbf{x}_{in_i})]^\top \in \mathbb{R}^{n_i \times 1}$: vektor nilai fungsi *fixed effects* tak diketahui yang diestimasi dengan RF standar.
- $\mathbf{Z}_i = [\mathbf{z}_{i1}, \dots, \mathbf{z}_{in_i}]^\top \in \mathbb{R}^{n_i \times q}$: matriks desain *random effects* yang diasumsikan masuk secara linear melalui $\mathbf{Z}_i \mathbf{b}_i$.
- $\mathbf{b}_i = (b_{i1}, \dots, b_{iq})^\top \in \mathbb{R}^{q \times 1}$: vektor *random effects* spesifik klaster ke-$i$ dengan matriks kovarians $\mathbf{D} \in \mathbb{R}^{q \times q}$.
- $\boldsymbol{\epsilon}_i = [\epsilon_{i1}, \dots, \epsilon_{in_i}]^\top \in \mathbb{R}^{n_i \times 1}$: vektor galat tingkat amatan dengan matriks kovarians $\mathbf{R}_i \in \mathbb{R}^{n_i \times n_i}$.

Asumsi dasar MERF (`hajjem-2014`, Bagian 2, hlm. PDF 3):
1. $\mathbf{b}_i$ dan $\boldsymbol{\epsilon}_i$ saling independen dan menyebar normal multivariat.
2. Amatan antar klaster saling independen, sehingga matriks kovarians marginal vektor respon gabungan $\mathbf{y} = [\mathbf{y}_1^\top, \dots, \mathbf{y}_n^\top]^\top \in \mathbb{R}^{N \times 1}$ berbentuk blok diagonal:
   $$
   \mathbf{V} = \operatorname{Cov}(\mathbf{y}) = \operatorname{diag}(\mathbf{V}_1, \dots, \mathbf{V}_n) \in \mathbb{R}^{N \times N}, \qquad \mathbf{V}_i = \operatorname{Cov}(\mathbf{y}_i) = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \mathbf{R}_i \in \mathbb{R}^{n_i \times n_i}
   $$
3. Korelasi antar amatan dalam satu klaster sepenuhnya timbul dari keragaman antar klaster (*between-cluster variation*), sehingga $\mathbf{R}_i$ bersifat diagonal homogen:
   $$
   \mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}, \qquad i = 1, \dots, n
   $$

---

### 2. Mengapa *Observation Bootstrap* dan Prediksi OOB Keduanya Krusial

Dua keputusan desain paling penting yang membedakan MERF dari MERT sekaligus dari RF standar adalah **mekanisme *bootstrap*** pada Step 1(ii) dan **prediksi *Out-of-Bag* (OOB)** pada Step 1(iii).

#### 2.1. Justifikasi *Observation Bootstrap* pada Step 1(ii)

Pada RF standar untuk data berkelompok, pengambilan sampel *bootstrap* tingkat individu (*observation bootstrap*) berisiko mengabaikan korelasi dalam klaster. Namun pada MERF, `hajjem-2014` (Bagian 5, hlm. PDF 15) menegaskan bahwa di bawah asumsi $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}$, seluruh korelasi intraklaster telah dijelaskan oleh $\mathbf{Z}_i \mathbf{b}_i$. Begitu komponen acak dikurangkan untuk membentuk respon terkoreksi:

$$
\mathbf{y}_{i(r)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r-1)}
$$

maka elemen-elemen $y_{ij(r)}^*$ menjadi saling independen secara kondisional. Kondisi inilah yang membenarkan penggunaan sampel *bootstrap* acak sederhana tingkat individu (*simple random samples drawn with replacement*) dari pasangan $(y_{ij(r)}^*, \mathbf{x}_{ij})$ pada Step 1(ii) (`hajjem-2014`, Bagian 2, hlm. PDF 3, dan Bagian 5, hlm. PDF 15).

#### 2.2. Peran Prediksi OOB pada Step 1(iii)

Berbeda dengan pohon tunggal CART pada MERT yang dipangkas (*pruned*), pohon-pohon di dalam RF ditumbuhkan penuh tanpa pemangkasan (*unpruned*). Akibatnya, jika prediksi *in-sample* (memakai seluruh $B$ pohon) digunakan untuk menghitung $\hat{f}(\mathbf{X}_i)_{(r)}$, maka sekitar $63{,}2\%$ pohon sudah melihat amatan $(i, j)$ saat pelatihan sehingga nilai $\hat{f}_{\text{in}}(\mathbf{x}_{ij})$ akan terlalu dekat dengan $y_{ij}^*$. Dampak berantainya berbahaya:
1. Residual $\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}$ menyusut secara keliru, sehingga dugaan *random effects* $\hat{\mathbf{b}}_{i(r)}$ dan dugaan ragam $\hat{\sigma}^2_{(r)}$ menjadi terlalu rendah.
2. Untuk mencegah *overfitting* tersebut, `hajjem-2014` (Bagian 2, Step 1(iii), hlm. PDF 3 sampai 4) mewajibkan bahwa vektor dugaan *fixed effects* $\hat{f}(\mathbf{X}_i)_{(r)} = [\hat{f}(\mathbf{x}_{i1})_{(r)}, \dots, \hat{f}(\mathbf{x}_{in_i})_{(r)}]^\top$ dihitung memakai **prediksi OOB**, yaitu rata-rata hanya dari pohon-pohon yang sampel *bootstrap*-nya **tidak memuat** amatan $(i, j)$:

$$
\hat{f}(\mathbf{x}_{ij})_{(r)} = \frac{1}{\lvert \mathcal{O}_{ij} \rvert} \sum_{b \in \mathcal{O}_{ij}} T_{b(r)}(\mathbf{x}_{ij})
$$

dengan $\mathcal{O}_{ij} = \{b \in \{1, \dots, B\} \mid A_{(i,j), b} = 0\}$ adalah himpunan indeks pohon OOB bagi siswa ke-$j$ di sekolah ke-$i$. Pada simulasi `hajjem-2014` (Bagian 3, hlm. PDF 4 sampai 5), jumlah pohon ditetapkan $B = 300$ sehingga setiap amatan diprediksi oleh rata-rata sekitar $100$ pohon OOB (karena proporsi OOB mendekati $e^{-1} \approx 36{,}8\%$).

#### Ilustrasi Eksplisit Matriks *Bootstrap* $\mathbf{A}$, Prediksi Pohon $\mathbf{T}$, dan Struktur Blok $\mathbf{V}$

Untuk data mini berisi $n = 2$ sekolah dengan $n_1 = 2, n_2 = 2$ ($N = 4$ siswa) dan hutan kecil berisi $B = 4$ pohon, matriks keanggotaan *bootstrap* $\mathbf{A} \in \{0, 1\}^{4 \times 4}$ dan matriks prediksi pohon $\mathbf{T} \in \mathbb{R}^{4 \times 4}$ berbentuk:

$$
\mathbf{A} = \begin{bmatrix}
1 & \mathbf{0} & 1 & \mathbf{0} \\
\mathbf{0} & 1 & \mathbf{0} & 1 \\
1 & \mathbf{0} & \mathbf{0} & 1 \\
\mathbf{0} & 1 & 1 & \mathbf{0}
\end{bmatrix}_{4 \times 4}, \qquad
\mathbf{T} = \begin{bmatrix}
440 & \mathbf{420} & 442 & \mathbf{426} \\
\mathbf{484} & 500 & \mathbf{488} & 498 \\
396 & \mathbf{412} & \mathbf{416} & 398 \\
\mathbf{418} & 404 & 406 & \mathbf{414}
\end{bmatrix}_{4 \times 4}
$$

Entri tebal pada $\mathbf{T}$ menunjukkan posisi $A_{(i,j),b} = 0$ (pohon OOB) yang menjadi satu-satunya masukan untuk membentuk $\hat{f}(\mathbf{X}_i)_{(r)}$. Sementara itu, untuk model *random intercept* ($q = 1$, $\mathbf{Z}_1 = \mathbf{Z}_2 = [1, 1]^\top$), matriks kovarians marginal blok diagonal $\mathbf{V} \in \mathbb{R}^{4 \times 4}$ berbentuk:

$$
\mathbf{V} = \begin{bmatrix}
\mathbf{V}_1 & \mathbf{0}_{2 \times 2} \\
\mathbf{0}_{2 \times 2} & \mathbf{V}_2
\end{bmatrix}_{4 \times 4} =
\begin{bmatrix}
D + \sigma^2 & D & 0 & 0 \\
D & D + \sigma^2 & 0 & 0 \\
0 & 0 & D + \sigma^2 & D \\
0 & 0 & D & D + \sigma^2
\end{bmatrix}_{4 \times 4}
$$

---

### 3. Penurunan Matematis Persamaan Step 1(iv), Step 2, dan Kriteria GLL

#### 3.1. Pembaruan BLUP $\hat{\mathbf{b}}_{i(r)}$ pada Step 1(iv)

Setelah $\hat{f}(\mathbf{X}_i)_{(r)}$ diperoleh dari prediksi OOB, komponen tersebut diperlakukan tetap pada iterasi ke-$r$, sehingga residual marginalnya memenuhi $\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)} = \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i$. Dengan menggunakan sifat distribusi bersyarat normal multivariat (Modul 0 Subtopik 0.2) serta fakta bahwa $\hat{\mathbf{V}}_{i(r-1)} = \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top + \hat{\sigma}^2_{(r-1)} \mathbf{I}_{n_i}$ bersifat simetris definit positif (penjumlahan matriks semidefinit positif dan definit positif, sehingga inversnya $\hat{\mathbf{V}}_{i(r-1)}^{-1}$ selalu ada dan determinannya $\lvert \hat{\mathbf{V}}_{i(r-1)} \rvert > 0$), diperoleh *Best Linear Unbiased Predictor* (BLUP) (`hajjem-2014`, Bagian 2, Step 1(iv), hlm. PDF 4):

$$
\hat{\mathbf{b}}_{i(r)} = \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1} \left(\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}\right), \qquad i = 1, \dots, n
$$

Dengan dimensi tiap faktor: $\hat{\mathbf{D}}_{(r-1)} \in \mathbb{R}^{q \times q}$, $\mathbf{Z}_i^\top \in \mathbb{R}^{q \times n_i}$, $\hat{\mathbf{V}}_{i(r-1)}^{-1} \in \mathbb{R}^{n_i \times n_i}$, dan $(\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}) \in \mathbb{R}^{n_i \times 1}$, sehingga hasil perkaliannya berdimensi $q \times 1$.

#### 3.2. Pembaruan Komponen Ragam $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ pada Step 2

Definisikan vektor residual bersyarat klaster ke-$i$ pada iterasi ke-$r$:

$$
\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)} - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r)} \in \mathbb{R}^{n_i \times 1}
$$

Mengikuti penurunan M-step EM pada Modul 2 Subtopik 2.3 (menggunakan identitas $\mathbb{E}[\mathbf{w}^\top \mathbf{w} \mid \mathbf{y}_i] = \mathbb{E}[\mathbf{w} \mid \mathbf{y}_i]^\top \mathbb{E}[\mathbf{w} \mid \mathbf{y}_i] + \operatorname{tr}(\operatorname{Cov}(\mathbf{w} \mid \mathbf{y}_i))$ untuk $\boldsymbol{\epsilon}_i$ serta $\mathbb{E}[\mathbf{b}_i \mathbf{b}_i^\top \mid \mathbf{y}_i] = \hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i)$ untuk $\mathbf{b}_i$), pembaruan ragam galat dan matriks kovarians *random effects* pada MERF adalah (`hajjem-2014`, Bagian 2, Step 2, hlm. PDF 4):

$$
\hat{\sigma}^2_{(r)} = \frac{1}{N} \sum_{i=1}^{n} \left\{ \hat{\boldsymbol{\epsilon}}_{i(r)}^\top \hat{\boldsymbol{\epsilon}}_{i(r)} + \hat{\sigma}^2_{(r-1)} \left[ n_i - \hat{\sigma}^2_{(r-1)} \operatorname{tr}\!\left(\hat{\mathbf{V}}_{i(r-1)}^{-1}\right) \right] \right\}
$$

$$
\hat{\mathbf{D}}_{(r)} = \frac{1}{n} \sum_{i=1}^{n} \left\{ \hat{\mathbf{b}}_{i(r)} \hat{\mathbf{b}}_{i(r)}^\top + \left[ \hat{\mathbf{D}}_{(r-1)} - \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1} \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)} \right] \right\}
$$

**Catatan ketelitian terhadap naskah asli:** sama seperti pada `hajjem-2011`, pada PDF cetak `hajjem-2014` (Bagian 2, Step 2, hlm. PDF 4) terdapat salah cetak berupa $\operatorname{trace}(\hat{\mathbf{V}}_{i(r-1)})$ tanpa tanda invers $-1$. Bentuk matematis yang benar dan konsisten secara dimensi adalah $\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})$: karena $\operatorname{Cov}(\boldsymbol{\epsilon}_i \mid \mathbf{y}_i) = \sigma^2 \mathbf{I}_{n_i} - (\sigma^2)^2 \mathbf{V}_i^{-1}$, mengambil *trace* pada kedua ruas menghasilkan $\sigma^2[n_i - \sigma^2 \operatorname{tr}(\mathbf{V}_i^{-1})]$.

Mengapa $\hat{\mathbf{D}}_{(r)}$ selalu simetris semidefinit positif pada setiap iterasi? Suku pertama $\hat{\mathbf{b}}_{i(r)} \hat{\mathbf{b}}_{i(r)}^\top$ bersifat semidefinit positif ($\mathbf{u}^\top \hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top \mathbf{u} = (\hat{\mathbf{b}}_i^\top \mathbf{u})^2 \ge 0$), dan suku kedua adalah matriks kovarians bersyarat $\operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i)$ yang juga semidefinit positif. Rata-rata dari matriks-matriks semidefinit positif tetap simetris semidefinit positif, sehingga kestabilan matriks pada iterasi berikutnya terjaga.

#### 3.3. Kriteria Konvergensi *Generalized Log-Likelihood* (GLL)

Konvergensi iterasi MERF dipantau menggunakan *Generalized Log-Likelihood* (GLL) (`hajjem-2014`, Bagian 2, Persamaan (2), hlm. PDF 4):

$$
\text{GLL}(f, \mathbf{b}_i \mid \mathbf{y}) = \sum_{i=1}^{n} \left\{ \left[\mathbf{y}_i - f(\mathbf{X}_i) - \mathbf{Z}_i \mathbf{b}_i\right]^\top \mathbf{R}_i^{-1} \left[\mathbf{y}_i - f(\mathbf{X}_i) - \mathbf{Z}_i \mathbf{b}_i\right] + \mathbf{b}_i^\top \mathbf{D}^{-1} \mathbf{b}_i + \log \lvert \mathbf{D} \rvert + \log \lvert \mathbf{R}_i \rvert \right\}
$$

Untuk kasus khusus *random intercept* ($q = 1$, $\mathbf{D} = D > 0$) dan $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}$, maka $\mathbf{R}_i^{-1} = \frac{1}{\sigma^2}\mathbf{I}_{n_i}$, $\lvert \mathbf{R}_i \rvert = (\sigma^2)^{n_i}$, dan $\log \lvert \mathbf{R}_i \rvert = n_i \ln(\sigma^2)$ (menggunakan sifat determinan kelipatan skalar $\lvert c \mathbf{I}_{n_i} \rvert = c^{n_i}$ dan sifat logaritma $\ln(a^k) = k \ln(a)$), sehingga GLL menyederhana menjadi:

$$
\text{GLL}(f, b_i \mid \mathbf{y}) = \sum_{i=1}^{n} \left\{ \frac{\hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i}{\hat{\sigma}^2} + \frac{\hat{b}_i^2}{\hat{D}} + \ln(\hat{D}) + n_i \ln(\hat{\sigma}^2) \right\}
$$

Karena RF di dalam Step 1(ii) mengandung keacakan (*bootstrap* dan pemilihan prediktor acak $m_{\text{try}}$), nilai GLL dapat sedikit berfluktuasi sebelum stabil. Oleh sebab itu, `hajjem-2014` (Bagian 3, hlm. PDF 5) menyarankan **jumlah iterasi minimum** agar algoritma tidak berhenti terlalu dini: pada studi simulasinya diterapkan minimum $100$ iterasi, lalu iterasi dilanjutkan hingga perubahan absolut GLL lebih kecil dari $10^{-4}$ atau mencapai maksimum $200$ iterasi (konvergen sebelum iterasi ke-$200$ pada $98\%$ replikasi dengan rata-rata $137$ iterasi).

---

### 4. Prosedur Algoritmik Lengkap MERF (`hajjem-2014`, Bagian 2, hlm. PDF 3 sampai 4)

1. **Step 0 (Inisialisasi):** Tetapkan $r = 0$, $\hat{\mathbf{b}}_{i(0)} = \mathbf{0}$ untuk $i = 1, \dots, n$, $\hat{\sigma}^2_{(0)} = 1$, dan $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$.
2. **Step 1 (Pembaruan respon terkoreksi, *fixed effects*, dan *random effects*):** Tetapkan $r = r + 1$, lalu jalankan empat sub-langkah berurutan:
   - (i) Hitung vektor respon terkoreksi $\mathbf{y}_{i(r)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r-1)}$ untuk $i = 1, \dots, n$.
   - (ii) Bangun RF standar berisi $B$ pohon regresi tak terpangkas pada data latih $(y_{ij(r)}^*, \mathbf{x}_{ij})$ untuk seluruh $i = 1, \dots, n$ dan $j = 1, \dots, n_i$, dengan sampel *bootstrap* acak sederhana tingkat individu.
   - (iii) Hitung dugaan *fixed effects* $\hat{f}(\mathbf{x}_{ij})_{(r)}$ menggunakan **prediksi OOB** (rata-rata hanya pohon-pohon yang sampel *bootstrap*-nya tidak memuat amatan $(i, j)$), lalu susun vektor $\hat{f}(\mathbf{X}_i)_{(r)} = [\hat{f}(\mathbf{x}_{i1})_{(r)}, \dots, \hat{f}(\mathbf{x}_{in_i})_{(r)}]^\top$.
   - (iv) Hitung $\hat{\mathbf{V}}_{i(r-1)} = \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top + \hat{\sigma}^2_{(r-1)} \mathbf{I}_{n_i}$ dan perbarui BLUP:
     $$
     \hat{\mathbf{b}}_{i(r)} = \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1} \left(\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}\right), \qquad i = 1, \dots, n
     $$
3. **Step 2 (Pembaruan komponen ragam):** Hitung vektor residual $\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)} - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r)}$, lalu perbarui $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ menggunakan rumus M-step pada Bagian 3.2.
4. **Step 3 (Pengecekan konvergensi):** Hitung $\text{GLL}_{(r)}$. Ulangi Step 1 dan Step 2 hingga perubahan absolut (atau relatif) GLL lebih kecil dari toleransi yang ditetapkan (setelah melewati batas minimum iterasi).

---

### 5. Contoh Numerik Mini: Penelusuran Penuh Satu Iterasi MERF

Gunakan kembali data mini pendidikan dari Subtopik 4.1 agar perbandingan langsung dengan MERT terlihat jelas: $n = 2$ sekolah, $n_1 = n_2 = 2$ siswa ($N = 4$), model *random intercept* ($q = 1$, $\mathbf{Z}_1 = \mathbf{Z}_2 = [1, 1]^\top$), dengan $\mathbf{y}_1 = [445, 500]^\top$ dan $\mathbf{y}_2 = [395, 405]^\top$.

**Step 0 (Inisialisasi):** $r = 0$, $\hat{b}_{1(0)} = 0$, $\hat{b}_{2(0)} = 0$, $\hat{\sigma}^2_{(0)} = 1$, $\hat{D}_{(0)} = 1$.

**Step 1(i): Respon terkoreksi ($r = 1$).**
Rumus umum: $\mathbf{y}_{i(1)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{b}_{i(0)}$.
Pemetaan simbol: $\mathbf{y}_1 = [445, 500]^\top$, $\mathbf{y}_2 = [395, 405]^\top$, $\hat{b}_{1(0)} = \hat{b}_{2(0)} = 0$.
Substitusi: $\mathbf{y}_{1(1)}^* = [445, 500]^\top$ dan $\mathbf{y}_{2(1)}^* = [395, 405]^\top$.

**Step 1(ii) dan Step 1(iii): Pembentukan RF ($B = 4$ pohon) dan prediksi OOB.**
Dari matriks keanggotaan *bootstrap* $\mathbf{A}$ dan matriks prediksi pohon $\mathbf{T}$ pada Bagian 2.2, rumus umum prediksi OOB adalah $\hat{f}(\mathbf{x}_{ij})_{(1)} = \frac{1}{\lvert \mathcal{O}_{ij} \rvert} \sum_{b \in \mathcal{O}_{ij}} T_{(i,j),b}$.
Pemetaan simbol dan substitusi tiap siswa:
- Siswa $(1,1)$: $\mathcal{O}_{11} = \{2, 4\}$, $T_{(1,1),2} = 420$, $T_{(1,1),4} = 426 \implies \hat{f}(\mathbf{x}_{11})_{(1)} = \frac{420 + 426}{2} = 423$.
- Siswa $(1,2)$: $\mathcal{O}_{12} = \{1, 3\}$, $T_{(1,2),1} = 484$, $T_{(1,2),3} = 488 \implies \hat{f}(\mathbf{x}_{12})_{(1)} = \frac{484 + 488}{2} = 486$.
- Siswa $(2,1)$: $\mathcal{O}_{21} = \{2, 3\}$, $T_{(2,1),2} = 412$, $T_{(2,1),3} = 416 \implies \hat{f}(\mathbf{x}_{21})_{(1)} = \frac{412 + 416}{2} = 414$.
- Siswa $(2,2)$: $\mathcal{O}_{22} = \{1, 4\}$, $T_{(2,2),1} = 418$, $T_{(2,2),4} = 414 \implies \hat{f}(\mathbf{x}_{22})_{(1)} = \frac{418 + 414}{2} = 416$.

Sehingga $\hat{f}(\mathbf{X}_1)_{(1)} = [423, 486]^\top$ dan $\hat{f}(\mathbf{X}_2)_{(1)} = [414, 416]^\top$. Perhatikan siswa $(1,2)$ ($y_{12} = 500$): pohon *in-bag* (pohon 2 dan 4) memprediksi $500$ dan $498$ karena sudah melihat data tersebut, sedangkan prediksi OOB sebesar $486$ menyisakan selisih realistis $14$ yang memungkinkan efek Sekolah 1 terdeteksi.

**Step 1(iv): Pembaruan BLUP $\hat{b}_{i(1)}$.**
Rumus umum: $\hat{b}_{i(1)} = \hat{D}_{(0)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} (\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(1)})$.
Dari Subtopik 4.1 untuk $\hat{D}_{(0)} = 1$, $\hat{\sigma}^2_{(0)} = 1$, dan $n_i = 2$, telah diketahui $\hat{\mathbf{V}}_{i(0)}^{-1} = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$ dan $\hat{D}_{(0)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} = \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix}$.
Hitung vektor residual *fixed effects* lalu substitusikan:
$$
\mathbf{y}_1 - \hat{f}(\mathbf{X}_1)_{(1)} = \begin{bmatrix} 445 - 423 \\ 500 - 486 \end{bmatrix} = \begin{bmatrix} 22 \\ 14 \end{bmatrix}, \qquad
\mathbf{y}_2 - \hat{f}(\mathbf{X}_2)_{(1)} = \begin{bmatrix} 395 - 414 \\ 405 - 416 \end{bmatrix} = \begin{bmatrix} -19 \\ -11 \end{bmatrix}
$$
$$
\hat{b}_{1(1)} = \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix} \begin{bmatrix} 22 \\ 14 \end{bmatrix} = \frac{36}{3} = 12, \qquad
\hat{b}_{2(1)} = \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix} \begin{bmatrix} -19 \\ -11 \end{bmatrix} = \frac{-30}{3} = -10
$$

**Step 2: Pembaruan $\hat{\sigma}^2_{(1)}$ dan $\hat{D}_{(1)}$.**
Rumus residual: $\hat{\boldsymbol{\epsilon}}_{i(1)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(1)} - \mathbf{Z}_i \hat{b}_{i(1)}$.
Substitusi:
$$
\hat{\boldsymbol{\epsilon}}_{1(1)} = \begin{bmatrix} 22 \\ 14 \end{bmatrix} - \begin{bmatrix} 1 \\ 1 \end{bmatrix}(12) = \begin{bmatrix} 10 \\ 2 \end{bmatrix}, \qquad
\hat{\boldsymbol{\epsilon}}_{2(1)} = \begin{bmatrix} -19 \\ -11 \end{bmatrix} - \begin{bmatrix} 1 \\ 1 \end{bmatrix}(-10) = \begin{bmatrix} -9 \\ -1 \end{bmatrix}
$$
Sehingga $\hat{\boldsymbol{\epsilon}}_{1(1)}^\top \hat{\boldsymbol{\epsilon}}_{1(1)} = 10^2 + 2^2 = 104$ dan $\hat{\boldsymbol{\epsilon}}_{2(1)}^\top \hat{\boldsymbol{\epsilon}}_{2(1)} = (-9)^2 + (-1)^2 = 82$.
Dengan suku koreksi E-step dari $\hat{\mathbf{V}}_{i(0)}^{-1}$ (yaitu $\hat{\sigma}^2_{(0)}[2 - \hat{\sigma}^2_{(0)}\operatorname{tr}(\hat{\mathbf{V}}_{i(0)}^{-1})] = \frac{2}{3}$ dan $\hat{D}_{(0)} - \hat{D}_{(0)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1}\mathbf{Z}_i \hat{D}_{(0)} = \frac{1}{3}$), substitusi ke rumus M-step dengan $N = 4$ dan $n = 2$ menghasilkan:
$$
\hat{\sigma}^2_{(1)} = \frac{1}{4}\left[\left(104 + \frac{2}{3}\right) + \left(82 + \frac{2}{3}\right)\right] = \frac{186 + \frac{4}{3}}{4} = 46{,}8333
$$
$$
\hat{D}_{(1)} = \frac{1}{2}\left[\left(12^2 + \frac{1}{3}\right) + \left((-10)^2 + \frac{1}{3}\right)\right] = \frac{244 + \frac{2}{3}}{2} = 122{,}3333
$$

**Step 3: Evaluasi kriteria GLL pada iterasi ke-1.**
Rumus umum *random intercept*: $\text{GLL}_{(1)} = \sum_{i=1}^{2} \left\{\frac{\hat{\boldsymbol{\epsilon}}_{i(1)}^\top \hat{\boldsymbol{\epsilon}}_{i(1)}}{\hat{\sigma}^2_{(1)}} + \frac{\hat{b}_{i(1)}^2}{\hat{D}_{(1)}} + \ln(\hat{D}_{(1)}) + n_i \ln(\hat{\sigma}^2_{(1)})\right\}$.
Pemetaan simbol: $\ln(122{,}3333) = 4{,}8067$ dan $2 \ln(46{,}8333) = 7{,}6932$.
Substitusi per sekolah:
- Sekolah 1: $\frac{104}{46{,}8333} + \frac{144}{122{,}3333} + 4{,}8067 + 7{,}6932 = 2{,}2206 + 1{,}1771 + 4{,}8067 + 7{,}6932 = 15{,}8977$.
- Sekolah 2: $\frac{82}{46{,}8333} + \frac{100}{122{,}3333} + 4{,}8067 + 7{,}6932 = 1{,}7509 + 0{,}8174 + 4{,}8067 + 7{,}6932 = 15{,}0683$.

Total $\text{GLL}_{(1)} = 15{,}8977 + 15{,}0683 = 30{,}9660$. Pada iterasi berikutnya ($r = 2$), respon terkoreksi diperbarui menjadi $\mathbf{y}_{1(2)}^* = [433, 488]^\top$ dan $\mathbf{y}_{2(2)}^* = [405, 415]^\top$, lalu siklus Step 1 sampai Step 3 diulang hingga perubahan GLL stabil.

---

### 6. Koneksi ke Skripsi (Penerapan MERF pada Data PISA 2025)

1. **Bukti empiris keunggulan MERF saat *Intraclass Correlation Coefficient* (ICC) tinggi:** pada aplikasi data nyata *box office* di `hajjem-2014` (Bagian 4, hlm. PDF 15) dengan ICC antara $0{,}42$ sampai $0{,}54$, MERF mencapai *Predictive Mean Squared Error* (PMSE) sebesar $0{,}47$, menurunkan galat sebesar $21{,}49\%$ terhadap RF standar ($0{,}60$) dan $10{,}75\%$ terhadap MERT ($0{,}53$). Data siswa dalam sekolah pada PISA Indonesia juga memiliki ICC antarsekolah yang besar, sehingga MERF secara metodologis sangat relevan dibandingkan RF biasa.
2. **Perbedaan krusial dengan implementasi pustaka Python (`merf.py`):** pada algoritma asli `hajjem-2014`, Step 1(iii) wajib memakai **prediksi OOB** dan Step 2 wajib memakai $\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})$. Pada Subtopik 4.4 kita akan mengaudit langsung apakah implementasi `manifoldai/merf` (`merf.py`) di proyek ini mengikuti spesifikasi OOB tersebut atau menyimpang ke prediksi *in-sample*.
3. **Dasar modifikasi bobot dua level (Modul 6):** seluruh persamaan Step 1(iv), Step 2, dan GLL pada subtopik ini merupakan kerangka dasar tanpa bobot yang nantinya diintegrasikan dengan bobot sampling dua level PISA pada Modul 6.

---

## Latihan Cek Pemahaman

1. **Alasan *observation bootstrap* valid pada MERF:** Seorang penguji sidang bertanya: *"Data PISA 2025 terdiri atas siswa yang terklaster di dalam sekolah. Mengapa pada Step 1(ii) MERF Anda tetap memakai bootstrap acak sederhana tingkat individu, bukan cluster bootstrap?"* Susun jawaban matematis singkat yang mengacu pada asumsi $\mathbf{R}_i$ dan respon terkoreksi $\mathbf{y}_i^*$ dari `hajjem-2014`.
2. **Deteksi salah cetak dan implikasi OOB:** (a) Jelaskan secara matematis mengapa rumus pembaruan $\hat{\sigma}^2_{(r)}$ pada Step 2 MERF harus menggunakan $\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})$ dan bukan $\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)})$ seperti salah cetak pada PDF asli `hajjem-2014`. (b) Mengapa `hajjem-2014` menyarankan jumlah iterasi minimum (misalnya $100$ iterasi pada simulasinya) sebelum menghentikan loop berdasarkan perubahan GLL?

---

#### Pembahasan Latihan (Subtopik 4.2)

1. **Jawaban matematis mengapa *observation bootstrap* valid pada Step 1(ii) MERF:**
   - Pada model MERF (`hajjem-2014`, Bagian 2, hlm. PDF 3, dan Bagian 5, hlm. PDF 15), diasumsikan $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}$, yang berarti seluruh korelasi intraklaster antar siswa dalam sekolah yang sama sepenuhnya dijelaskan oleh komponen *random effects* $\mathbf{Z}_i \mathbf{b}_i$.
   - Karena itu, setelah komponen acak dikurangkan pada Step 1(i) untuk membentuk respon terkoreksi $\mathbf{y}_{i(r)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r-1)} \approx f(\mathbf{X}_i) + \boldsymbol{\epsilon}_i$, galat $\epsilon_{ij}$ antar siswa menjadi saling independen secara kondisional. Kondisi inilah yang membenarkan pengambilan sampel *bootstrap* acak sederhana tingkat individu (*observation bootstrap*) pada pasangan $(y_{ij(r)}^*, \mathbf{x}_{ij})$ di Step 1(ii). Sebaliknya, pendekatan *cluster bootstrap* seperti `RF++` (`hajjem-2014`, Bagian 5, hlm. PDF 15 sampai 16) hanya menyesuaikan resampling tanpa menduga $\hat{\mathbf{b}}_i$, sehingga tidak dapat memasukkan *random effects* ke dalam prediksi.

2. **Koreksi salah cetak $\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})$ dan alasan batas iterasi minimum:**
   - **(a) Bukti matematis dan konsistensi dimensi:** suku koreksi pada pembaruan $\hat{\sigma}^2_{(r)}$ berasal dari $\operatorname{tr}(\operatorname{Cov}(\boldsymbol{\epsilon}_i \mid \mathbf{y}_i))$. Dari penurunan E-step Modul 2 Subtopik 2.3, $\operatorname{Cov}(\boldsymbol{\epsilon}_i \mid \mathbf{y}_i) = \sigma^2 \mathbf{I}_{n_i} - (\sigma^2)^2 \mathbf{V}_i^{-1}$, sehingga mengambil *trace* pada kedua ruas menghasilkan $\sigma^2 [n_i - \sigma^2 \operatorname{tr}(\mathbf{V}_i^{-1})]$. Secara dimensi, karena satuan $\sigma^2$ dan $\mathbf{V}_i$ sama-sama kuadrat unit respon, maka $\sigma^2 \operatorname{tr}(\mathbf{V}_i^{-1})$ tak berdimensi (setara dengan $n_i$), sedangkan $\sigma^2 \operatorname{tr}(\mathbf{V}_i)$ memiliki satuan pangkat empat dan bahkan bisa membuat $n_i - \sigma^2 \operatorname{tr}(\mathbf{V}_i)$ bernilai negatif besar.
   - **(b) Alasan jumlah iterasi minimum:** di dalam Step 1(ii) terdapat sumber keacakan dari penarikan sampel *bootstrap* dan pemilihan acak prediktor ($m_{\text{try}}$) pada setiap iterasi RF. Keacakan ini dapat menyebabkan perubahan absolut GLL kebetulan jatuh di bawah ambang toleransi ($10^{-4}$) pada iterasi awal sebelum parameter $\hat{\sigma}^2$ dan $\hat{\mathbf{D}}$ benar-benar stabil. Dengan menetapkan batas iterasi minimum (misalnya $100$ iterasi pada `hajjem-2014`, Bagian 3, hlm. PDF 5), algoritma dicegah berhenti terlalu dini (*early stopping*).

