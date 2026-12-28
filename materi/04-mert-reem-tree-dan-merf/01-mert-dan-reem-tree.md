# Modul 4.1: Eskalasi MERT dan RE-EM Tree

## Mengganti Komponen Linear $\mathbf{X}_i \boldsymbol{\beta}$ dengan Pohon Regresi CART di dalam Loop EM dan REML

**Sumber utama:** `hajjem-2011` (*Mixed effects regression trees for clustered data*, Statistics and Probability Letters 81, 451–459), Bagian 1 sampai 2.2, hlm. PDF 1 sampai 3 (hlm. artikel 451 sampai 453), dan `sela-2012` (*RE-EM trees: a data mining approach for longitudinal and clustered data*, Machine Learning 86, 169–207), Bagian 1 dan Bagian 3.1, hlm. PDF 4 serta hlm. PDF 6 sampai 8 (hlm. artikel 172 dan 174 sampai 176).

---

### 1. Motivasi dan Definisi Formal Model Semiparametrik Berbasis Pohon

Pada Modul 1 dan Modul 2, kita memodelkan data terklaster menggunakan *linear mixed models* (LMM):

$$
\mathbf{y}_i = \mathbf{X}_i \boldsymbol{\beta} + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i, \qquad \mathbf{b}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{D}), \qquad \boldsymbol{\epsilon}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_i), \qquad i = 1, \dots, n
$$

dengan $\mathbf{b}_i$ dan $\boldsymbol{\epsilon}_i$ saling independen, serta amatan antar klaster saling independen (`hajjem-2011`, Bagian 2.1, Persamaan (1), hlm. PDF 2). Keterbatasan utama LMM terletak pada komponen *fixed effects* $\mathbf{X}_i \boldsymbol{\beta}$ yang memaksakan bentuk fungsional linear dan aditif terhadap seluruh prediktor. Ketika hubungan antara prediktor dan variabel respon bersifat nonlinear atau memuat interaksi tingkat tinggi yang bentuknya tidak diketahui sebelumnya, asumsi $\mathbf{X}_i \boldsymbol{\beta}$ menjadi terlalu kaku (`sela-2012`, Bagian 1, hlm. PDF 4).

Di sisi lain, penerapan pohon regresi standar CART (Modul 3) secara langsung pada data terklaster mengabaikan korelasi antar amatan dalam klaster yang sama (seolah $\mathbf{b}_i = \mathbf{0}$). Sebelum MERT dan RE-EM *Tree*, perluasan pohon regresi untuk data longitudinal (seperti Segal 1992, Zhang 1998, Lee 2005, dan Abdollel et al. 2002) memperlakukan seluruh respon dalam satu klaster sebagai vektor multivariat sehingga seluruh amatan dari klaster yang sama selalu berakhir pada *leaf node* yang sama dan tidak dapat dipisahkan berdasarkan prediktor tingkat amatan (`hajjem-2011`, Bagian 1, hlm. PDF 1 sampai 2, dan `sela-2012`, Bagian 2, hlm. PDF 5 sampai 6).

Secara independen, `hajjem-2011` (*Mixed Effects Regression Trees*, MERT) dan `sela-2012` (*Random Effects/EM Trees*, RE-EM *Tree*) mengusulkan pemisahan tegas antara komponen *fixed effects* nonparametrik $f(\mathbf{X}_i)$ dan komponen *random effects* linear $\mathbf{Z}_i \mathbf{b}_i$:

$$
\mathbf{y}_i = f(\mathbf{X}_i) + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i, \qquad \mathbf{b}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{D}), \qquad \boldsymbol{\epsilon}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{R}_i), \qquad i = 1, \dots, n
$$

(`hajjem-2011`, Bagian 2.2, Persamaan (2), hlm. PDF 3, dan dalam notasi skalar $y_{it} = \mathbf{Z}_{it} \mathbf{b}_i + f(x_{it1}, \dots, x_{itK}) + \varepsilon_{it}$ pada `sela-2012`, Bagian 1, Persamaan (1) sampai (3), hlm. PDF 4).

Arti simbol dan dimensi pada model klaster ke-$i$ ($i = 1, \dots, n$):
- $\mathbf{y}_i = [y_{i1}, \dots, y_{in_i}]^\top \in \mathbb{R}^{n_i \times 1}$: vektor respon untuk $n_i$ amatan di klaster ke-$i$, dengan total amatan $N = \sum_{i=1}^{n} n_i$.
- $\mathbf{X}_i = [\mathbf{x}_{i1}, \dots, \mathbf{x}_{in_i}]^\top \in \mathbb{R}^{n_i \times p}$: matriks prediktor *fixed effects* (boleh memuat prediktor tingkat amatan maupun tingkat klaster).
- $f(\mathbf{X}_i) = [f(\mathbf{x}_{i1}), \dots, f(\mathbf{x}_{in_i})]^\top \in \mathbb{R}^{n_i \times 1}$: vektor nilai fungsi *fixed effects* tak diketahui yang diestimasi dengan pohon regresi tunggal CART.
- $\mathbf{Z}_i = [\mathbf{z}_{i1}, \dots, \mathbf{z}_{in_i}]^\top \in \mathbb{R}^{n_i \times q}$: matriks desain *random effects* yang telah ditentukan di muka (untuk *random intercept* murni, $q = 1$ dan $\mathbf{Z}_i = \mathbf{1}_{n_i}$).
- $\mathbf{b}_i \in \mathbb{R}^{q \times 1}$: vektor *random effects* spesifik klaster ke-$i$ dengan matriks kovarians $\mathbf{D} \in \mathbb{R}^{q \times q}$.
- $\boldsymbol{\epsilon}_i \in \mathbb{R}^{n_i \times 1}$: vektor galat tingkat amatan dengan matriks kovarians $\mathbf{R}_i \in \mathbb{R}^{n_i \times n_i}$. Pada `hajjem-2011` (Bagian 2.1, hlm. PDF 2), diasumsikan $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}$ sehingga korelasi dalam klaster sepenuhnya berasal dari $\mathbf{Z}_i \mathbf{b}_i$. Pada `sela-2012` (Bagian 1, hlm. PDF 4, dan Bagian 3.1, hlm. PDF 7), $\mathbf{R}_i$ boleh non-diagonal untuk mengakomodasi autokorelasi residual.

Berdasarkan asumsi independensi $\mathbf{b}_i \perp \boldsymbol{\epsilon}_i$, matriks kovarians marginal vektor respon klaster ke-$i$ adalah:

$$
\mathbf{V}_i = \operatorname{Cov}(\mathbf{y}_i) = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \mathbf{R}_i \in \mathbb{R}^{n_i \times n_i}
$$

Dengan formulasi ini, baik MERT maupun RE-EM *Tree* memiliki tiga kemampuan kunci yang melampaui pohon longitudinal generasi awal (`hajjem-2011`, Bagian 1, hlm. PDF 2):
1. Menangani *unbalanced clusters* (jumlah amatan $n_i$ berbeda antar klaster).
2. Mengizinkan prediktor tingkat amatan dan tingkat klaster ikut dalam proses *split*, sehingga siswa dari sekolah yang sama dapat berakhir di *leaf node* yang berbeda.
3. Mengakomodasi *random effects* baik berupa *random intercept* maupun *random slope* untuk prediktor tingkat amatan.

---

### 2. Prinsip Pemisahan *Fixed* dan *Random Effects* serta Struktur Matriks

Gagasan inti di balik MERT dan RE-EM *Tree* adalah estimasi bergantian (*alternating estimation*) yang terinspirasi oleh algoritma EM (`sela-2012`, Bagian 3.1, hlm. PDF 6 sampai 7, dan `hajjem-2011`, Bagian 2.2, hlm. PDF 3):
1. **Andai $\mathbf{b}_i$ diketahui**, kita dapat mengurangkan komponen acak dari respon asli untuk membentuk **vektor respon terkoreksi** (*adjusted response*):
   $$
   \mathbf{y}_i^* = \mathbf{y}_i - \mathbf{Z}_i \mathbf{b}_i = f(\mathbf{X}_i) + \boldsymbol{\epsilon}_i
   $$
   Karena $\operatorname{Cov}(\boldsymbol{\epsilon}_i) = \sigma^2 \mathbf{I}_{n_i}$ pada asumsi standar, amatan $y_{ij}^*$ di seluruh $N$ individu tidak lagi mengandung korelasi antar klaster sehingga pohon regresi CART standar dapat langsung dilatih pada pasangan $(y_{ij}^*, \mathbf{x}_{ij})$.
2. **Andai $f(\mathbf{X}_i)$ diketahui**, sisaan $\mathbf{y}_i - f(\mathbf{X}_i) = \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i$ mengikuti struktur LMM murni sehingga $\hat{\mathbf{b}}_i$, $\hat{\sigma}^2$, dan $\hat{\mathbf{D}}$ dapat diperbarui menggunakan rumus BLUP dan pembaruan komponen ragam.

#### Ilustrasi Eksplisit Vektor Respon Terkoreksi dan Matriks Indikator *Leaf Node*

Misalkan terdapat $n = 2$ sekolah, masing-masing memiliki $n_1 = 2$ dan $n_2 = 2$ siswa ($N = 4$), dengan model *random intercept* ($q = 1$, $\mathbf{Z}_1 = \mathbf{Z}_2 = \mathbf{1}_2$) dan satu prediktor tingkat siswa $x_{ij}$. Pada suatu iterasi, pohon CART membagi siswa ke dalam $P = 2$ *leaf node*: $g_1 = \{x \le 0\}$ dan $g_2 = \{x > 0\}$.

Misalkan pada Sekolah 1, siswa pertama jatuh di $g_1$ ($x_{11} = -1$) dan siswa kedua di $g_2$ ($x_{12} = +1$). Pada Sekolah 2, kedua siswa jatuh di $g_1$ ($x_{21} = -1$, $x_{22} = -1$). Perhatikan perbedaan representasi komponen pohon pada **MERT** dan **RE-EM *Tree***:

- **Pada MERT (`hajjem-2011`):** pohon CART langsung menghasilkan vektor prediksi rata-rata *leaf node* $\hat{f}(\mathbf{X}_i)$ dari $\mathbf{y}_i^*$, lalu memasukkannya ke rumus BLUP:
  $$
  \mathbf{y}_1^* = \begin{bmatrix} y_{11} \\ y_{12} \end{bmatrix} - \begin{bmatrix} 1 \\ 1 \end{bmatrix} \hat{b}_1 = \begin{bmatrix} y_{11} - \hat{b}_1 \\ y_{12} - \hat{b}_1 \end{bmatrix}_{2 \times 1}, \qquad
  \hat{f}(\mathbf{X}_1) = \begin{bmatrix} \bar{y}_{g_1}^* \\ \bar{y}_{g_2}^* \end{bmatrix}_{2 \times 1}, \qquad
  \hat{f}(\mathbf{X}_2) = \begin{bmatrix} \bar{y}_{g_1}^* \\ \bar{y}_{g_1}^* \end{bmatrix}_{2 \times 1}
  $$
- **Pada RE-EM *Tree* (`sela-2012`):** pohon CART hanya dipakai untuk mendefinisikan **matriks indikator *leaf node*** $\mathbf{M}_i \in \{0, 1\}^{n_i \times P}$ dengan entri $M_{i,jp} = I(\mathbf{x}_{ij} \in g_p)$. Untuk contoh dua sekolah di atas:
  $$
  \mathbf{M}_1 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}_{2 \times 2}, \qquad
  \mathbf{M}_2 = \begin{bmatrix} 1 & 0 \\ 1 & 0 \end{bmatrix}_{2 \times 2}, \qquad
  \boldsymbol{\mu} = \begin{bmatrix} \mu_1 \\ \mu_2 \end{bmatrix}_{2 \times 1}
  $$
  Selanjutnya, RE-EM *Tree* mengestimasi ulang rata-rata populasi tiap *leaf node* $\boldsymbol{\mu}$ **secara serentak** dengan $\mathbf{b}_i$, $\mathbf{D}$, dan $\mathbf{R}_i$ melalui LMM penuh $\mathbf{y}_i = \mathbf{M}_i \boldsymbol{\mu} + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i$ menggunakan REML atau ML (`sela-2012`, Bagian 3.1, Langkah 2b, hlm. PDF 7).

---

### 3. Penurunan Matematis dan Asal-Usul Sifat Matriks

#### 3.1. Persamaan Pembaruan pada MERT (`hajjem-2011`)

MERT mewarisi langsung rumus EM berbasis *maximum likelihood* untuk LMM (Modul 2 Subtopik 2.2 dan 2.3), dengan satu substitusi krusial: prediksi linear $\mathbf{X}_i \hat{\boldsymbol{\beta}}_{(r)}$ diganti dengan prediksi pohon $\hat{f}(\mathbf{X}_i)_{(r)}$ (`hajjem-2011`, Bagian 2.2, hlm. PDF 3).

1. **Eksistensi invers $\hat{\mathbf{V}}_{i(r-1)}^{-1}$:**
   Pada setiap iterasi $r$, matriks kovarians marginal klaster ke-$i$ disusun sebagai:
   $$
   \hat{\mathbf{V}}_{i(r-1)} = \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top + \hat{\sigma}^2_{(r-1)} \mathbf{I}_{n_i}
   $$
   Mengapa $\hat{\mathbf{V}}_{i(r-1)}^{-1}$ selalu ada? Karena $\hat{\mathbf{D}}_{(r-1)}$ adalah matriks kovarians yang simetris semidefinit positif ($\mathbf{u}^\top \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \mathbf{u} = (\mathbf{Z}_i^\top \mathbf{u})^\top \hat{\mathbf{D}}_{(r-1)} (\mathbf{Z}_i^\top \mathbf{u}) \ge 0$ untuk setiap vektor tak nol $\mathbf{u} \in \mathbb{R}^{n_i}$), sedangkan $\hat{\sigma}^2_{(r-1)} \mathbf{I}_{n_i}$ dengan $\hat{\sigma}^2_{(r-1)} > 0$ bersifat simetris definit positif ($\hat{\sigma}^2_{(r-1)} \mathbf{u}^\top \mathbf{u} > 0$). Jumlah matriks semidefinit positif dan definit positif selalu **simetris definit positif**, sehingga seluruh nilai eigennya bernilai positif, determinannya positif ($\lvert \hat{\mathbf{V}}_{i(r-1)} \rvert > 0$), dan inversnya $\hat{\mathbf{V}}_{i(r-1)}^{-1}$ dijamin ada.

2. **Penurunan E-step untuk $\hat{\mathbf{b}}_{i(r)}$ dan ragam bersyaratnya:**
   Dengan memperlakukan $\hat{f}(\mathbf{X}_i)_{(r)}$ sebagai komponen tetap pada iterasi $r$, vektor gabungan $(\mathbf{b}_i^\top, \mathbf{y}_i^\top)^\top$ mengikuti distribusi normal multivariat dengan $\operatorname{Cov}(\mathbf{b}_i, \mathbf{y}_i) = \operatorname{Cov}(\mathbf{b}_i, \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i) = \mathbf{D} \mathbf{Z}_i^\top$ (menggunakan sifat linearitas kovarians $\operatorname{Cov}(\mathbf{u}, \mathbf{A}\mathbf{v}) = \operatorname{Cov}(\mathbf{u}, \mathbf{v})\mathbf{A}^\top$ dan independensi $\operatorname{Cov}(\mathbf{b}_i, \boldsymbol{\epsilon}_i) = \mathbf{0}$). Menggunakan sifat distribusi bersyarat normal multivariat (Modul 0 Subtopik 0.2):
   $$
   \begin{aligned}
   \hat{\mathbf{b}}_{i(r)} &= \mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i, \hat{\boldsymbol{\theta}}_{(r-1)}, \hat{f}_{(r)}] \\
   &= \mathbf{0} + \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1} \left(\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}\right)
   \end{aligned}
   $$
   $$
   \operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i, \hat{\boldsymbol{\theta}}_{(r-1)}) = \hat{\mathbf{D}}_{(r-1)} - \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1} \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)}
   $$

3. **Penurunan M-step untuk $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ serta koreksi salah cetak sumber asli:**
   Dari hasil Modul 2 Subtopik 2.3, ekspektasi bersyarat jumlah kuadrat galat menggunakan sifat $\mathbb{E}[\mathbf{w}^\top \mathbf{w}] = \mathbb{E}[\mathbf{w}]^\top \mathbb{E}[\mathbf{w}] + \operatorname{tr}(\operatorname{Cov}(\mathbf{w}))$ dengan $\operatorname{Cov}(\boldsymbol{\epsilon}_i \mid \mathbf{y}_i) = \sigma^2 \mathbf{I}_{n_i} - (\sigma^2)^2 \mathbf{V}_i^{-1}$ menghasilkan:
   $$
   \hat{\sigma}^2_{(r)} = \frac{1}{N} \sum_{i=1}^{n} \left\{ \hat{\boldsymbol{\epsilon}}_{i(r)}^\top \hat{\boldsymbol{\epsilon}}_{i(r)} + \hat{\sigma}^2_{(r-1)} \left[ n_i - \hat{\sigma}^2_{(r-1)} \operatorname{tr}\!\left(\hat{\mathbf{V}}_{i(r-1)}^{-1}\right) \right] \right\}
   $$
   $$
   \hat{\mathbf{D}}_{(r)} = \frac{1}{n} \sum_{i=1}^{n} \left\{ \hat{\mathbf{b}}_{i(r)} \hat{\mathbf{b}}_{i(r)}^\top + \left[ \hat{\mathbf{D}}_{(r-1)} - \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1} \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)} \right] \right\}
   $$
   dengan vektor residual $\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)} - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r)}$.

   **Peringatan ketelitian rumus:** pada teks cetak `hajjem-2011` (Bagian 2.1 hlm. PDF 2 dan Bagian 2.2 hlm. PDF 3), tertulis salah cetak $\operatorname{trace}(\hat{\mathbf{V}}_{i(r-1)})$ tanpa tanda invers $-1$. Secara matematis dan dimensional (satuan $\hat{\sigma}^2$ harus sama dengan satuan $\hat{\sigma}^2 \cdot \hat{\sigma}^2 \operatorname{tr}(\hat{\mathbf{V}}_i^{-1})$), suku yang benar mutlak adalah $\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})$ sebagaimana telah dibuktikan di Modul 2 Subtopik 2.3.

4. **Kriteria *Generalized Log-Likelihood* (GLL):**
   Konvergensi MERT dipantau melalui kriteria GLL (`hajjem-2011`, Bagian 2.2, Persamaan (3), hlm. PDF 3):
   $$
   \text{GLL}(f, \mathbf{b}_i \mid \mathbf{y}) = \sum_{i=1}^{n} \left\{ \left[\mathbf{y}_i - f(\mathbf{X}_i) - \mathbf{Z}_i \mathbf{b}_i\right]^\top \mathbf{R}_i^{-1} \left[\mathbf{y}_i - f(\mathbf{X}_i) - \mathbf{Z}_i \mathbf{b}_i\right] + \mathbf{b}_i^\top \mathbf{D}^{-1} \mathbf{b}_i + \log \lvert \mathbf{D} \rvert + \log \lvert \mathbf{R}_i \rvert \right\}
   $$

#### 3.2. Mengapa MERT dan RE-EM *Tree* Bukan EM Sejati

Baik MERT maupun RE-EM *Tree* mengadopsi kerangka iterasi EM, tetapi keduanya **bukan algoritma EM sejati** (*not a true EM algorithm*) (`sela-2012`, Bagian 3.1, hlm. PDF 7). Alasannya bersifat matematis: pada EM klasik untuk LMM (Modul 2), langkah pembaruan komponen *fixed effects* $\hat{\boldsymbol{\beta}}_{(r)}$ memaksimalkan *complete-data log-likelihood* secara eksak (solusi GLS). Sebaliknya, pada MERT dan RE-EM *Tree*, $f(\mathbf{X}_i)$ dibangun menggunakan algoritma pemisahan rekursif *greedy* CART dan *cost-complexity pruning* berbasis *cross-validation* (`rpart`), bukan melalui maksimisasi *log-likelihood* bersama.

Konsekuensinya, sifat **konvergensi monoton** EM klasik ($\ell(\boldsymbol{\theta}^{(r)}) \ge \ell(\boldsymbol{\theta}^{(r-1)})$) tidak lagi dijamin secara teoretis. Khususnya pada pohon tunggal yang sensitif terhadap perubahan kecil pada $\mathbf{y}_i^*$, struktur pohon dapat sedikit berosilasi antar iterasi. Karena itu, pada implementasi MERT di `hajjem-2014` (Bagian 3, hlm. PDF 5), setelah perubahan absolut GLL lebih kecil dari $10^{-4}$, dijalankan $50$ iterasi tambahan lalu dipilih pohon terakhir yang jumlah *leaf node*-nya sama dengan modus selama $50$ iterasi terakhir tersebut.

---

### 4. Prosedur Algoritmik: Perbandingan MERT vs RE-EM *Tree*

#### 4.1. Algoritma MERT (`hajjem-2011`, Bagian 2.2, hlm. PDF 3)

1. **Step 0 (Inisialisasi):** Tetapkan $r = 0$, $\hat{\mathbf{b}}_{i(0)} = \mathbf{0}$ untuk semua $i = 1, \dots, n$, $\hat{\sigma}^2_{(0)} = 1$, dan $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$.
2. **Step 1 (Pembaruan *fixed* dan *random effects*):** Tetapkan $r = r + 1$, lalu lakukan tiga sub-langkah:
   - (i) Hitung respon terkoreksi $\mathbf{y}_{i(r)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r-1)}$ untuk $i = 1, \dots, n$.
   - (ii) Latih satu pohon regresi standar CART (`rpart` dengan *cost-complexity pruning* 1-SE *rule*) pada seluruh $N$ amatan dengan respon $\mathbf{y}_{i(r)}^*$ dan prediktor $\mathbf{X}_i$ untuk memperoleh vektor prediksi $\hat{f}(\mathbf{X}_i)_{(r)}$.
   - (iii) Perbarui *random effects* dengan rumus BLUP:
     $$
     \hat{\mathbf{b}}_{i(r)} = \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1} \left(\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}\right)
     $$
     dengan $\hat{\mathbf{V}}_{i(r-1)} = \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top + \hat{\sigma}^2_{(r-1)} \mathbf{I}_{n_i}$.
3. **Step 2 (Pembaruan komponen ragam):** Hitung residual $\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)} - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r)}$, lalu perbarui $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ dengan rumus M-step pada Bagian 3.1.
4. **Step 3 (Konvergensi):** Ulangi Step 1 dan Step 2 hingga perubahan kriteria GLL memenuhi batas toleransi yang ditetapkan.

#### 4.2. Algoritma RE-EM *Tree* (`sela-2012`, Bagian 3.1, hlm. PDF 7 sampai 8)

1. **Langkah 1 (Inisialisasi):** Tetapkan $\hat{\mathbf{b}}_i = \mathbf{0}$ untuk semua $i = 1, \dots, n$.
2. **Langkah 2 (Iterasi bergantian):** Ulangi sub-langkah (a) dan (b) hingga perubahan *log-likelihood* atau *restricted log-likelihood* lebih kecil dari toleransi (pada `sela-2012` hlm. PDF 8 dipakai $< 0{,}001$):
   - (a) Latih pohon regresi CART (`rpart`, `cp = 0.001`, `minsplit = 20`, *pruning* *10-fold cross-validation* 1-SE *rule*) pada respon terkoreksi $y_{it} - \mathbf{Z}_{it} \hat{\mathbf{b}}_i$ dan prediktor $\mathbf{x}_{it\cdot}$. Bentuk himpunan variabel indikator *leaf node* $I(\mathbf{x}_{it} \in g_p)$ untuk seluruh *leaf node* $g_p$.
   - (b) Fit model LMM penuh $y_{it} = \mathbf{Z}_{it} \mathbf{b}_i + \sum_{p=1}^{P} I(\mathbf{x}_{it} \in g_p) \mu_p + \varepsilon_{it}$ menggunakan **REML** (bawaan utama) atau ML via `nlme::lme` (ECME + Newton-Raphson). Ekstrak estimasi baru $\hat{\mathbf{b}}_i$ dari model tersebut.
3. **Langkah 3 (Penggantian nilai *leaf node*):** Ganti prediksi pada setiap *leaf node* $g_p$ dari pohon terakhir dengan estimasi rata-rata tingkat populasi $\hat{\mu}_p$ yang diperoleh dari LMM pada Langkah 2(b).

#### 4.3. Ringkasan Perbandingan Matematis MERT vs RE-EM *Tree*

| Dimensi Perbandingan | MERT (`hajjem-2011`) | RE-EM *Tree* (`sela-2012`) |
|---|---|---|
| Peran pohon CART | Mengestimasi struktur *split* **sekaligus** nilai prediksi $\hat{f}(\mathbf{X}_i)$ langsung dari rata-rata $\mathbf{y}_i^*$ di tiap *leaf node* | Hanya membentuk partisi indikator *leaf node* $I(\mathbf{x}_{it} \in g_p)$, sedangkan nilai rata-rata *leaf node* $\hat{\mu}_p$ diestimasi ulang lewat LMM |
| Estimasi $\hat{\mathbf{b}}_i$, $\hat{\mathbf{D}}$, $\hat{\mathbf{R}}_i$ | Satu langkah pembaruan EM (ML) secara eksplisit per iterasi | Fit LMM penuh hingga konvergen pada setiap iterasi memakai REML atau ML (`nlme::lme`) |
| Struktur $\mathbf{R}_i$ | Diasumsikan diagonal $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}$ | Boleh non-diagonal (mendukung autokorelasi dalam objek, misalnya AR(1)) |
| Kriteria konvergensi | Perubahan *generalized log-likelihood* (GLL) | Perubahan *restricted log-likelihood* atau *log-likelihood* LMM ($< 0{,}001$) |
| Kelemahan bersama | Berbasis **satu pohon tunggal** (tidak stabil, akurasi kalah dari ansambel) | Berbasis **satu pohon tunggal** (diakui `sela-2012` hlm. PDF 38 sebagai arah pengembangan menuju *bagging*/*random forest*) |

---

### 5. Contoh Numerik Mini: Iterasi MERT dan Perbandingannya dengan RE-EM *Tree*

Tinjau data pendidikan mini terdiri atas $n = 2$ sekolah, masing-masing $n_1 = 2$ dan $n_2 = 2$ siswa ($N = 4$), dengan model *random intercept* ($q = 1$, $\mathbf{Z}_1 = \mathbf{Z}_2 = [1, 1]^\top$) dan satu prediktor status sosial-ekonomi siswa $x_{ij} \in \{-1, +1\}$:
- **Sekolah 1:** siswa $(1,1)$ memiliki $x_{11} = -1, y_{11} = 445$ dan siswa $(1,2)$ memiliki $x_{12} = +1, y_{12} = 500$.
- **Sekolah 2:** siswa $(2,1)$ memiliki $x_{21} = -1, y_{21} = 395$ dan siswa $(2,2)$ memiliki $x_{22} = -1, y_{22} = 405$.

Perhatikan ketidakseimbangan (*confounding*): hanya Sekolah 1 (yang berskor lebih tinggi) yang memiliki siswa pada *leaf node* $g_2 = \{x > 0\}$, sedangkan *leaf node* $g_1 = \{x \le 0\}$ berisi $1$ siswa dari Sekolah 1 dan $2$ siswa dari Sekolah 2.

#### 5.1. Eksekusi MERT Iterasi ke-1 dan Awal Iterasi ke-2

**Step 0 (Inisialisasi):** $r = 0$, $\hat{b}_{1(0)} = 0$, $\hat{b}_{2(0)} = 0$, $\hat{\sigma}^2_{(0)} = 1$, $\hat{D}_{(0)} = 1$.

**Step 1(i): Respon terkoreksi ($r = 1$).**
Rumus umum: $\mathbf{y}_{i(1)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{b}_{i(0)}$.
Pemetaan simbol: $\mathbf{y}_1 = [445, 500]^\top$, $\mathbf{y}_2 = [395, 405]^\top$, $\mathbf{Z}_1 = \mathbf{Z}_2 = [1, 1]^\top$, $\hat{b}_{1(0)} = \hat{b}_{2(0)} = 0$.
Substitusi:
$$
\mathbf{y}_{1(1)}^* = \begin{bmatrix} 445 \\ 500 \end{bmatrix} - \begin{bmatrix} 1 \\ 1 \end{bmatrix}(0) = \begin{bmatrix} 445 \\ 500 \end{bmatrix}, \qquad
\mathbf{y}_{2(1)}^* = \begin{bmatrix} 395 \\ 405 \end{bmatrix} - \begin{bmatrix} 1 \\ 1 \end{bmatrix}(0) = \begin{bmatrix} 395 \\ 405 \end{bmatrix}
$$

**Step 1(ii): Prediksi pohon CART ($r = 1$).**
Dengan *split* tunggal $x_{ij} \le 0$ ($g_1$) melawan $x_{ij} > 0$ ($g_2$), rumus rata-rata *leaf node* adalah $\bar{y}_{g_p}^* = \frac{1}{\lvert g_p \rvert} \sum_{(i,j) \in g_p} y_{ij(1)}^*$.
Pemetaan simbol: $g_1 = \{(1,1), (2,1), (2,2)\}$ ($\lvert g_1 \rvert = 3$) dan $g_2 = \{(1,2)\}$ ($\lvert g_2 \rvert = 1$).
Substitusi:
$$
\bar{y}_{g_1(1)}^* = \frac{445 + 395 + 405}{3} = \frac{1.245}{3} = 415, \qquad
\bar{y}_{g_2(1)}^* = \frac{500}{1} = 500
$$
Sehingga vektor prediksi pohon adalah $\hat{f}(\mathbf{X}_1)_{(1)} = [415, 500]^\top$ dan $\hat{f}(\mathbf{X}_2)_{(1)} = [415, 415]^\top$.

**Step 1(iii): Pembaruan BLUP $\hat{b}_{i(1)}$.**
Rumus umum matriks kovarians dan inversnya untuk $n_i = 2$:
$$
\hat{\mathbf{V}}_{i(0)} = \mathbf{Z}_i \hat{D}_{(0)} \mathbf{Z}_i^\top + \hat{\sigma}^2_{(0)} \mathbf{I}_2, \qquad
\hat{b}_{i(1)} = \hat{D}_{(0)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} \left(\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(1)}\right)
$$
Pemetaan simbol: $\hat{D}_{(0)} = 1$, $\hat{\sigma}^2_{(0)} = 1$, $\mathbf{Z}_i \mathbf{Z}_i^\top = \mathbf{J}_2$ (matriks $2 \times 2$ berisi angka $1$).
Substitusi untuk $\hat{\mathbf{V}}_{i(0)}$ dan inversnya (menggunakan invers matriks $2 \times 2$, $\begin{bmatrix} a & b \\ c & d \end{bmatrix}^{-1} = \frac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$):
$$
\hat{\mathbf{V}}_{i(0)} = \begin{bmatrix} 1 & 1 \\ 1 & 1 \end{bmatrix}(1) + (1)\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 2 & 1 \\ 1 & 2 \end{bmatrix}
\implies
\hat{\mathbf{V}}_{i(0)}^{-1} = \frac{1}{2(2) - 1(1)} \begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix} = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}
$$
Hitung faktor bobot baris $\hat{D}_{(0)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1}$:
$$
\hat{D}_{(0)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} = (1)\begin{bmatrix} 1 & 1 \end{bmatrix} \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix} = \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix}
$$
Hitung sisaan *fixed effects* $\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(1)}$ lalu substitusikan:
$$
\mathbf{y}_1 - \hat{f}(\mathbf{X}_1)_{(1)} = \begin{bmatrix} 445 - 415 \\ 500 - 500 \end{bmatrix} = \begin{bmatrix} 30 \\ 0 \end{bmatrix}, \qquad
\mathbf{y}_2 - \hat{f}(\mathbf{X}_2)_{(1)} = \begin{bmatrix} 395 - 415 \\ 405 - 415 \end{bmatrix} = \begin{bmatrix} -20 \\ -10 \end{bmatrix}
$$
$$
\hat{b}_{1(1)} = \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix}\begin{bmatrix} 30 \\ 0 \end{bmatrix} = \frac{30 + 0}{3} = 10, \qquad
\hat{b}_{2(1)} = \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix}\begin{bmatrix} -20 \\ -10 \end{bmatrix} = \frac{-20 - 10}{3} = -10
$$

**Step 2: Pembaruan $\hat{\sigma}^2_{(1)}$ dan $\hat{D}_{(1)}$.**
Pertama, hitung vektor residual $\hat{\boldsymbol{\epsilon}}_{i(1)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(1)} - \mathbf{Z}_i \hat{b}_{i(1)}$:
$$
\hat{\boldsymbol{\epsilon}}_{1(1)} = \begin{bmatrix} 30 \\ 0 \end{bmatrix} - \begin{bmatrix} 1 \\ 1 \end{bmatrix}(10) = \begin{bmatrix} 20 \\ -10 \end{bmatrix}, \qquad
\hat{\boldsymbol{\epsilon}}_{2(1)} = \begin{bmatrix} -20 \\ -10 \end{bmatrix} - \begin{bmatrix} 1 \\ 1 \end{bmatrix}(-10) = \begin{bmatrix} -10 \\ 0 \end{bmatrix}
$$
Sehingga $\hat{\boldsymbol{\epsilon}}_{1(1)}^\top \hat{\boldsymbol{\epsilon}}_{1(1)} = 20^2 + (-10)^2 = 500$ dan $\hat{\boldsymbol{\epsilon}}_{2(1)}^\top \hat{\boldsymbol{\epsilon}}_{2(1)} = (-10)^2 + 0^2 = 100$.

Hitung dua suku koreksi E-step (identik untuk kedua sekolah karena $n_1 = n_2 = 2$):
- Suku *trace* untuk $\hat{\sigma}^2$: $\operatorname{tr}(\hat{\mathbf{V}}_{i(0)}^{-1}) = \frac{2}{3} + \frac{2}{3} = \frac{4}{3}$, sehingga $\hat{\sigma}^2_{(0)}[n_i - \hat{\sigma}^2_{(0)} \operatorname{tr}(\hat{\mathbf{V}}_{i(0)}^{-1})] = 1 \cdot [2 - 1 \cdot \frac{4}{3}] = \frac{2}{3}$.
- Ragam bersyarat untuk $\hat{D}$: $\hat{D}_{(0)} - \hat{D}_{(0)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} \mathbf{Z}_i \hat{D}_{(0)} = 1 - \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix}\begin{bmatrix} 1 \\ 1 \end{bmatrix}(1) = 1 - \frac{2}{3} = \frac{1}{3}$.

Substitusi ke rumus M-step dengan $N = 4$ dan $n = 2$:
$$
\hat{\sigma}^2_{(1)} = \frac{1}{4}\left[\left(500 + \frac{2}{3}\right) + \left(100 + \frac{2}{3}\right)\right] = \frac{600 + \frac{4}{3}}{4} = 150 + \frac{1}{3} \approx 150{,}33
$$
$$
\hat{D}_{(1)} = \frac{1}{2}\left[\left(10^2 + \frac{1}{3}\right) + \left((-10)^2 + \frac{1}{3}\right)\right] = \frac{200 + \frac{2}{3}}{2} = 100 + \frac{1}{3} \approx 100{,}33
$$

**Efek iterasi pada awal Iterasi ke-2 ($r = 2$):**
Sekarang respon dikoreksi dengan $\hat{b}_{1(1)} = +10$ dan $\hat{b}_{2(1)} = -10$:
$$
\mathbf{y}_{1(2)}^* = \begin{bmatrix} 445 - 10 \\ 500 - 10 \end{bmatrix} = \begin{bmatrix} 435 \\ 490 \end{bmatrix}, \qquad
\mathbf{y}_{2(2)}^* = \begin{bmatrix} 395 - (-10) \\ 405 - (-10) \end{bmatrix} = \begin{bmatrix} 405 \\ 415 \end{bmatrix}
$$
Rata-rata *leaf node* pohon CART berubah menjadi:
$$
\bar{y}_{g_1(2)}^* = \frac{435 + 405 + 415}{3} = 418{,}33, \qquad
\bar{y}_{g_2(2)}^* = \frac{490}{1} = 490{,}00
$$
Terlihat jelas bahwa pada Iterasi 1, $\bar{y}_{g_2(1)}^* = 500$ terlalu tinggi (tercampur efek positif Sekolah 1) dan $\bar{y}_{g_1(1)}^* = 415$ terlalu rendah (tertarik efek negatif Sekolah 2). Setelah komponen acak dikurangkan, jarak semu antar *leaf node* mengecil dari $85{,}00$ menjadi $71{,}67$.

#### 5.2. Perbandingan dengan Langkah 2(b) RE-EM *Tree*

Pada **RE-EM *Tree*** (`sela-2012`), alih-alih memakai rata-rata mentah $\bar{y}_{g_1}^* = 415$ dan $\bar{y}_{g_2}^* = 500$, partisi pohon diubah menjadi matriks indikator $\mathbf{M}_1 = \mathbf{I}_2$ dan $\mathbf{M}_2 = \begin{bmatrix} 1 & 0 \\ 1 & 0 \end{bmatrix}$ lalu diselesaikan dengan GLS/LMM. Sebagai ilustrasi mekanismenya pada matriks $\hat{\mathbf{V}}_{i(0)}^{-1} = \frac{1}{3}\begin{bmatrix} 2 & -1 \\ -1 & 2 \end{bmatrix}$ yang sama:

Rumus umum GLS untuk vektor rata-rata *leaf node* $\boldsymbol{\mu} = [\mu_1, \mu_2]^\top$:
$$
\hat{\boldsymbol{\mu}}_{\text{GLS}} = \left(\sum_{i=1}^{2} \mathbf{M}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} \mathbf{M}_i\right)^{-1} \left(\sum_{i=1}^{2} \mathbf{M}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} \mathbf{y}_i\right)
$$
Dengan substitusi matriks $\mathbf{M}_1, \mathbf{M}_2, \hat{\mathbf{V}}_{i(0)}^{-1}, \mathbf{y}_1, \mathbf{y}_2$, diperoleh:
$$
\hat{\boldsymbol{\mu}}_{\text{GLS}} = \begin{bmatrix} 419{,}29 \\ 487{,}14 \end{bmatrix}, \qquad
\hat{b}_{1,\text{GLS}} = +12{,}86, \qquad
\hat{b}_{2,\text{GLS}} = -12{,}86
$$
Hasil ini memperlihatkan perbedaan konseptual yang tajam: RE-EM *Tree* langsung menghilangkan sebagian besar bias *confounding* klaster pada nilai *leaf node* di dalam satu kali pemanggilan LMM, sedangkan MERT mengoreksinya secara bertahap melalui pembaruan $\mathbf{y}_i^*$ lintas iterasi.

---

### 6. Koneksi ke Skripsi (Jembatan Menuju MERF pada Data PISA 2025)

1. **Mengapa MERT dan RE-EM *Tree* menjadi fondasi wajib di Bab 2 skripsi:** algoritma MERF (`hajjem-2014`) yang dipakai pada skripsi ini mewarisi **secara persis** struktur Step 0 sampai Step 3 dari MERT (`hajjem-2011`), termasuk persamaan respon terkoreksi $\mathbf{y}_i^*$, BLUP $\hat{\mathbf{b}}_i$, pembaruan $\hat{\sigma}^2$ dan $\hat{\mathbf{D}}$, serta kriteria GLL.
2. **Alasan metodologis beralih dari MERT/RE-EM *Tree* ke MERF:** pada data PISA 2025 dengan puluhan variabel prediktor siswa dan sekolah, pohon tunggal CART di dalam MERT maupun RE-EM *Tree* memiliki ragam estimasi tinggi (tidak stabil antar iterasi) dan kalah akurat dibandingkan ansambel pohon (`hajjem-2011`, hlm. PDF 9, dan `sela-2012`, hlm. PDF 38). Subtopik 4.2 akan membedah bagaimana `hajjem-2014` mengganti pohon tunggal ini dengan *random forest* plus prediksi *out-of-bag* (OOB) untuk melahirkan MERF.

---

## Latihan Cek Pemahaman

1. **Perbedaan struktural MERT vs RE-EM *Tree*:** Pada data PISA 2025, misalkan pohon CART menghasilkan $P = 12$ *leaf node* pada iterasi ke-$r$. Jelaskan secara singkat bagaimana **MERT** (`hajjem-2011`) dan **RE-EM *Tree*** (`sela-2012`) memperlakukan ke-$12$ *leaf node* tersebut secara berbeda ketika memperbarui $\hat{\mathbf{b}}_i$ dan nilai prediksi *fixed effects*.
2. **Konsekuensi bukan EM sejati dan ketidakstabilan pohon tunggal:** Mengapa `sela-2012` menegaskan bahwa RE-EM *Tree* (dan hal yang sama berlaku untuk MERT) bukan algoritma EM sejati, dan masalah praktis apa yang dapat muncul pada nilai GLL atau struktur pohon selama iterasi berlangsung?

---

#### Pembahasan Latihan (Subtopik 4.1)

1. **Perbedaan perlakuan $P = 12$ *leaf node* pada MERT vs RE-EM *Tree*:**
   - **Pada MERT (`hajjem-2011`, Bagian 2.2, hlm. PDF 3):** pohon CART langsung menghasilkan vektor nilai dugaan *fixed effects* $\hat{f}(\mathbf{X}_i)_{(r)}$ berupa rata-rata respon terkoreksi $\bar{y}_{g_p}^*$ di masing-masing dari ke-$12$ *leaf node*. Nilai $\hat{f}(\mathbf{X}_i)_{(r)}$ tersebut langsung dikurangkan dari $\mathbf{y}_i$ untuk memperbarui BLUP $\hat{\mathbf{b}}_{i(r)} = \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1} (\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)})$ melalui satu langkah pembaruan EM eksplisit, tanpa mengestimasi ulang rata-rata *leaf node* melalui LMM.
   - **Pada RE-EM *Tree* (`sela-2012`, Bagian 3.1, hlm. PDF 7):** pohon CART hanya dipakai untuk membentuk partisi $12$ variabel indikator keanggotaan *leaf node* $I(\mathbf{x}_{ij} \in g_p)$ ($p = 1, \dots, 12$) yang disusun menjadi matriks desain $\mathbf{M}_i \in \{0, 1\}^{n_i \times 12}$. Nilai rata-rata mentah pohon tidak dipakai. Sebagai gantinya, RE-EM *Tree* menjalankan LMM penuh $\mathbf{y}_i = \mathbf{M}_i \boldsymbol{\mu} + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i$ (dengan REML atau ML) untuk mengestimasi rata-rata tingkat populasi $\hat{\boldsymbol{\mu}} \in \mathbb{R}^{12 \times 1}$ dan *random effects* $\hat{\mathbf{b}}_i$ secara serentak. Pada akhir iterasi, nilai prediksi di ke-$12$ *leaf node* diganti dengan $\hat{\mu}_1, \dots, \hat{\mu}_{12}$.

2. **Mengapa bukan EM sejati dan dampak praktisnya:**
   - Pada algoritma EM klasik untuk LMM (Modul 2), pembaruan *fixed effects* $\hat{\boldsymbol{\beta}}_{(r)}$ merupakan solusi eksak yang memaksimalkan *complete-data log-likelihood*. Sebaliknya, pada MERT maupun RE-EM *Tree*, komponen $f(\mathbf{X}_i)$ dibangun menggunakan pemisahan rekursif *greedy* CART dan *cost-complexity pruning* berbasis *cross-validation*, bukan maksimisasi *likelihood* bersama (`sela-2012`, Bagian 3.1, hlm. PDF 7).
   - Akibatnya, sifat konvergensi monoton EM klasik tidak dijamin secara matematis. Secara praktis, nilai kriteria GLL dapat berfluktuasi naik turun tipis dan struktur pohon tunggal dapat berosilasi (berubah jumlah atau titik *split*-nya) antar iterasi. Inilah sebabnya `hajjem-2014` (Bagian 3, hlm. PDF 5) menerapkan aturan pengaman pada MERT berupa minimum $50$ iterasi serta $50$ iterasi tambahan setelah kriteria GLL terpenuhi untuk memilih pohon dengan jumlah *leaf node* paling sering muncul (modus).

