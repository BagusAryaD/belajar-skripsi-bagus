# Modul 1: Subtopik 1.3 (Estimasi GLS, BLUP, dan Efek *Shrinkage*)

## 1. Konteks dan Definisi Formal

Setelah mendefinisikan struktur model LMM dan komponen ragam $(\mathbf{D}, \sigma^2)$ pada Subtopik 1.1 dan 1.2, pertanyaan berikutnya adalah bagaimana cara menduga parameter *fixed effects* $\boldsymbol{\beta}$ dan memprediksi *random effects* $\mathbf{b}_i$ untuk masing-masing sekolah $i = 1, \dots, M$ ketika $(\mathbf{D}, \sigma^2)$ diketahui.

Berdasarkan sumber utama `demidenko-2013` (Bab 2 Bagian 2.2.4, hlm. PDF 80, dan Bab 3 Bagian 3.7, hlm. PDF 175–178), terdapat dua hasil fundamental dalam LMM:

1. **Estimator *Generalized Least Squares* (GLS) untuk $\boldsymbol{\beta}$:** ketika matriks kovarians marginal $\mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$ diketahui, fungsi *log-likelihood* dimaksimumkan oleh estimator GLS (`demidenko-2013`, Bab 2 Bagian 2.2.4, Persamaan 2.28, hlm. PDF 80).
2. ***Best Linear Unbiased Predictor* (BLUP) untuk $\mathbf{b}_i$:** karena $\mathbf{b}_i$ adalah vektor acak dan bukan parameter tetap, $\mathbf{b}_i$ tidak diestimasi melainkan diprediksi menggunakan prediktor linear tak bias terbaik (BLUP) yang nilainya setara dengan ekspektasi bersyarat $\mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]$ (`demidenko-2013`, Bab 3 Bagian 3.7, Persamaan 3.51, hlm. PDF 175–176).

> [!NOTE] Konvensi Notasi
> Pada `demidenko-2013` (Bab 2 Bagian 2.2.1–2.2.3, hlm. PDF 75–79), matriks ragam *random effects* diskalakan oleh $\sigma^2$, yaitu $\mathbf{D}_{\text{dem}} = \sigma^{-2}\mathbf{D}$, sehingga $\mathbf{V}_{i,\text{dem}} = \mathbf{I}_{n_i} + \mathbf{Z}_i \mathbf{D}_{\text{dem}} \mathbf{Z}_i^\top = \sigma^{-2}\mathbf{V}_i$. Dalam catatan ini, kita mempertahankan notasi tak terskala $\mathbf{D} = \operatorname{Cov}(\mathbf{b}_i)$ dan $\mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$ agar selaras dengan notasi MERF dan skripsi. Kedua bentuk tersebut menghasilkan rumus $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ dan $\hat{\mathbf{b}}_i$ yang identik secara aljabar.

---

## 2. Estimator GLS untuk *Fixed Effects* ($\hat{\boldsymbol{\beta}}_{\text{GLS}}$)

### 2.1 Rumus Umum dan Struktur Matriks

Pada Subtopik 0.1, kita telah menurunkan estimator GLS untuk model umum $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\varepsilon}^*$ dengan $\operatorname{Cov}(\boldsymbol{\varepsilon}^*) = \mathbf{V}$. Karena pada LMM matriks $\mathbf{V} = \operatorname{diag}(\mathbf{V}_1, \mathbf{V}_2, \dots, \mathbf{V}_M)$ berbentuk blok-diagonal antarsekolah yang saling independen (`demidenko-2013`, Bab 2 Bagian 2.2.1, hlm. PDF 76), invers $\mathbf{V}^{-1}$ juga berbentuk blok-diagonal $\operatorname{diag}(\mathbf{V}_1^{-1}, \dots, \mathbf{V}_M^{-1})$. Akibatnya, perkalian matriks besar berukuran $N \times N$ terurai menjadi penjumlahan $M$ matriks per sekolah (`demidenko-2013`, Bab 2 Bagian 2.2.4, Persamaan 2.28, hlm. PDF 80):

$$
\hat{\boldsymbol{\beta}}_{\text{GLS}} = \left( \sum_{i=1}^{M} \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{X}_i \right)^{-1} \left( \sum_{i=1}^{M} \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{y}_i \right)
$$

Keterangan simbol dan dimensi:
- $\hat{\boldsymbol{\beta}}_{\text{GLS}} \in \mathbb{R}^{p \times 1}$: vektor dugaan parameter *fixed effects*.
- $\mathbf{X}_i \in \mathbb{R}^{n_i \times p}$: matriks desain prediktor *fixed effects* untuk sekolah ke-$i$.
- $\mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i} \in \mathbb{R}^{n_i \times n_i}$: matriks kovarians marginal vektor respon sekolah ke-$i$.
- $\mathbf{y}_i \in \mathbb{R}^{n_i \times 1}$: vektor respon siswa pada sekolah ke-$i$.

Sebagai ilustrasi mini untuk $M = 2$ sekolah, misalkan sekolah 1 memiliki $n_1 = 2$ siswa dan sekolah 2 memiliki $n_2 = 2$ siswa, dengan $p = 2$ (intersep dan satu prediktor $x_{ij}$). Struktur penjumlahan $\sum_{i=1}^{2} \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{X}_i$ terlihat sebagai berikut:

$$
\mathbf{X}_i = \begin{bmatrix} 1 & x_{i1} \\ 1 & x_{i2} \end{bmatrix}_{2 \times 2}, \quad
\mathbf{V}_i^{-1} = \begin{bmatrix} v^{11}_i & v^{12}_i \\ v^{21}_i & v^{22}_i \end{bmatrix}_{2 \times 2}, \quad
\mathbf{X}_1^\top \mathbf{V}_1^{-1} \mathbf{X}_1 + \mathbf{X}_2^\top \mathbf{V}_2^{-1} \mathbf{X}_2 = \mathbf{A}_{2 \times 2}
$$

Meskipun jumlah siswa total $N = n_1 + \dots + n_M$ bisa mencapai belasan ribu, ukuran matriks $\mathbf{A}$ yang harus diinverskan di luar penjumlahan tetaplah $p \times p$ (hanya sebanyak jumlah prediktor *fixed effects*).

### 2.2 Reduksi Dimensi (Identitas Woodbury) pada $\mathbf{V}_i^{-1}$

Menghitung $\mathbf{V}_i^{-1}$ secara langsung memerlukan invers matriks berukuran $n_i \times n_i$ untuk setiap sekolah. Jika satu sekolah memiliki $n_i = 50$ siswa, kita harus menginverskan matriks $50 \times 50$ sebanyak $M$ kali. Untuk menghindari beban komputasi ini, `demidenko-2013` (Bab 2 Bagian 2.2.3, Persamaan 2.21, hlm. PDF 79) menggunakan rumus reduksi dimensi (*dimension-reduction formula* atau identitas matriks Woodbury):

$$
\mathbf{V}_i^{-1} = \left( \sigma^2 \mathbf{I}_{n_i} + \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top \right)^{-1} = \frac{1}{\sigma^2} \left[ \mathbf{I}_{n_i} - \mathbf{Z}_i \left( \sigma^2 \mathbf{D}^{-1} + \mathbf{Z}_i^\top \mathbf{Z}_i \right)^{-1} \mathbf{Z}_i^\top \right]
$$

Atau dalam bentuk yang tidak mensyaratkan invers $\mathbf{D}^{-1}$ (tetap berlaku bahkan jika $\mathbf{D}$ singular):

$$
\mathbf{V}_i^{-1} = \frac{1}{\sigma^2} \left[ \mathbf{I}_{n_i} - \mathbf{Z}_i \mathbf{D} \left( \sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \right)^{-1} \mathbf{Z}_i^\top \right]
$$

**Asal-usul sifat matriks (verifikasi identitas reduksi dimensi):**
Identitas di atas terbukti dengan mengalikan langsung $\mathbf{V}_i = \sigma^2 \mathbf{I}_{n_i} + \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top$ dengan ruas kanan. Misalkan $\mathbf{M}_i = \sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D}$. Kalikan kedua matriks:

$$
\begin{aligned}
\mathbf{V}_i \cdot \frac{1}{\sigma^2} \left( \mathbf{I}_{n_i} - \mathbf{Z}_i \mathbf{D} \mathbf{M}_i^{-1} \mathbf{Z}_i^\top \right)
&= \frac{1}{\sigma^2} \left( \sigma^2 \mathbf{I}_{n_i} + \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top \right) \left( \mathbf{I}_{n_i} - \mathbf{Z}_i \mathbf{D} \mathbf{M}_i^{-1} \mathbf{Z}_i^\top \right) \\
&= \mathbf{I}_{n_i} + \frac{1}{\sigma^2} \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top - \mathbf{Z}_i \mathbf{D} \mathbf{M}_i^{-1} \mathbf{Z}_i^\top - \frac{1}{\sigma^2} \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \mathbf{M}_i^{-1} \mathbf{Z}_i^\top \\
&= \mathbf{I}_{n_i} + \frac{1}{\sigma^2} \mathbf{Z}_i \mathbf{D} \left[ \mathbf{I}_q - \left( \sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \right) \mathbf{M}_i^{-1} \right] \mathbf{Z}_i^\top
\end{aligned}
$$

- *Sifat distributif perkalian matriks dan penyatuan faktor*: suku $-\mathbf{Z}_i \mathbf{D} \mathbf{M}_i^{-1} \mathbf{Z}_i^\top$ ditulis sebagai $-\frac{1}{\sigma^2} \mathbf{Z}_i \mathbf{D} (\sigma^2 \mathbf{I}_q) \mathbf{M}_i^{-1} \mathbf{Z}_i^\top$ agar bisa digabung dengan suku terakhir.

Karena $\sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} = \mathbf{M}_i$, maka $\mathbf{M}_i \mathbf{M}_i^{-1} = \mathbf{I}_q$, sehingga ekspresi di dalam kurung siku menjadi $\mathbf{I}_q - \mathbf{I}_q = \mathbf{0}$. Hasil akhirnya tepat sama dengan $\mathbf{I}_{n_i}$. Keuntungan praktisnya sangat besar (`demidenko-2013`, Bab 2 Bagian 2.2.5, Persamaan 2.47, hlm. PDF 85): alih-alih menginverskan matriks $n_i \times n_i$, kita hanya menginverskan matriks $\mathbf{M}_i$ berukuran $q \times q$ (misalnya $1 \times 1$ pada model *random intercept*).

### 2.3 Dua Kasus Batas Estimator GLS

`demidenko-2013` (Bab 2 Bagian 2.2.4, Persamaan 2.29–2.31, hlm. PDF 80–81) menunjukkan dua kondisi ekstrem untuk $\hat{\boldsymbol{\beta}}_{\text{GLS}}$:

1. **Saat $\mathbf{D} = \mathbf{0}$ (tidak ada variasi antarsekolah):** $\mathbf{V}_i = \sigma^2 \mathbf{I}_{n_i}$, sehingga $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ menyusut menjadi estimator *Ordinary Least Squares* (OLS):
   $$
   \hat{\boldsymbol{\beta}}_{\text{OLS}} = \left( \sum_{i=1}^{M} \mathbf{X}_i^\top \mathbf{X}_i \right)^{-1} \left( \sum_{i=1}^{M} \mathbf{X}_i^\top \mathbf{y}_i \right)
   $$
2. **Saat ragam *random effects* menuju tak hingga ($\mathbf{D} = d \mathbf{I}_q$ dengan $d \to \infty$):** proyeksi $\mathbf{I}_{n_i} - \mathbf{Z}_i (\mathbf{Z}_i^\top \mathbf{Z}_i)^+ \mathbf{Z}_i^\top$ menghilangkan seluruh variasi yang sejajar dengan $\mathbf{Z}_i$, sehingga $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ menyusut menjadi estimator *fixed effects* (seperti memasang variabel *dummy* untuk setiap sekolah pada Subtopik 1.1).

---

## 3. Penurunan BLUP $\hat{\mathbf{b}}_i$ untuk *Random Effects*

Bagaimana cara memprediksi vektor $\mathbf{b}_i \in \mathbb{R}^{q \times 1}$ untuk sekolah tertentu ke-$i$? Terdapat dua jalur penurunan matematis yang sama-sama menghasilkan rumus BLUP (`demidenko-2013`, Bab 3 Bagian 3.7, hlm. PDF 175–178).

### 3.1 Jalur A: Ekspektasi Bersyarat (*Posterior Mean*) pada Normal Multivariat

Asumsikan $\boldsymbol{\beta}$, $\mathbf{D}$, dan $\sigma^2$ diketahui terlebih dahulu (`demidenko-2013`, Bab 3 Bagian 3.7, hlm. PDF 175–176). Ingat kembali bahwa dalam LMM:

$$
\mathbf{b}_i \sim \mathcal{N}_q(\mathbf{0}, \mathbf{D}), \quad \boldsymbol{\epsilon}_i \sim \mathcal{N}_{n_i}(\mathbf{0}, \sigma^2 \mathbf{I}_{n_i}), \quad \mathbf{b}_i \perp \boldsymbol{\epsilon}_i
$$

Dengan $\mathbf{y}_i = \mathbf{X}_i \boldsymbol{\beta} + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i$, vektor gabungan $(\mathbf{b}_i^\top, \mathbf{y}_i^\top)^\top$ berdistribusi normal multivariat. Pertama, kita hitung rata-rata masing-masing dan kovarians silangnya langkah demi langkah:

$$
\begin{aligned}
\mathbb{E}[\mathbf{b}_i] &= \mathbf{0}_{q \times 1} \\
\mathbb{E}[\mathbf{y}_i] &= \mathbb{E}[\mathbf{X}_i \boldsymbol{\beta} + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i] = \mathbf{X}_i \boldsymbol{\beta} + \mathbf{Z}_i \mathbb{E}[\mathbf{b}_i] + \mathbb{E}[\boldsymbol{\epsilon}_i] = \mathbf{X}_i \boldsymbol{\beta}
\end{aligned}
$$

- *Sifat linearitas ekspektasi*: $\mathbb{E}[\mathbf{A}\mathbf{u} + \mathbf{c}] = \mathbf{A}\mathbb{E}[\mathbf{u}] + \mathbf{c}$ dengan $\mathbf{X}_i \boldsymbol{\beta}$ konstan.

Selanjutnya, hitung kovarians silang $\operatorname{Cov}(\mathbf{b}_i, \mathbf{y}_i) \in \mathbb{R}^{q \times n_i}$:

$$
\begin{aligned}
\operatorname{Cov}(\mathbf{b}_i, \mathbf{y}_i)
&= \operatorname{Cov}(\mathbf{b}_i, \mathbf{X}_i \boldsymbol{\beta} + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i) \\
&= \operatorname{Cov}(\mathbf{b}_i, \mathbf{X}_i \boldsymbol{\beta}) + \operatorname{Cov}(\mathbf{b}_i, \mathbf{Z}_i \mathbf{b}_i) + \operatorname{Cov}(\mathbf{b}_i, \boldsymbol{\epsilon}_i)
\end{aligned}
$$

- *Sifat bilinearitas kovarians*: $\operatorname{Cov}(\mathbf{u}, \mathbf{v} + \mathbf{w}) = \operatorname{Cov}(\mathbf{u}, \mathbf{v}) + \operatorname{Cov}(\mathbf{u}, \mathbf{w})$.

Tiga suku tersebut disederhanakan sebagai berikut:
- $\operatorname{Cov}(\mathbf{b}_i, \mathbf{X}_i \boldsymbol{\beta}) = \mathbf{0}_{q \times n_i}$, karena *sifat kovarians dengan konstanta* ($\operatorname{Cov}(\mathbf{u}, \mathbf{c}) = \mathbf{0}$).
- $\operatorname{Cov}(\mathbf{b}_i, \mathbf{Z}_i \mathbf{b}_i) = \operatorname{Cov}(\mathbf{b}_i, \mathbf{b}_i) \mathbf{Z}_i^\top = \mathbf{D} \mathbf{Z}_i^\top$, karena *sifat transformasi linear pada argumen kedua kovarians* ($\operatorname{Cov}(\mathbf{u}, \mathbf{A}\mathbf{v}) = \operatorname{Cov}(\mathbf{u}, \mathbf{v})\mathbf{A}^\top$).
- $\operatorname{Cov}(\mathbf{b}_i, \boldsymbol{\epsilon}_i) = \mathbf{0}_{q \times n_i}$, karena asumsi independensi $\mathbf{b}_i \perp \boldsymbol{\epsilon}_i$.

Sehingga diperoleh $\operatorname{Cov}(\mathbf{b}_i, \mathbf{y}_i) = \mathbf{D} \mathbf{Z}_i^\top$.

Sekarang gunakan teorema ekspektasi bersyarat distribusi normal multivariat yang telah kita turunkan pada Subtopik 0.2 (dengan $\mathbf{u} = \mathbf{b}_i$ dan $\mathbf{v} = \mathbf{y}_i$):

$$
\mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i] = \mathbb{E}[\mathbf{b}_i] + \operatorname{Cov}(\mathbf{b}_i, \mathbf{y}_i) \left[\operatorname{Cov}(\mathbf{y}_i)\right]^{-1} \left(\mathbf{y}_i - \mathbb{E}[\mathbf{y}_i]\right)
$$

Substitusikan $\mathbb{E}[\mathbf{b}_i] = \mathbf{0}$, $\operatorname{Cov}(\mathbf{b}_i, \mathbf{y}_i) = \mathbf{D} \mathbf{Z}_i^\top$, $\operatorname{Cov}(\mathbf{y}_i) = \mathbf{V}_i$, $\mathbb{E}[\mathbf{y}_i] = \mathbf{X}_i \boldsymbol{\beta}$, dan ganti $\boldsymbol{\beta}$ dengan estimator GLS $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ (`demidenko-2013`, Bab 3 Bagian 3.7, Persamaan 3.51, hlm. PDF 176):

$$
\hat{\mathbf{b}}_i = \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1} \left( \mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}} \right)
$$

Keterangan simbol dan dimensi:
- $\hat{\mathbf{b}}_i \in \mathbb{R}^{q \times 1}$: prediksi BLUP *random effects* untuk sekolah ke-$i$.
- $\mathbf{D} \in \mathbb{R}^{q \times q}$: matriks kovarians *random effects*.
- $\mathbf{Z}_i^\top \in \mathbb{R}^{q \times n_i}$: transpos matriks desain *random effects* sekolah ke-$i$.
- $\mathbf{V}_i^{-1} \in \mathbb{R}^{n_i \times n_i}$: invers matriks kovarians marginal sekolah ke-$i$.
- $\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}} \in \mathbb{R}^{n_i \times 1}$: vektor residual *fixed effects* sekolah ke-$i$.

Dengan menerapkan kembali identitas reduksi dimensi pada $\mathbf{Z}_i^\top \mathbf{V}_i^{-1}$ (`demidenko-2013`, Bab 3 Bagian 3.7, Persamaan 3.52, hlm. PDF 176):

$$
\begin{aligned}
\mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1}
&= \mathbf{D} \mathbf{Z}_i^\top \frac{1}{\sigma^2} \left[ \mathbf{I}_{n_i} - \mathbf{Z}_i \mathbf{D} \left( \sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \right)^{-1} \mathbf{Z}_i^\top \right] \\
&= \frac{1}{\sigma^2} \mathbf{D} \left[ \mathbf{I}_q - \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \left( \sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \right)^{-1} \right] \mathbf{Z}_i^\top \\
&= \frac{1}{\sigma^2} \mathbf{D} \left[ \left( \sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} - \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \right) \left( \sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \right)^{-1} \right] \mathbf{Z}_i^\top \\
&= \mathbf{D} \left( \sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \right)^{-1} \mathbf{Z}_i^\top
\end{aligned}
$$

- *Sifat penyamaan faktor invers kanan*: $\mathbf{I}_q = (\sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D})(\sigma^2 \mathbf{I}_q + \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D})^{-1}$, sehingga kedua suku di dalam kurung siku dapat digabung.

Jika $\mathbf{D}$ tak singular ($\mathbf{D}^{-1}$ ada), kita dapat memindahkan $\mathbf{D}$ ke dalam kurung invers menggunakan sifat $(\mathbf{A}\mathbf{B})^{-1} = \mathbf{B}^{-1}\mathbf{A}^{-1}$, atau $\mathbf{D}\mathbf{M}^{-1} = (\mathbf{M}\mathbf{D}^{-1})^{-1}$:

$$
\hat{\mathbf{b}}_i = \left( \mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1} \right)^{-1} \mathbf{Z}_i^\top \left( \mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}} \right)
$$

### 3.2 Jalur B: *Penalized Least Squares* (*Ridge Penalty*) dan Makna BLUP

`demidenko-2013` (Bab 3 Bagian 3.7, Persamaan 3.54, hlm. PDF 177) menunjukkan bahwa pasangan $(\hat{\boldsymbol{\beta}}_{\text{GLS}}, \{\hat{\mathbf{b}}_i\})$ juga merupakan solusi dari masalah optimasi kuadrat terkecil berpenalti (*penalized least squares*):

$$
\min_{\boldsymbol{\beta}, \{\mathbf{b}_i\}} \sum_{i=1}^{M} \left[ \frac{1}{\sigma^2} \left\| \mathbf{y}_i - \mathbf{X}_i \boldsymbol{\beta} - \mathbf{Z}_i \mathbf{b}_i \right\|^2 + \mathbf{b}_i^\top \mathbf{D}^{-1} \mathbf{b}_i \right]
$$

Perhatikan struktur fungsi objektif di atas. Suku pertama mengukur kesalahan kuadrat prediksi di dalam sekolah (dibobot $1/\sigma^2$), sedangkan suku kedua $\mathbf{b}_i^\top \mathbf{D}^{-1} \mathbf{b}_i$ adalah **penalti *ridge*** yang menghukum nilai $\mathbf{b}_i$ yang terlalu jauh dari $\mathbf{0}$!

Untuk mencari $\hat{\mathbf{b}}_i$ saat $\boldsymbol{\beta}$ tetap, turunkan fungsi objektif untuk sekolah ke-$i$ terhadap $\mathbf{b}_i$ dan samakan dengan nol. Misalkan $\mathbf{e}_i = \mathbf{y}_i - \mathbf{X}_i \boldsymbol{\beta}$:

$$
\begin{aligned}
L_i(\mathbf{b}_i) &= \frac{1}{\sigma^2} (\mathbf{e}_i - \mathbf{Z}_i \mathbf{b}_i)^\top (\mathbf{e}_i - \mathbf{Z}_i \mathbf{b}_i) + \mathbf{b}_i^\top \mathbf{D}^{-1} \mathbf{b}_i \\
&= \frac{1}{\sigma^2} \left( \mathbf{e}_i^\top \mathbf{e}_i - 2 \mathbf{e}_i^\top \mathbf{Z}_i \mathbf{b}_i + \mathbf{b}_i^\top \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{b}_i \right) + \mathbf{b}_i^\top \mathbf{D}^{-1} \mathbf{b}_i
\end{aligned}
$$

- *Sifat transpos perkalian skalar*: karena $\mathbf{e}_i^\top \mathbf{Z}_i \mathbf{b}_i$ adalah skalar ($1 \times 1$), maka nilainya sama dengan transposnya, yaitu $\mathbf{b}_i^\top \mathbf{Z}_i^\top \mathbf{e}_i$.

Ambil turunan terhadap vektor $\mathbf{b}_i$:

$$
\frac{\partial L_i}{\partial \mathbf{b}_i} = \frac{1}{\sigma^2} \left( -2 \mathbf{Z}_i^\top \mathbf{e}_i + 2 \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{b}_i \right) + 2 \mathbf{D}^{-1} \mathbf{b}_i = \mathbf{0}
$$

- *Sifat turunan vektor*: $\frac{\partial (\mathbf{a}^\top \mathbf{b})}{\partial \mathbf{b}} = \mathbf{a}$ dan $\frac{\partial (\mathbf{b}^\top \mathbf{A} \mathbf{b})}{\partial \mathbf{b}} = 2\mathbf{A}\mathbf{b}$ untuk matriks simetris $\mathbf{A}$ (di sini $\mathbf{Z}_i^\top \mathbf{Z}_i$ dan $\mathbf{D}^{-1}$ keduanya simetris).

Kalikan kedua ruas dengan $\frac{\sigma^2}{2}$ lalu kelompokkan $\mathbf{b}_i$:

$$
\left( \mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1} \right) \hat{\mathbf{b}}_i = \mathbf{Z}_i^\top \left( \mathbf{y}_i - \mathbf{X}_i \boldsymbol{\beta} \right)
$$

**Asal-usul sifat matriks (keterbalikan $\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}$):**
Matriks $\mathbf{Z}_i^\top \mathbf{Z}_i$ bersifat simetris semidefinit positif karena untuk sembarang vektor $\mathbf{u} \neq \mathbf{0}$, berlaku $\mathbf{u}^\top \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{u} = \|\mathbf{Z}_i \mathbf{u}\|^2 \ge 0$. Sementara itu, karena $\mathbf{D}$ adalah matriks kovarians tak singular yang definit positif, inversnya $\mathbf{D}^{-1}$ juga simetris definit positif ($\mathbf{u}^\top \mathbf{D}^{-1} \mathbf{u} > 0$). Dengan $\sigma^2 > 0$, penjumlahan matriks semidefinit positif dan definit positif menghasilkan matriks yang **pasti definit positif**, sehingga determinannya positif dan inversnya $(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})^{-1}$ selalu terjamin ada, bahkan jika jumlah siswa $n_i$ lebih sedikit daripada jumlah *random effects* $q$!

Inilah keajaiban LMM yang disorot `demidenko-2013` (Bab 3 Bagian 3.7, hlm. PDF 175): prediksi individu/sekolah $\hat{\mathbf{b}}_i$ tetap dapat dihitung secara unik meskipun $n_i < q$, karena adanya suku penalti $\sigma^2 \mathbf{D}^{-1}$ yang bertindak sebagai *regularisasi*. Lebih jauh, `demidenko-2013` (hlm. PDF 176–177) juga membuktikan dengan metode pengali Lagrange (merujuk Henderson 1963 dan Robinson 1991) bahwa di antara seluruh prediktor linear $\tilde{\mathbf{b}} = \mathbf{C}\mathbf{y}$ yang tak bias ($\mathbb{E}[\tilde{\mathbf{b}} - \mathbf{b}] = \mathbf{0}$), prediktor $\hat{\mathbf{b}}_i$ di atas meminimumkan ragam kesalahan prediksi $\operatorname{Cov}(\tilde{\mathbf{b}} - \mathbf{b})$. Itulah makna huruf per huruf dari **BLUP (*Best Linear Unbiased Predictor*)**:
- ***Linear***: berbentuk fungsi linear dari vektor respon $\mathbf{y}$.
- ***Unbiased***: tak bias dalam arti $\mathbb{E}[\hat{\mathbf{b}}_i] = \mathbb{E}[\mathbf{b}_i] = \mathbf{0}$.
- ***Best***: memiliki *mean squared prediction error* (MSPE) $\mathbb{E}[\|\hat{\mathbf{b}}_i - \mathbf{b}_i\|^2]$ terkecil.

---

## 4. Efek *Shrinkage* pada Model *Random Intercept*

Sekarang kita terapkan rumus BLUP pada kasus paling penting dalam penelitian pendidikan dan PISA, yaitu model *random intercept* ($q = 1$). Pada kasus ini:

$$
\mathbf{Z}_i = \mathbf{1}_{n_i} = \begin{bmatrix} 1 \\ 1 \\ \vdots \\ 1 \end{bmatrix}_{n_i \times 1}, \quad \mathbf{D} = \tau_0^2 \quad (\text{skalar } 1 \times 1)
$$

Mari substitusikan $\mathbf{Z}_i = \mathbf{1}_{n_i}$ dan $\mathbf{D} = \tau_0^2$ ke dalam rumus $\hat{\mathbf{b}}_i = (\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})^{-1} \mathbf{Z}_i^\top (\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}})$:

1. Hitung $\mathbf{Z}_i^\top \mathbf{Z}_i = \mathbf{1}_{n_i}^\top \mathbf{1}_{n_i} = \sum_{j=1}^{n_i} 1^2 = n_i$.
2. Hitung $\mathbf{Z}_i^\top (\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}}) = \sum_{j=1}^{n_i} (y_{ij} - \mathbf{x}_{ij}^\top \hat{\boldsymbol{\beta}}_{\text{GLS}}) = n_i (\bar{y}_i - \bar{\mathbf{x}}_i^\top \hat{\boldsymbol{\beta}}_{\text{GLS}})$, dengan $\bar{y}_i$ adalah rata-rata skor di sekolah ke-$i$ dan $\bar{\mathbf{x}}_i$ adalah vektor rata-rata prediktor di sekolah ke-$i$.
3. Gabungkan ke dalam rumus BLUP:

$$
\hat{b}_i = \frac{1}{n_i + \frac{\sigma^2}{\tau_0^2}} \cdot n_i \left( \bar{y}_i - \bar{\mathbf{x}}_i^\top \hat{\boldsymbol{\beta}}_{\text{GLS}} \right)
$$

Kalikan pembilang dan penyebut dengan $\tau_0^2$ untuk memperoleh bentuk klasik **efek *shrinkage***:

$$
\hat{b}_i = \underbrace{\left( \frac{n_i \tau_0^2}{n_i \tau_0^2 + \sigma^2} \right)}_{\lambda_i \, (\text{faktor } \textit{shrinkage})} \left( \bar{y}_i - \bar{\mathbf{x}}_i^\top \hat{\boldsymbol{\beta}}_{\text{GLS}} \right)
$$

Keterangan simbol:
- $\hat{b}_i \in \mathbb{R}$: prediksi *random intercept* untuk sekolah ke-$i$.
- $\lambda_i = \frac{n_i \tau_0^2}{n_i \tau_0^2 + \sigma^2} \in (0, 1)$: faktor *shrinkage* atau bobot keandalan (*reliability*) rata-rata residual sekolah ke-$i$.
- $\bar{y}_i - \bar{\mathbf{x}}_i^\top \hat{\boldsymbol{\beta}}_{\text{GLS}}$: rata-rata residual mentah (*raw residual mean*) sekolah ke-$i$ dari rata-rata populasi.

Dari rumus di atas, terlihat jelas bagaimana LMM menyeimbangkan dua ekstrem (*partial pooling*):

- **Sekolah dengan jumlah siswa sampel $n_i$ kecil:** nilai $n_i \tau_0^2$ kecil relatif terhadap $\sigma^2$, sehingga $\lambda_i$ mengecil (mendekati $0$). Akibatnya, $\hat{b}_i$ **ditarik (*shrunk*) lebih kuat ke arah $0$** (intersep populasi). Secara intuitif, data dari sedikit siswa mengandung banyak derau sampling (*sampling noise*), sehingga model lebih berhati-hati dan "meminjam kekuatan" (*borrowing strength*) dari keseluruhan populasi sekolah.
- **Sekolah dengan jumlah siswa sampel $n_i$ besar:** $\lambda_i$ mendekati $1$, sehingga $\hat{b}_i$ lebih percaya pada rata-rata residual mentah sekolah tersebut.
- **Batas $\tau_0^2 \to 0$ (*complete pooling*):** $\lambda_i \to 0$, semua sekolah dipaksa memiliki $\hat{b}_i = 0$ (identik dengan regresi biasa tanpa efek sekolah).
- **Batas $\tau_0^2 \to \infty$ (*no pooling*):** $\lambda_i \to 1$, sehingga $\hat{b}_i$ langsung sama dengan rata-rata residual mentah tanpa penarikan ke nol (identik dengan pendekatan *fixed effects* per sekolah).

---

## 5. Ilustrasi Numerik Mini (Sekolah Kecil vs Sekolah Besar)

Misalkan pada sebuah model *random intercept* sederhana tanpa prediktor tambahan ($p = 1$, $\mathbf{X}_i = \mathbf{1}_{n_i}$, sehingga $\mathbf{X}_i \hat{\beta}_0 = \hat{\beta}_0 \mathbf{1}_{n_i}$), kita telah mengestimasi rata-rata populasi $\hat{\beta}_0 = 480$ serta komponen ragam $\tau_0^2 = 800$ dan $\sigma^2 = 1600$.

Kita bandingkan dua sekolah yang kebetulan memiliki rata-rata skor yang sama persis, yaitu $\bar{y}_A = \bar{y}_B = 540$ (selisih mentah $+60$ di atas rata-rata populasi), tetapi ukuran sampel siswanya berbeda:
- **Sekolah A** memiliki $n_A = 2$ siswa dengan vektor skor $\mathbf{y}_A = \begin{bmatrix} 520 \\ 560 \end{bmatrix}$ ($\bar{y}_A = 540$).
- **Sekolah B** memiliki $n_B = 18$ siswa dengan rata-rata $\bar{y}_B = 540$.

### 5.1 Verifikasi Kesetaraan Dua Rumus BLUP pada Sekolah A ($n_A = 2$)

Pertama, kita hitung $\hat{b}_A$ dengan rumus matriks $\hat{\mathbf{b}}_A = \mathbf{D} \mathbf{Z}_A^\top \mathbf{V}_A^{-1} (\mathbf{y}_A - \mathbf{X}_A \hat{\boldsymbol{\beta}}_{\text{GLS}})$:

1. Susun matriks dan vektor simbolik:
   $$
   \mathbf{D} = \tau_0^2, \quad \mathbf{Z}_A = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad \mathbf{V}_A = \mathbf{Z}_A \mathbf{D} \mathbf{Z}_A^\top + \sigma^2 \mathbf{I}_2 = \begin{bmatrix} \tau_0^2 + \sigma^2 & \tau_0^2 \\ \tau_0^2 & \tau_0^2 + \sigma^2 \end{bmatrix}, \quad \mathbf{e}_A = \mathbf{y}_A - \hat{\beta}_0 \mathbf{1}_2
   $$
2. Petakan dan substitusikan angka ($\tau_0^2 = 800$, $\sigma^2 = 1600$, $\hat{\beta}_0 = 480$, $y_{A1} = 520$, $y_{A2} = 560$):
   $$
   \mathbf{V}_A = \begin{bmatrix} 800 + 1600 & 800 \\ 800 & 800 + 1600 \end{bmatrix} = \begin{bmatrix} 2400 & 800 \\ 800 & 2400 \end{bmatrix}, \quad
   \mathbf{e}_A = \begin{bmatrix} 520 - 480 \\ 560 - 480 \end{bmatrix} = \begin{bmatrix} 40 \\ 80 \end{bmatrix}
   $$
3. Hitung determinan dan invers $\mathbf{V}_A^{-1} = \frac{1}{\det(\mathbf{V}_A)} \begin{bmatrix} v_{22} & -v_{12} \\ -v_{21} & v_{11} \end{bmatrix}$:
   $$
   \det(\mathbf{V}_A) = (2400)(2400) - (800)(800) = 5\,760\,000 - 640\,000 = 5\,120\,000
   $$
   $$
   \mathbf{V}_A^{-1} = \frac{1}{5\,120\,000} \begin{bmatrix} 2400 & -800 \\ -800 & 2400 \end{bmatrix} = \frac{1}{6400} \begin{bmatrix} 3 & -1 \\ -1 & 3 \end{bmatrix}
   $$
4. Hitung $\hat{b}_A = \mathbf{D} \mathbf{Z}_A^\top \mathbf{V}_A^{-1} \mathbf{e}_A$:
   $$
   \hat{b}_A = 800 \begin{bmatrix} 1 & 1 \end{bmatrix} \left( \frac{1}{6400} \begin{bmatrix} 3 & -1 \\ -1 & 3 \end{bmatrix} \right) \begin{bmatrix} 40 \\ 80 \end{bmatrix}
   = \frac{800}{6400} \begin{bmatrix} 2 & 2 \end{bmatrix} \begin{bmatrix} 40 \\ 80 \end{bmatrix}
   = \frac{1}{8} (80 + 160) = \frac{240}{8} = +30
   $$

Kedua, kita hitung $\hat{b}_A$ dengan rumus skalar *shrinkage* $\hat{b}_i = \frac{n_i \tau_0^2}{n_i \tau_0^2 + \sigma^2} (\bar{y}_i - \hat{\beta}_0)$:
- Peta simbol: $n_A = 2$, $\tau_0^2 = 800$, $\sigma^2 = 1600$, $\bar{y}_A = 540$, $\hat{\beta}_0 = 480$.
- Substitusi angka:
  $$
  \hat{b}_A = \frac{2 \cdot 800}{2 \cdot 800 + 1600} (540 - 480) = \frac{1600}{3200} (60) = 0{,}50 \times 60 = +30
  $$

Hasil kedua rumus tepat sama ($+30$)! Rata-rata residual mentah Sekolah A sebesar $+60$ **ditarik 50% menuju $0$** karena sampelnya hanya $2$ siswa.

### 5.2 Perbandingan dengan Sekolah B ($n_B = 18$)

Gunakan rumus simbolik yang sama $\hat{b}_B = \frac{n_B \tau_0^2}{n_B \tau_0^2 + \sigma^2} (\bar{y}_B - \hat{\beta}_0)$:
- Peta simbol: $n_B = 18$, $\tau_0^2 = 800$, $\sigma^2 = 1600$, $\bar{y}_B = 540$, $\hat{\beta}_0 = 480$.
- Substitusi angka:
  $$
  \hat{b}_B = \frac{18 \cdot 800}{18 \cdot 800 + 1600} (540 - 480) = \frac{14\,400}{14\,400 + 1600} (60) = \frac{14\,400}{16\,000} (60) = 0{,}90 \times 60 = +54
  $$

Meskipun kedua sekolah sama-sama memiliki rata-rata skor $540$, prediksi BLUP untuk Sekolah B ($+54$) jauh lebih dekat ke selisih mentahnya ($+60$) dibandingkan Sekolah A ($+30$), karena $18$ siswa memberikan informasi yang jauh lebih andal daripada $2$ siswa.

---

## 6. Koneksi ke Skripsi

1. **Inti langkah EM pada `merf.py`:** Pada algoritma MERF (yang akan kita pelajari di Modul 3), bagian linear $\mathbf{X}_i \boldsymbol{\beta}$ diganti dengan fungsi non-linear *random forest* $\hat{f}(\mathbf{X}_i)$. Pada setiap iterasi algoritma EM, langkah pembaruan *random effects* menghitung $\hat{\mathbf{b}}_i$ menggunakan rumus BLUP persis seperti Persamaan (3.51) di atas, hanya dengan mengganti $\mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}}$ menjadi prediksi *out-of-bag* $\hat{f}(\mathbf{X}_i)$:
   $$
   \hat{\mathbf{b}}_i = \hat{\mathbf{D}} \mathbf{Z}_i^\top \hat{\mathbf{V}}_i^{-1} \left( \mathbf{y}_i - \hat{f}(\mathbf{X}_i) \right)
   $$
2. **Keuntungan komputasi identitas Woodbury pada data PISA 2025:** dengan $M \approx 419$ sekolah dan $n_i$ mencapai puluhan siswa per sekolah, memakai bentuk reduksi dimensi $(\mathbf{Z}_i^\top \mathbf{Z}_i + \hat{\sigma}^2 \hat{\mathbf{D}}^{-1})^{-1}$ membuat invers matriks per sekolah menjadi sekadar pembagian skalar ($1 \times 1$) pada model *random intercept*.
3. **Perlindungan terhadap sekolah sampel kecil pada PISA 2025:** apabila terdapat sekolah dengan jumlah siswa peserta tes sedikit ($n_i$ kecil), efek *shrinkage* BLUP mencegah prediksi sekolah tersebut melonjak ekstrem akibat fluktuasi sampling acak.

---

## 7. Latihan Pemahaman Singkat

1. Misalkan pada model *random intercept* diketahui $\hat{\beta}_0 = 450$, $\tau_0^2 = 500$, dan $\sigma^2 = 2000$. Sekolah C memiliki $n_C = 4$ siswa dengan rata-rata skor $\bar{y}_C = 510$, sedangkan Sekolah D memiliki $n_D = 16$ siswa dengan rata-rata skor yang sama ($\bar{y}_D = 510$). Hitunglah faktor *shrinkage* $\lambda_C$ dan $\lambda_D$, serta prediksi BLUP $\hat{b}_C$ dan $\hat{b}_D$!
2. Mengapa dalam rumus $\hat{\mathbf{b}}_i = (\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})^{-1} \mathbf{Z}_i^\top (\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}})$, prediksi $\hat{\mathbf{b}}_i$ tetap dapat dihitung secara unik meskipun sebuah sekolah hanya memiliki $n_i = 1$ siswa sementara jumlah *random effects* adalah $q = 2$ (misalnya *random intercept* dan *random slope*)? Jelaskan dari sudut pandang matriks dan penalti *ridge*!

#### Pembahasan Latihan (Subtopik 1.3)

1. **Perhitungan faktor *shrinkage* dan prediksi BLUP untuk Sekolah C dan Sekolah D:**
   Gunakan rumus simbolik faktor *shrinkage* dan BLUP *random intercept*:
   $$
   \lambda_i = \frac{n_i \tau_0^2}{n_i \tau_0^2 + \sigma^2}, \qquad \hat{b}_i = \lambda_i \left(\bar{y}_i - \hat{\beta}_0\right)
   $$
   - **Sekolah C** (peta simbol: $n_C = 4$, $\tau_0^2 = 500$, $\sigma^2 = 2000$, $\bar{y}_C = 510$, $\hat{\beta}_0 = 450$):
     $$
     \lambda_C = \frac{4 \cdot 500}{4 \cdot 500 + 2000} = \frac{2000}{4000} = 0{,}50
     $$
     $$
     \hat{b}_C = 0{,}50 \times (510 - 450) = 0{,}50 \times 60 = +30
     $$
   - **Sekolah D** (peta simbol: $n_D = 16$, $\tau_0^2 = 500$, $\sigma^2 = 2000$, $\bar{y}_D = 510$, $\hat{\beta}_0 = 450$):
     $$
     \lambda_D = \frac{16 \cdot 500}{16 \cdot 500 + 2000} = \frac{8000}{10\,000} = 0{,}80
     $$
     $$
     \hat{b}_D = 0{,}80 \times (510 - 450) = 0{,}80 \times 60 = +48
     $$
   Terlihat bahwa meskipun kedua sekolah memiliki selisih rata-rata mentah yang sama ($+60$), Sekolah C ($n_C = 4$) mengalami penarikan ke nol sebesar $50\%$ ($\hat{b}_C = +30$), sedangkan Sekolah D ($n_D = 16$) hanya ditarik sebesar $20\%$ ($\hat{b}_D = +48$).

2. **Mengapa $\hat{\mathbf{b}}_i$ tetap unik ketika $n_i = 1$ dan $q = 2$ (penjelasan konkret dan matriks):**
   Bayangkan kita memasang model *random intercept* ($b_{0i}$) dan *random slope* untuk ESCS ($b_{1i}$), tetapi pada sekolah ke-$i$ hanya ada **1 siswa** ($n_i = 1$) dengan nilai ESCS $x_{i1} = 2$ dan residual skor $e_{i1} = y_{i1} - \mathbf{x}_{i1}^\top \hat{\boldsymbol{\beta}}_{\text{GLS}} = +10$.
   - **Masalah pada estimasi biasa tanpa penalti (sudut pandang riil dan matriks):** Kita ingin menentukan sebuah garis lurus (butuh 2 angka: intersep $b_{0i}$ dan kemiringan $b_{1i}$) hanya dari **1 titik data**. Secara aljabar, hanya ada 1 persamaan dengan 2 variabel tak diketahui, yaitu $b_{0i} + 2 b_{1i} = 10$. Ada tak hingga banyak garis yang melewati 1 titik tersebut (misalnya $b_{0i} = 10, b_{1i} = 0$ atau $b_{0i} = 0, b_{1i} = 5$ atau $b_{0i} = 20, b_{1i} = -5$). Secara matriks, $\mathbf{Z}_i = \begin{bmatrix} 1 & 2 \end{bmatrix}$ ($1 \times 2$), sehingga:
     $$
     \mathbf{Z}_i^\top \mathbf{Z}_i = \begin{bmatrix} 1 \\ 2 \end{bmatrix} \begin{bmatrix} 1 & 2 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}
     $$
     Determinannya adalah $(1)(4) - (2)(2) = 0$. Matriks ini singular sehingga invers $(\mathbf{Z}_i^\top \mathbf{Z}_i)^{-1}$ tidak ada.
   - **Peran suku penalti $\sigma^2 \mathbf{D}^{-1}$ secara riil dan matriks:** Dalam LMM, kita tidak menilai sekolah ke-$i$ dari ruang kosong. Kita sudah mengetahui pola distribusi $(b_{0i}, b_{1i})$ dari ratusan sekolah lain di populasi, yang dirangkum dalam matriks ragam $\mathbf{D}$. Misalkan untuk ilustrasi sederhana $\mathbf{D}$ diagonal dengan $\sigma^2 / \tau_0^2 = 4$ dan $\sigma^2 / \tau_1^2 = 10$, maka:
     $$
     \mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix} + \begin{bmatrix} 4 & 0 \\ 0 & 10 \end{bmatrix} = \begin{bmatrix} 5 & 2 \\ 2 & 14 \end{bmatrix}
     $$
     Penambahan bilangan positif pada diagonal utama membuat determinannya naik menjadi $(5)(14) - (2)(2) = 66 > 0$, sehingga matriksnya pasti dapat diinverskan dan menghasilkan satu pasangan $(\hat{b}_{0i}, \hat{b}_{1i})$ yang unik. Secara riil, dari tak hingga banyak garis yang melewati 1 titik siswa tersebut, penalti *ridge* memilih **satu garis paling masuk akal** yang paling dekat dengan garis rata-rata populasi ($b_{0i} = 0, b_{1i} = 0$), dengan porsi penyesuaian intersep dan *slope* mengikuti seberapa besar variasi alami keduanya di populasi ($\mathbf{D}$) dibandingkan derau individual ($\sigma^2$).

<div style="page-break-before: always;"></div>

#### Catatan Tambahan Hasil Diskusi (Subtopik 1.3)

1. **Penurunan Aljabar dari Bentuk 1 ke Bentuk 2 Rumus BLUP (Bagian 3 dan Bagian 5.1):**
   Pada Bagian 3, kita menjumpai dua bentuk rumus BLUP (`demidenko-2013`, Bab 3 Bagian 3.7, Persamaan 3.51 dan Persamaan 3.52, hlm. PDF 176): Bentuk 1 ($\mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1} \mathbf{e}_i$) dan Bentuk 2 ($(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})^{-1} \mathbf{Z}_i^\top \mathbf{e}_i$), dengan $\mathbf{e}_i = \mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}}$ dan $\mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$. Karena vektor $\mathbf{e}_i$ di sebelah kanan sudah identik, keduanya terbukti sama persis secara aljabar melalui penurunan matriks berikut:
   - **Langkah 1 (uraikan perkalian $(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})\mathbf{D}\mathbf{Z}_i^\top$):**
     $$
     \begin{aligned}
     \left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right) \mathbf{D} \mathbf{Z}_i^\top
     &= \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{D}^{-1} \mathbf{D} \mathbf{Z}_i^\top && \text{(sifat distributif matriks)} \\
     &= \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_q \mathbf{Z}_i^\top && \text{(sifat invers: } \mathbf{D}^{-1}\mathbf{D} = \mathbf{I}_q\text{)} \\
     &= \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{Z}_i^\top \mathbf{I}_{n_i} && \text{(sifat identitas: } \mathbf{I}_q \mathbf{Z}_i^\top = \mathbf{Z}_i^\top \mathbf{I}_{n_i}\text{)} \\
     &= \mathbf{Z}_i^\top \left(\mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}\right) && \text{(memfaktorkan } \mathbf{Z}_i^\top \text{ ke kiri)} \\
     &= \mathbf{Z}_i^\top \mathbf{V}_i && \text{(definisi } \mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}\text{)}
     \end{aligned}
     $$
   - **Langkah 2 (kalikan kedua ruas dari kiri dengan $(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})^{-1}$):** menggunakan sifat $\mathbf{A}^{-1}\mathbf{A} = \mathbf{I}_q$, diperoleh:
     $$
     \mathbf{D} \mathbf{Z}_i^\top = \left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)^{-1} \mathbf{Z}_i^\top \mathbf{V}_i
     $$
   - **Langkah 3 (kalikan kedua ruas dari kanan dengan $\mathbf{V}_i^{-1}$):** menggunakan sifat $\mathbf{V}_i \mathbf{V}_i^{-1} = \mathbf{I}_{n_i}$, diperoleh kesamaan matriks pengali:
     $$
     \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1} = \left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)^{-1} \mathbf{Z}_i^\top
     $$
   - **Langkah 4 (kalikan kedua ruas dari kanan dengan $\mathbf{e}_i = \mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}}$):**
     $$
     \underbrace{\mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1} \left(\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}}\right)}_{\text{Bentuk 1 (invers } n_i \times n_i\text{)}}
     = \underbrace{\left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)^{-1} \mathbf{Z}_i^\top \left(\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}}\right)}_{\text{Bentuk 2 (invers } q \times q\text{)}}
     $$
   Pada model *random intercept* ($q = 1$), Bentuk 2 langsung menyederhana menjadi rumus skalar *shrinkage* $\frac{n_i \tau_0^2}{n_i \tau_0^2 + \sigma^2}(\bar{y}_i - \bar{\mathbf{x}}_i^\top \hat{\boldsymbol{\beta}}_{\text{GLS}})$. Itulah sebabnya di Bagian 5.1, menghitung $\hat{b}_A$ memakai Bentuk 1 (invers $\mathbf{V}_A^{-1}$ ukuran $2 \times 2$) maupun memakai rumus skalar *shrinkage* (Bentuk 2) menghasilkan angka yang sama persis ($+30$).

2. **Makna "Ragam *Random Effects* Menuju Tak Hingga ($\mathbf{D} \to \infty$)" pada Kasus Nyata:**
   Dalam data pendidikan nyata, ragam skor antarsekolah tidak pernah bernilai tak hingga secara harfiah. Limit $\mathbf{D} \to \infty$ (atau $\tau_0^2 \to \infty$ pada *random intercept*) adalah **kasus batas matematis** (`demidenko-2013`, Bab 2 Bagian 2.2.4, Persamaan 2.31, hlm. PDF 80–81) untuk membandingkan LMM dengan pendekatan *fixed effects* (*dummy* sekolah). Secara substantif, menetapkan $\tau_0^2 \to \infty$ berarti kita menyatakan perbedaan antarsekolah boleh sebesar apa pun tanpa batas dan informasi dari sekolah lain sama sekali tidak digunakan. Akibatnya, penalti *ridge* hilang ($\sigma^2 / \tau_0^2 \to 0$) dan faktor *shrinkage* menjadi $\lambda_i \to 1$, sehingga prediksi setiap sekolah bergantung $100\%$ pada rata-rata sampel siswanya sendiri (*no pooling*, setara dengan memasang *dummy* terpisah untuk setiap sekolah).

3. **Makna "Penalti *Ridge* yang Menghukum $\mathbf{b}_i$ yang Terlalu Jauh dari $0$":**
   Dalam model *random intercept* $y_{ij} = (\beta_0 + b_i) + \dots + \epsilon_{ij}$, nilai $b_i$ adalah **penyimpangan rata-rata sekolah ke-$i$ dari rata-rata populasi** ($b_i = 0$ berarti tepat di rata-rata populasi, sedangkan $|b_i|$ sangat besar seperti $+200$ atau $-200$ berarti mengklaim sekolah tersebut sangat ekstrem). Pada $q = 1$, fungsi objektif *penalized least squares* berbentuk:
   $$
   L_i(b_i) = \underbrace{\frac{1}{\sigma^2} \sum_{j=1}^{n_i} \left( e_{ij} - b_i \right)^2}_{\text{biaya ketidakcocokan terhadap data sekolah } i} + \underbrace{\frac{b_i^2}{\tau_0^2}}_{\text{penalti } \textit{ridge}}
   $$
   dengan $e_{ij} = y_{ij} - \mathbf{x}_{ij}^\top \boldsymbol{\beta}$. Karena algoritma optimasi bertugas **meminimumkan** total $L_i(b_i)$, setiap upaya menggeser $b_i$ menjauh dari $0$ membuat suku $\frac{b_i^2}{\tau_0^2}$ membengkak kuadratik (inilah arti "dihukum"). Akibatnya, titik minimum tidak jatuh tepat di rata-rata mentah $\bar{e}_i$, melainkan tertahan lebih dekat ke $0$ ($\hat{b}_i = \lambda_i \bar{e}_i$), dan model baru mengizinkan $|\hat{b}_i|$ besar jika jumlah siswa $n_i$ cukup banyak untuk mengalahkan kenaikan penalti tersebut.
