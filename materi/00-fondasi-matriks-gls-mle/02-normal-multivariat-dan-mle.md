# Modul 0: Penyegaran Fondasi (OLS/GLS, Normal Multivariat, dan MLE)

## Subtopik 0.2: Distribusi Normal Multivariat dan Prinsip *Maximum Likelihood Estimation* (MLE)

**Sumber pendamping:** `demidenko-2013` (Bab 2 Bagian 2.2.2, PDF hlm. 78 sampai 79, Persamaan 2.15 dan 2.19 untuk fungsi *log-likelihood* normal multivariat pada LME).

### 1. Dari Normal Univariat ke Normal Multivariat

#### A. Bentuk univariat (satu siswa)

Untuk satu variabel acak skalar $y \sim \mathcal{N}(\mu, \sigma^2)$, fungsi kepadatan peluangnya (PDF) adalah:

$$
f(y) = (2\pi)^{-1/2} (\sigma^2)^{-1/2} \exp\!\left(-\frac{1}{2}(y - \mu)(\sigma^2)^{-1}(y - \mu)\right)
$$

Perhatikan tiga komponen utamanya:
1. Faktor pengali konstanta $(2\pi)^{-1/2}$.
2. Faktor pengali ragam $(\sigma^2)^{-1/2}$.
3. Bagian eksponen yang memuat kuadrat jarak baku $-\frac{1}{2}(y - \mu)(\sigma^2)^{-1}(y - \mu)$.

#### B. Bentuk multivariat ($n$ siswa sekaligus)

Pada normal univariat, kita memodelkan **satu variabel acak skalar** (satu siswa saja), yaitu $y \sim \mathcal{N}(\mu, \sigma^2)$. Jika beberapa siswa saling independen, fungsi kepadatan peluang gabungannya cukup merupakan hasil kali PDF masing-masing siswa: $f(y_1, y_2, \dots, y_n) = \prod_{j=1}^n f(y_j)$.

Namun, pada data berklaster seperti PISA, siswa-siswa di dalam **satu sekolah yang sama** saling berkorelasi karena berbagi lingkungan sekolah yang sama. Karena saling berkorelasi, distribusi gabungannya tidak dapat dipisah menjadi hasil kali PDF univariat. Oleh karena itu, seluruh skor $n$ siswa dalam satu sekolah dikemas menjadi **satu vektor acak** $\mathbf{y} \in \mathbb{R}^{n \times 1}$ dan dimodelkan secara serentak menggunakan **distribusi normal multivariat** $\mathbf{y} \sim \mathcal{N}_n(\boldsymbol{\mu}, \boldsymbol{\Sigma})$. Pada notasi $M$ sekolah nanti, satu vektor $\mathbf{y}_i \in \mathbb{R}^{n_i \times 1}$ mewakili seluruh $n_i$ siswa di sekolah ke-$i$.

Setiap komponen univariat di atas diganti langsung dengan padanan matriksnya:

$$
f(\mathbf{y}) = (2\pi)^{-n/2} |\boldsymbol{\Sigma}|^{-1/2} \exp\!\left(-\frac{1}{2}(\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu})\right)
$$

Keterangan simbol dan dimensi:
- $\mathbf{y} \in \mathbb{R}^{n \times 1}$: vektor variabel acak (misalnya skor $n$ siswa dalam satu sekolah).
- $\boldsymbol{\mu} \in \mathbb{R}^{n \times 1}$: vektor nilai harapan $\mathbb{E}[\mathbf{y}]$.
- $\boldsymbol{\Sigma} \in \mathbb{R}^{n \times n}$: matriks kovarians $\operatorname{Cov}(\mathbf{y})$ yang simetris dan definit positif.
- $|\boldsymbol{\Sigma}| > 0$: determinan matriks $\boldsymbol{\Sigma}$ (skalar positif, padanan dari $\sigma^2$).
- $(\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu})$: **bentuk kuadratik** (*quadratic form*), menghasilkan skalar non-negatif (padanan dari $(y - \mu)^2 / \sigma^2$).

#### C. Ilustrasi isi vektor dan matriks ($n = 2$ siswa dalam 1 sekolah)

Misalkan satu sekolah memiliki $n = 2$ siswa dengan vektor skor, vektor rata-rata, dan matriks kovarians:

$$
\mathbf{y} = \begin{pmatrix} y_1 \\ y_2 \end{pmatrix}, \quad
\boldsymbol{\mu} = \begin{pmatrix} \mu_1 \\ \mu_2 \end{pmatrix}, \quad
\boldsymbol{\Sigma} = \begin{pmatrix} \sigma_1^2 & \sigma_{12} \\ \sigma_{12} & \sigma_2^2 \end{pmatrix}
$$

1. **Determinan $|\boldsymbol{\Sigma}|$:**
   Untuk matriks $2 \times 2$, determinannya adalah:
   $$
   |\boldsymbol{\Sigma}| = \sigma_1^2 \sigma_2^2 - \sigma_{12}^2
   $$
   > **Catatan asal-usul sifat ($|\boldsymbol{\Sigma}| > 0$):** karena $\boldsymbol{\Sigma}$ adalah matriks kovarians yang simetris definit positif, seluruh *eigenvalue*-nya bernilai positif ketat ($\lambda_1 > 0, \dots, \lambda_n > 0$). Dalam aljabar linear, determinan suatu matriks sama dengan hasil kali seluruh *eigenvalue*-nya: $|\boldsymbol{\Sigma}| = \prod_{j=1}^n \lambda_j > 0$. Fakta bahwa $|\boldsymbol{\Sigma}| > 0$ menjamin $|\boldsymbol{\Sigma}|^{-1/2}$ dan $\ln|\boldsymbol{\Sigma}|$ selalu terdefinisi (tidak pernah membagi dengan nol atau mengambil logaritma dari bilangan negatif).

2. **Dimensi dan makna bentuk kuadratik:**
   Periksa dimensi perkalian $(\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1} (\mathbf{y} - \boldsymbol{\mu})$:
   $$
   \underbrace{(\mathbf{y} - \boldsymbol{\mu})^\top}_{1 \times n} \; \underbrace{\boldsymbol{\Sigma}^{-1}}_{n \times n} \; \underbrace{(\mathbf{y} - \boldsymbol{\mu})}_{n \times 1} = \text{skalar } (1 \times 1)
   $$
   Nilai skalar ini adalah kuadrat jarak vektor $\mathbf{y}$ dari pusat $\boldsymbol{\mu}$ yang sudah diboboti oleh invers matriks kovarians (dikenal sebagai kuadrat jarak Mahalanobis). Karena $\boldsymbol{\Sigma}^{-1}$ juga definit positif, nilainya selalu $\ge 0$.

---

### 2. Prinsip *Maximum Likelihood Estimation* (MLE) dan *Log-Likelihood* Normal Multivariat

#### A. Gagasan inti MLE (perbedaan PDF dan fungsi *likelihood*)

Secara rumus aljabar, fungsi kepadatan peluang (PDF) dan fungsi *likelihood* memiliki ekspresi yang persis sama, tetapi sudut pandang antara besaran tetap dan besaran berubahnya terbalik:

1. **Fungsi kepadatan peluang (PDF) $f(\mathbf{y} \mid \boldsymbol{\theta})$:** parameter $\boldsymbol{\theta}$ dianggap tetap (diketahui), sedangkan data $\mathbf{y}$ adalah variabel yang berubah-ubah. Fungsinya menggambarkan kepadatan peluang munculnya berbagai kemungkinan data $\mathbf{y}$ jika parameternya $\boldsymbol{\theta}$, dan integralnya terhadap $\mathbf{y}$ sama dengan $1$.
2. **Fungsi *likelihood* $L(\boldsymbol{\theta} \mid \mathbf{y}) = f(\mathbf{y} \mid \boldsymbol{\theta})$:** data $\mathbf{y}$ sudah teramati sehingga menjadi angka tetap (konstanta), sedangkan parameter $\boldsymbol{\theta}$ (misalnya $\boldsymbol{\theta} = (\boldsymbol{\beta}, \sigma^2, \mathbf{D})$) adalah variabel tak diketahui yang dicari. Fungsinya mengukur seberapa tinggi kesesuaian berbagai kandidat nilai $\boldsymbol{\theta}$ terhadap data $\mathbf{y}$ yang sudah tercatat. Karena dipandang sebagai fungsi dari $\boldsymbol{\theta}$, $L(\boldsymbol{\theta} \mid \mathbf{y})$ bukan PDF terhadap $\boldsymbol{\theta}$ (integralnya terhadap $\boldsymbol{\theta}$ tidak harus sama dengan $1$).

Estimator MLE adalah nilai $\hat{\boldsymbol{\theta}}$ yang memaksimumkan $L(\boldsymbol{\theta} \mid \mathbf{y}) = f(\mathbf{y} \mid \boldsymbol{\theta})$. Dalam praktik, kita hampir selalu memaksimumkan **fungsi *log-likelihood***:

$$
\ell(\boldsymbol{\theta}) = \ln L(\boldsymbol{\theta} \mid \mathbf{y}) = \ln f(\mathbf{y} \mid \boldsymbol{\theta})
$$

Alasannya ada dua:
1. Fungsi logaritma natural $\ln(\cdot)$ bersifat **monoton naik ketat**, sehingga titik $\hat{\boldsymbol{\theta}}$ yang memaksimumkan $\ell(\boldsymbol{\theta})$ persis sama dengan titik yang memaksimumkan $L(\boldsymbol{\theta})$.
2. Logaritma mengubah perkalian (antar pengamatan atau antar faktor dalam PDF) menjadi penjumlahan, serta menghilangkan fungsi eksponen $\exp(\cdot)$ sehingga jauh lebih mudah diturunkan.

#### B. Penurunan *log-likelihood* normal multivariat langkah demi langkah

Terapkan $\ln(\cdot)$ pada $f(\mathbf{y})$:

$$
\begin{aligned}
\ell(\boldsymbol{\mu}, \boldsymbol{\Sigma}) &= \ln\!\left[(2\pi)^{-n/2} |\boldsymbol{\Sigma}|^{-1/2} \exp\!\left(-\frac{1}{2}(\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{y} - \boldsymbol{\mu})\right)\right] \\
&= \ln\!\left((2\pi)^{-n/2}\right) + \ln\!\left(|\boldsymbol{\Sigma}|^{-1/2}\right) + \ln\!\left[\exp\!\left(-\frac{1}{2}(\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{y} - \boldsymbol{\mu})\right)\right] && \text{[Sifat Log 1]} \\
&= -\frac{n}{2}\ln(2\pi) - \frac{1}{2}\ln|\boldsymbol{\Sigma}| - \frac{1}{2}(\mathbf{y} - \boldsymbol{\mu})^\top \boldsymbol{\Sigma}^{-1}(\mathbf{y} - \boldsymbol{\mu}) && \text{[Sifat Log 2 dan 3]}
\end{aligned}
$$

> **Catatan sifat logaritma yang dipakai di atas:**
> - **Sifat Log 1 (perkalian menjadi penjumlahan):** $\ln(a \cdot b \cdot c) = \ln a + \ln b + \ln c$.
> - **Sifat Log 2 (pangkat turun ke depan):** $\ln(a^c) = c \ln a$.
> - **Sifat Log 3 (invers eksponen):** $\ln(\exp(x)) = x$.

Jika terdapat $M$ sekolah yang saling independen dengan vektor skor $\mathbf{y}_i \sim \mathcal{N}_{n_i}(\boldsymbol{\mu}_i, \boldsymbol{\Sigma}_i)$ untuk $i = 1, \dots, M$ dan total siswa $N = \sum_{i=1}^M n_i$, maka kepadatan bersama adalah hasil kali $L(\boldsymbol{\theta}) = \prod_{i=1}^M f(\mathbf{y}_i)$. Dengan Sifat Log 1, *log-likelihood* gabungannya menjadi penjumlahan:

$$
\ell(\boldsymbol{\theta}) = \sum_{i=1}^M \ln f(\mathbf{y}_i) = -\frac{N}{2}\ln(2\pi) - \frac{1}{2}\sum_{i=1}^M \ln|\boldsymbol{\Sigma}_i| - \frac{1}{2}\sum_{i=1}^M (\mathbf{y}_i - \boldsymbol{\mu}_i)^\top \boldsymbol{\Sigma}_i^{-1}(\mathbf{y}_i - \boldsymbol{\mu}_i)
$$

Bentuk inilah yang langsung muncul pada **Persamaan (2.15) dan (2.19)** di `demidenko-2013` (Bab 2 Bagian 2.2.2, PDF hlm. 78 sampai 79), dengan suku konstanta $C = -\frac{N}{2}\ln(2\pi)$ diabaikan saat proses maksimisasi karena tidak mengandung parameter $\boldsymbol{\theta}$.

#### C. Contoh penurunan MLE: $\hat{\boldsymbol{\beta}}_{\text{ML}}$ pada $\mathbf{y} \sim \mathcal{N}_N(\mathbf{X}\boldsymbol{\beta}, \mathbf{V})$ dengan $\mathbf{V}$ diketahui

Substitusikan $\boldsymbol{\mu} = \mathbf{X}\boldsymbol{\beta}$ dan $\boldsymbol{\Sigma} = \mathbf{V}$ ke $\ell(\boldsymbol{\beta})$:

$$
\ell(\boldsymbol{\beta}) = -\frac{N}{2}\ln(2\pi) - \frac{1}{2}\ln|\mathbf{V}| - \frac{1}{2}(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^\top \mathbf{V}^{-1}(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})
$$

Uraikan bentuk kuadratiknya terlebih dahulu:

$$
\begin{aligned}
(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^\top \mathbf{V}^{-1}(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})
&= (\mathbf{y}^\top - \boldsymbol{\beta}^\top \mathbf{X}^\top)\mathbf{V}^{-1}(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) && \text{[Sifat 6: } (\mathbf{X}\boldsymbol{\beta})^\top = \boldsymbol{\beta}^\top \mathbf{X}^\top\text{]} \\
&= \mathbf{y}^\top \mathbf{V}^{-1}\mathbf{y} - \mathbf{y}^\top \mathbf{V}^{-1}\mathbf{X}\boldsymbol{\beta} - \boldsymbol{\beta}^\top \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y} + \boldsymbol{\beta}^\top \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\boldsymbol{\beta} && \text{[sifat distributif]} \\
&= \mathbf{y}^\top \mathbf{V}^{-1}\mathbf{y} - 2(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y})^\top \boldsymbol{\beta} + \boldsymbol{\beta}^\top (\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})\boldsymbol{\beta} && \text{[skalar sama dengan transposnya]}
\end{aligned}
$$

> **Catatan penggabungan dua suku silang:** suku $\mathbf{y}^\top \mathbf{V}^{-1}\mathbf{X}\boldsymbol{\beta}$ berdimensi $(1 \times N)(N \times N)(N \times p)(p \times 1) = 1 \times 1$ (skalar). Transpos dari skalar adalah dirinya sendiri, sehingga $\mathbf{y}^\top \mathbf{V}^{-1}\mathbf{X}\boldsymbol{\beta} = (\mathbf{y}^\top \mathbf{V}^{-1}\mathbf{X}\boldsymbol{\beta})^\top = \boldsymbol{\beta}^\top \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y}$ (karena $\mathbf{V}^{-1}$ simetris). Kedua suku silang itu identik, sehingga dapat digabung menjadi $-2(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y})^\top \boldsymbol{\beta}$.

Sekarang turunkan $\ell(\boldsymbol{\beta})$ terhadap vektor $\boldsymbol{\beta}$ dan samakan dengan $\mathbf{0}$ (dua suku pertama $-\frac{N}{2}\ln(2\pi)$ dan $-\frac{1}{2}\ln|\mathbf{V}|$ tidak mengandung $\boldsymbol{\beta}$, sehingga turunannya $\mathbf{0}$):

$$
\begin{aligned}
\frac{\partial \ell(\boldsymbol{\beta})}{\partial \boldsymbol{\beta}}
&= -\frac{1}{2}\left[\mathbf{0} - 2\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y} + 2(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})\boldsymbol{\beta}\right] && \text{[Sifat Turunan Matriks 1 dan 2]} \\
&= \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y} - (\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})\boldsymbol{\beta} = \mathbf{0}
\end{aligned}
$$

> **Catatan sifat turunan matriks terhadap vektor $\boldsymbol{\beta} \in \mathbb{R}^{p \times 1}$:**
> - **Sifat Turunan 1 (bentuk linear):** untuk vektor konstanta $\mathbf{a} \in \mathbb{R}^{p \times 1}$, berlaku $\frac{\partial (\mathbf{a}^\top \boldsymbol{\beta})}{\partial \boldsymbol{\beta}} = \mathbf{a}$. Di sini $\mathbf{a} = \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y}$.
> - **Sifat Turunan 2 (bentuk kuadratik simetris):** untuk matriks simetris $\mathbf{S} \in \mathbb{R}^{p \times p}$, berlaku $\frac{\partial (\boldsymbol{\beta}^\top \mathbf{S} \boldsymbol{\beta})}{\partial \boldsymbol{\beta}} = 2\mathbf{S}\boldsymbol{\beta}$. Di sini $\mathbf{S} = \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}$.

Pindahkan suku dan kalikan dari kiri dengan $(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})^{-1}$:

$$
(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})\hat{\boldsymbol{\beta}}_{\text{ML}} = \mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y} \implies \hat{\boldsymbol{\beta}}_{\text{ML}} = (\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})^{-1}\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y} = \hat{\boldsymbol{\beta}}_{\text{GLS}}
$$

Di bawah asumsi normal multivariat dengan $\mathbf{V}$ diketahui, **estimator MLE untuk $\boldsymbol{\beta}$ identik dengan estimator GLS**.

---

### 3. Distribusi Bersyarat Dua Vektor Normal (Fondasi BLUP dan E-step EM)

Pada LMM dan algoritma EM nanti, kita memiliki dua vektor acak yang berdistribusi normal bersama: vektor *random effects* yang tidak teramati (misalnya $\mathbf{u} = \mathbf{b}_i$) dan vektor data respon yang teramati (misalnya $\mathbf{v} = \mathbf{y}_i$).

Secara umum, misalkan vektor gabungan $\begin{pmatrix} \mathbf{u} \\ \mathbf{v} \end{pmatrix}$ berdistribusi normal multivariat bersama dalam bentuk blok:

$$
\begin{pmatrix} \mathbf{u} \\ \mathbf{v} \end{pmatrix} \sim \mathcal{N}\!\left(
\begin{pmatrix} \boldsymbol{\mu}_u \\ \boldsymbol{\mu}_v \end{pmatrix}, \;
\begin{pmatrix} \boldsymbol{\Sigma}_{uu} & \boldsymbol{\Sigma}_{uv} \\ \boldsymbol{\Sigma}_{vu} & \boldsymbol{\Sigma}_{vv} \end{pmatrix}
\right)
$$

Keterangan simbol dan dimensi:
- $\mathbf{u} \in \mathbb{R}^{p_1 \times 1}$: vektor acak pertama berisi $p_1$ variabel acak. Pada LMM, $\mathbf{u}$ adalah vektor *random effects* sekolah $\mathbf{b}_i$ yang tidak teramati (misalnya $p_1 = 1$ untuk *random intercept* saja, atau $p_1 = 2$ untuk *random intercept* dan *random slope*).
- $\mathbf{v} \in \mathbb{R}^{p_2 \times 1}$: vektor acak kedua berisi $p_2$ variabel acak. Pada LMM, $\mathbf{v}$ adalah vektor skor $n_i$ siswa yang teramati di sekolah ke-$i$, yaitu $\mathbf{y}_i$ dengan $p_2 = n_i$.
- $\boldsymbol{\mu}_u = \mathbb{E}[\mathbf{u}] \in \mathbb{R}^{p_1 \times 1}$: vektor nilai harapan dari $\mathbf{u}$, yaitu vektor kolom yang elemen ke-$k$-nya adalah $\mathbb{E}[u_k]$. Pada LMM, $\boldsymbol{\mu}_u = \mathbb{E}[\mathbf{b}_i] = \mathbf{0}$.
- $\boldsymbol{\mu}_v = \mathbb{E}[\mathbf{v}] \in \mathbb{R}^{p_2 \times 1}$: vektor nilai harapan dari $\mathbf{v}$, yaitu vektor kolom yang elemen ke-$j$-nya adalah $\mathbb{E}[v_j]$. Pada LMM, $\boldsymbol{\mu}_v = \mathbb{E}[\mathbf{y}_i] = \mathbf{X}_i\boldsymbol{\beta}$ (skor harapan masing-masing siswa di sekolah ke-$i$).
- $\boldsymbol{\Sigma}_{uu} = \operatorname{Cov}(\mathbf{u}) \in \mathbb{R}^{p_1 \times p_1}$: matriks kovarians antar elemen di dalam vektor $\mathbf{u}$ (pada LMM berupa $\mathbf{D} = \operatorname{Cov}(\mathbf{b}_i)$).
- $\boldsymbol{\Sigma}_{vv} = \operatorname{Cov}(\mathbf{v}) \in \mathbb{R}^{p_2 \times p_2}$: matriks kovarians antar elemen di dalam vektor $\mathbf{v}$ (pada LMM berupa $\mathbf{V}_i = \operatorname{Cov}(\mathbf{y}_i)$).
- $\boldsymbol{\Sigma}_{uv} = \operatorname{Cov}(\mathbf{u}, \mathbf{v}) \in \mathbb{R}^{p_1 \times p_2}$: matriks kovarians silang antara elemen $\mathbf{u}$ (baris) dan elemen $\mathbf{v}$ (kolom), dengan elemen ke-$(k, j)$ adalah $\operatorname{Cov}(u_k, v_j)$.
- $\boldsymbol{\Sigma}_{vu} = \operatorname{Cov}(\mathbf{v}, \mathbf{u}) = \boldsymbol{\Sigma}_{uv}^\top \in \mathbb{R}^{p_2 \times p_1}$: matriks kovarians silang antara elemen $\mathbf{v}$ (baris) dan elemen $\mathbf{u}$ (kolom), yaitu transpos dari $\boldsymbol{\Sigma}_{uv}$.

**Ilustrasi eksplisit isi blok ($p_1 = 1$ *random intercept* $b_i$ dan $p_2 = 2$ siswa $y_{i1}, y_{i2}$):**

$$
\begin{pmatrix} \mathbf{u} \\ \mathbf{v} \end{pmatrix}
= \begin{pmatrix} b_i \\ \hline y_{i1} \\ y_{i2} \end{pmatrix}, \quad
\begin{pmatrix} \boldsymbol{\mu}_u \\ \boldsymbol{\mu}_v \end{pmatrix}
= \begin{pmatrix} \mathbb{E}[b_i] \\ \hline \mathbb{E}[y_{i1}] \\ \mathbb{E}[y_{i2}] \end{pmatrix}
= \begin{pmatrix} 0 \\ \hline \mu_{i1} \\ \mu_{i2} \end{pmatrix}
$$

$$
\begin{pmatrix} \boldsymbol{\Sigma}_{uu} & \boldsymbol{\Sigma}_{uv} \\ \boldsymbol{\Sigma}_{vu} & \boldsymbol{\Sigma}_{vv} \end{pmatrix}
= \left(\begin{array}{c|cc}
\operatorname{Var}(b_i) & \operatorname{Cov}(b_i, y_{i1}) & \operatorname{Cov}(b_i, y_{i2}) \\
\hline
\operatorname{Cov}(y_{i1}, b_i) & \operatorname{Var}(y_{i1}) & \operatorname{Cov}(y_{i1}, y_{i2}) \\
\operatorname{Cov}(y_{i2}, b_i) & \operatorname{Cov}(y_{i2}, y_{i1}) & \operatorname{Var}(y_{i2})
\end{array}\right)
$$

**Teorema Distribusi Bersyarat Normal Multivariat:** jika $\mathbf{v}$ sudah diamati, maka distribusi bersyarat $\mathbf{u} \mid \mathbf{v}$ tetap berdistribusi normal multivariat:

$$
\mathbf{u} \mid \mathbf{v} \sim \mathcal{N}_{p_1}(\boldsymbol{\mu}_{u \mid v}, \, \boldsymbol{\Sigma}_{u \mid v})
$$

dengan rata-rata bersyarat dan matriks kovarians bersyarat:

$$
\boldsymbol{\mu}_{u \mid v} = \mathbb{E}[\mathbf{u} \mid \mathbf{v}] = \boldsymbol{\mu}_u + \boldsymbol{\Sigma}_{uv}\boldsymbol{\Sigma}_{vv}^{-1}(\mathbf{v} - \boldsymbol{\mu}_v)
$$

$$
\boldsymbol{\Sigma}_{u \mid v} = \operatorname{Cov}(\mathbf{u} \mid \mathbf{v}) = \boldsymbol{\Sigma}_{uu} - \boldsymbol{\Sigma}_{uv}\boldsymbol{\Sigma}_{vv}^{-1}\boldsymbol{\Sigma}_{vu}
$$

**Cek intuisi pada kasus skalar ($p_1 = p_2 = 1$):**
- $\mathbb{E}[u \mid v] = \mu_u + \frac{\operatorname{Cov}(u, v)}{\operatorname{Var}(v)}(v - \mu_v)$: persis rumus prediksi garis regresi linear $u$ terhadap $v$.
- $\operatorname{Var}(u \mid v) = \sigma_u^2 - \frac{\sigma_{uv}^2}{\sigma_v^2} = \sigma_u^2(1 - \rho^2) \le \sigma_u^2$: melihat informasi $\mathbf{v}$ selalu memperkecil (atau minimal mempertahankan) ketidakpastian terhadap $\mathbf{u}$.

---

### 4. Contoh Numerik Mini (Distribusi Bersyarat pada 1 Sekolah)

> **Catatan konteks:** pada pengaplikasian nyata di LMM (`WeMix`) maupun MERF (`merf.py`), data **tidak** diagregasi menjadi rata-rata sekolah, melainkan tetap berbentuk vektor skor per individu siswa $\mathbf{y}_i \in \mathbb{R}^{n_i \times 1}$. Di contoh mini ini kita memakai rata-rata skor sekolah $\bar{y}$ semata agar ukurannya skalar ($1 \times 1$) sehingga mudah dihitung tanpa menginvers matriks $n_i \times n_i$. Khusus pada model paling sederhana (*random intercept* saja tanpa prediktor siswa, yaitu $y_{ij} = 500 + b_i + \epsilon_{ij}$ dengan $\operatorname{Var}(\epsilon_{ij}) = \sigma^2$), rata-rata $\bar{y}_i = 500 + b_i + \bar{\epsilon}_i$ dengan $\operatorname{Var}(\bar{\epsilon}_i) = \sigma^2 / n_i$ secara matematis menghasilkan nilai $\mathbb{E}[b_i \mid \bar{y}_i]$ yang persis sama dengan bentuk vektor penuh $\mathbb{E}[b_i \mid \mathbf{y}_i]$.

Misalkan efek acak intersep suatu sekolah adalah $b \sim \mathcal{N}(0, 40)$, dan rata-rata skor sains siswa di sekolah tersebut mengikuti model:

$$
\bar{y} = 500 + b + \bar{\epsilon}
$$

dengan galat rata-rata siswa $\bar{\epsilon} \sim \mathcal{N}(0, 10)$ yang independen dari $b$.

Kita susun parameter distribusi bersama $\begin{pmatrix} b \\ \bar{y} \end{pmatrix}$:
- $\mu_b = 0$, dan $\mu_{\bar{y}} = \mathbb{E}[500 + b + \bar{\epsilon}] = 500 + 0 + 0 = 500$.
- $\Sigma_{bb} = \operatorname{Var}(b) = 40$.
- $\Sigma_{\bar{y}\bar{y}} = \operatorname{Var}(500 + b + \bar{\epsilon}) = \operatorname{Var}(b) + \operatorname{Var}(\bar{\epsilon}) + 2\operatorname{Cov}(b, \bar{\epsilon}) = 40 + 10 + 2(0) = 50$ (suku $2\operatorname{Cov}(b, \bar{\epsilon}) = 0$ karena $b$ dan $\bar{\epsilon}$ independen).
- $\Sigma_{b\bar{y}} = \operatorname{Cov}(b, 500 + b + \bar{\epsilon}) = \operatorname{Cov}(b, 500) + \operatorname{Cov}(b, b) + \operatorname{Cov}(b, \bar{\epsilon}) = 0 + \operatorname{Var}(b) + 0 = 40$ (memakai sifat kelinearan kovarians, sifat kovarians dengan konstanta $\operatorname{Cov}(b, 500) = 0$, $\operatorname{Cov}(b, b) = \operatorname{Var}(b)$, serta $\operatorname{Cov}(b, \bar{\epsilon}) = 0$ karena independen).

Matriks kovarians bersamanya berbentuk $2 \times 2$:

$$
\operatorname{Cov}\!\begin{pmatrix} b \\ \bar{y} \end{pmatrix} =
\begin{pmatrix}
40 & 40 \\
40 & 50
\end{pmatrix}
$$

Sekarang misalkan di sampel teramati rata-rata skor sekolah itu adalah $\bar{y} = 550$ (yaitu $+50$ poin di atas rata-rata populasi $500$). Berapakah dugaan terbaik untuk efek acak sekolah $b$ dan sisa ragam ketidakpastiannya?

Kita petakan simbol dari rumus umum Bagian 3 ($\mathbf{u} \mapsto b$, $\mathbf{v} \mapsto \bar{y}$):
- $\boldsymbol{\mu}_u \mapsto \mu_b = 0$
- $\boldsymbol{\mu}_v \mapsto \mu_{\bar{y}} = 500$
- $\mathbf{v} \mapsto \bar{y} = 550$
- $\boldsymbol{\Sigma}_{uu} \mapsto \Sigma_{bb} = 40$
- $\boldsymbol{\Sigma}_{vv} \mapsto \Sigma_{\bar{y}\bar{y}} = 50$
- $\boldsymbol{\Sigma}_{uv} \mapsto \Sigma_{b\bar{y}} = 40$ dan $\boldsymbol{\Sigma}_{vu} \mapsto \Sigma_{\bar{y}b} = 40$

1. **Rata-rata bersyarat $\mathbb{E}[b \mid \bar{y} = 550]$:**
   Mulai dari rumus umum $\mathbb{E}[\mathbf{u} \mid \mathbf{v}] = \boldsymbol{\mu}_u + \boldsymbol{\Sigma}_{uv}\boldsymbol{\Sigma}_{vv}^{-1}(\mathbf{v} - \boldsymbol{\mu}_v)$, ganti simbolnya dengan $b$ dan $\bar{y}$, lalu substitusikan setiap angka:
   $$
   \begin{aligned}
   \mathbb{E}[b \mid \bar{y}] &= \mu_b + \Sigma_{b\bar{y}} \, \Sigma_{\bar{y}\bar{y}}^{-1} \, (\bar{y} - \mu_{\bar{y}}) && \text{[rumus simbolik dari Bagian 3]} \\
   &= 0 + 40 \cdot 50^{-1} \cdot (550 - 500) && \text{[substitusi } \mu_b = 0, \, \Sigma_{b\bar{y}} = 40, \, \Sigma_{\bar{y}\bar{y}} = 50, \, \bar{y} = 550, \, \mu_{\bar{y}} = 500\text{]} \\
   &= 0 + \frac{40}{50} \cdot 50 && \text{[karena } 50^{-1} = \frac{1}{50} \text{ dan } 550 - 500 = 50\text{]} \\
   &= 0.8 \times 50 = 40
   \end{aligned}
   $$
   Perhatikan bahwa meskipun selisih mentah sekolah adalah $+50$, dugaan bersyaratnya tertarik (*shrinkage*) menuju $0$ menjadi $+40$ karena sebagian selisih ($10$ dari $50$) berasal dari galat acak siswa $\bar{\epsilon}$, bukan murni kualitas sekolah.

2. **Ragam bersyarat $\operatorname{Var}(b \mid \bar{y})$:**
   Mulai dari rumus umum $\operatorname{Cov}(\mathbf{u} \mid \mathbf{v}) = \boldsymbol{\Sigma}_{uu} - \boldsymbol{\Sigma}_{uv}\boldsymbol{\Sigma}_{vv}^{-1}\boldsymbol{\Sigma}_{vu}$, ganti simbolnya dengan $b$ dan $\bar{y}$, lalu substitusikan setiap angka:
   $$
   \begin{aligned}
   \operatorname{Var}(b \mid \bar{y}) &= \Sigma_{bb} - \Sigma_{b\bar{y}} \, \Sigma_{\bar{y}\bar{y}}^{-1} \, \Sigma_{\bar{y}b} && \text{[rumus simbolik dari Bagian 3]} \\
   &= 40 - 40 \cdot 50^{-1} \cdot 40 && \text{[substitusi } \Sigma_{bb} = 40, \, \Sigma_{b\bar{y}} = 40, \, \Sigma_{\bar{y}\bar{y}} = 50, \, \Sigma_{\bar{y}b} = 40\text{]} \\
   &= 40 - \frac{40 \times 40}{50} && \text{[karena } 50^{-1} = \frac{1}{50}\text{]} \\
   &= 40 - \frac{1600}{50} = 40 - 32 = 8
   \end{aligned}
   $$
   Setelah melihat data $\bar{y}$, ragam ketidakpastian mengenai $b$ menyusut tajam dari $40$ menjadi $8$.

#### Catatan Pengantar: Mengenal BLUP (*Best Linear Unbiased Predictor*)

Nilai $\mathbb{E}[b \mid \bar{y} = 550] = 40$ yang baru saja dihitung di atas sebenarnya merupakan contoh paling sederhana dari **BLUP** (*best linear unbiased predictor*), yaitu rumus standar untuk menduga *random effects* tiap sekolah $\mathbf{b}_i$.

Arti setiap kata pada BLUP:
- ***Predictor* (bukan *Estimator*):** parameter *fixed effects* $\boldsymbol{\beta}$ berupa konstanta tetap sehingga penduganya disebut *estimator* (seperti BLUE untuk $\hat{\boldsymbol{\beta}}_{\text{GLS}}$). Sebaliknya, *random effects* $\mathbf{b}_i$ adalah **variabel acak** yang nilainya bervariasi antar sekolah, sehingga proses menduga realisasinya disebut **prediksi** dan penduganya disebut *predictor*.
- ***Linear*:** rumusnya berbentuk kombinasi linear dari vektor respon $\mathbf{y}_i$.
- ***Unbiased* (tak bias):** secara rata-rata, galat prediksinya tepat nol, yaitu $\mathbb{E}[\hat{\mathbf{b}}_i - \mathbf{b}_i] = \mathbf{0}$.
- ***Best* (terbaik):** di antara seluruh prediktor linear tak bias lainnya, BLUP memiliki ragam galat prediksi $\mathbb{E}[(\hat{\mathbf{b}}_i - \mathbf{b}_i)^2]$ yang paling kecil.

Di bawah asumsi normal multivariat, **rumus BLUP $\hat{\mathbf{b}}_i$ persis sama dengan rata-rata bersyarat $\mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]$** dari Teorema Distribusi Bersyarat Bagian 3. Dengan memetakan $\mathbf{u} = \mathbf{b}_i$ ($\boldsymbol{\mu}_u = \mathbf{0}$) dan $\mathbf{v} = \mathbf{y}_i$ ($\boldsymbol{\mu}_v = \mathbf{X}_i\boldsymbol{\beta}$, $\boldsymbol{\Sigma}_{uv} = \mathbf{D}\mathbf{Z}_i^\top$, $\boldsymbol{\Sigma}_{vv} = \mathbf{V}_i$), diperoleh bentuk umum BLUP pada LMM:

$$
\hat{\mathbf{b}}_i = \mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i] = \mathbf{D}\mathbf{Z}_i^\top \mathbf{V}_i^{-1}(\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta})
$$

Pada MERF (`hajjem-2014`, Bagian 2, PDF hlm. 4, Step 1(iv)) nanti, setiap iterasi algoritma EM memakai rumus BLUP yang sama, dengan $\mathbf{X}_i\boldsymbol{\beta}$ diganti oleh prediksi *random forest* $\hat{f}(\mathbf{X}_i)$. Penurunan formal sifat optimal BLUP akan dibahas tuntas di Modul 1 Subtopik 3 (`demidenko-2013`, Bab 3 Bagian 3.7, PDF hlm. 175 sampai 178).

---

### 5. Koneksi ke Skripsi

Dua rumus dari Subtopik 0.2 ini adalah tulang punggung langsung Modul 1 sampai Modul 4:
1. **Fungsi *log-likelihood* normal multivariat** menjadi dasar estimasi ML dan REML di Modul 1 (`demidenko-2013`, Bab 2 Bagian 2.2.2, PDF hlm. 78 sampai 79) serta kriteria konvergensi *generalized log-likelihood* (GLL) pada MERF di `merf.py` (`hajjem-2014`, Bagian 2, PDF hlm. 4, Persamaan 2).
2. **Teorema distribusi bersyarat normal multivariat** (dengan $\mathbf{u} = \mathbf{b}_i$ dan $\mathbf{v} = \mathbf{y}_i$) langsung melahirkan rumus **BLUP** $\hat{\mathbf{b}}_i = \mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]$ di Modul 1 serta **E-step algoritma EM** ($\mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]$ dan $\operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i)$) di Modul 2 dan MERF.

---

### 6. Latihan Cek Pemahaman (Subtopik 0.2)

1. Pada contoh 1 sekolah di Bagian 4 ($\Sigma_{bb} = 40$, $\bar{y} = 550$), bayangkan jumlah siswa yang diuji di sekolah tersebut jauh lebih sedikit sehingga ragam galat rata-rata siswa meningkat menjadi $\operatorname{Var}(\bar{\epsilon}) = 40$ (akibatnya $\Sigma_{\bar{y}\bar{y}} = 40 + 40 = 80$, sedangkan $\Sigma_{b\bar{y}}$ tetap $40$). Hitung $\mathbb{E}[b \mid \bar{y} = 550]$ dan $\operatorname{Var}(b \mid \bar{y})$. Apakah dugaan efek sekolah $b$ makin tertarik ke $0$ dibandingkan sebelumnya?
2. Pada penurunan *log-likelihood* normal multivariat untuk $M$ sekolah independen, sebutkan: (a) sifat logaritma apa yang mengubah hasil kali $\prod_{i=1}^M f(\mathbf{y}_i)$ menjadi penjumlahan $\sum_{i=1}^M \ln f(\mathbf{y}_i)$, dan (b) mengapa suku konstanta $-\frac{N}{2}\ln(2\pi)$ boleh diabaikan ketika kita mencari $\hat{\boldsymbol{\theta}}$ yang memaksimumkan $\ell(\boldsymbol{\theta})$?

#### Pembahasan Latihan (Subtopik 0.2)

**Nomor 1:**

Pemetaan simbol dari rumus umum Bagian 3 ($\mathbf{u} \mapsto b$, $\mathbf{v} \mapsto \bar{y}$):
- $\mu_b = 0$, $\mu_{\bar{y}} = 500$, $\bar{y} = 550$
- $\Sigma_{bb} = 40$, $\Sigma_{\bar{y}\bar{y}} = 40 + 40 = 80$, $\Sigma_{b\bar{y}} = \Sigma_{\bar{y}b} = 40$

1. **Rata-rata bersyarat $\mathbb{E}[b \mid \bar{y} = 550]$:**
   $$
   \begin{aligned}
   \mathbb{E}[b \mid \bar{y}] &= \mu_b + \Sigma_{b\bar{y}} \, \Sigma_{\bar{y}\bar{y}}^{-1} \, (\bar{y} - \mu_{\bar{y}}) && \text{[rumus simbolik dari Bagian 3]} \\
   &= 0 + 40 \cdot 80^{-1} \cdot (550 - 500) && \text{[substitusi } \mu_b = 0, \, \Sigma_{b\bar{y}} = 40, \, \Sigma_{\bar{y}\bar{y}} = 80, \, \bar{y} = 550, \, \mu_{\bar{y}} = 500\text{]} \\
   &= 0 + \frac{40}{80} \cdot 50 && \text{[karena } 80^{-1} = \frac{1}{80} \text{ dan } 550 - 500 = 50\text{]} \\
   &= 0.5 \times 50 = 25
   \end{aligned}
   $$

2. **Ragam bersyarat $\operatorname{Var}(b \mid \bar{y})$:**
   $$
   \begin{aligned}
   \operatorname{Var}(b \mid \bar{y}) &= \Sigma_{bb} - \Sigma_{b\bar{y}} \, \Sigma_{\bar{y}\bar{y}}^{-1} \, \Sigma_{\bar{y}b} && \text{[rumus simbolik dari Bagian 3]} \\
   &= 40 - 40 \cdot 80^{-1} \cdot 40 && \text{[substitusi } \Sigma_{bb} = 40, \, \Sigma_{b\bar{y}} = 40, \, \Sigma_{\bar{y}\bar{y}} = 80, \, \Sigma_{\bar{y}b} = 40\text{]} \\
   &= 40 - \frac{40 \times 40}{80} && \text{[karena } 80^{-1} = \frac{1}{80}\text{]} \\
   &= 40 - \frac{1600}{80} = 40 - 20 = 20
   \end{aligned}
   $$

3. **Interpretasi *shrinkage*:** ya, dugaan efek sekolah $b$ **semakin tertarik ke $0$** (turun dari $40$ menjadi $25$, meskipun selisih mentah $\bar{y} - 500$ sama-sama $+50$). Karena jumlah siswa lebih sedikit, galat rata-rata $\bar{\epsilon}$ makin besar sehingga informasi dari sekolah tersebut kurang presisi. Selain itu, sisa ragam ketidakpastian $\operatorname{Var}(b \mid \bar{y})$ juga lebih besar ($20$ dibandingkan $8$ sebelumnya).

**Nomor 2:**

- **(a)** Sifat yang dipakai adalah **Sifat Log 1 (perkalian menjadi penjumlahan)**: $\ln(a \cdot b) = \ln a + \ln b$, yang secara umum berlaku untuk $M$ faktor:
  $$
  \ell(\boldsymbol{\theta}) = \ln L(\boldsymbol{\theta}) = \ln\!\left(\prod_{i=1}^M f(\mathbf{y}_i)\right) = \sum_{i=1}^M \ln f(\mathbf{y}_i)
  $$
  Catatan istilah: yang dikalikan adalah **fungsi *likelihood*-nya** ($L(\boldsymbol{\theta}) = \prod_{i=1}^M f(\mathbf{y}_i)$), sedangkan setelah dikenai $\ln(\cdot)$ hasilnya menjadi **penjumlahan *log-likelihood*** per sekolah.
- **(b)** Suku $-\frac{N}{2}\ln(2\pi)$ adalah konstanta yang **tidak mengandung parameter $\boldsymbol{\theta}$**. Saat kita memaksimumkan $\ell(\boldsymbol{\theta})$ dengan menurunkan terhadap $\boldsymbol{\theta}$ lalu menyamakan dengan $\mathbf{0}$, turunan suku konstanta tersebut selalu $\mathbf{0}$, sehingga tidak memengaruhi nilai penduga $\hat{\boldsymbol{\theta}}$ yang diperoleh.
