# Modul 2.2: Penurunan E-Step pada Algoritma EM untuk LMM

## Momen Bersyarat dan Ekspektasi Bentuk Kuadratik

---

### 1. Konteks dan Besaran yang Dibutuhkan di E-Step

Pada Subtopik 2.1, kita telah menurunkan fungsi *complete-data log-likelihood* untuk $M$ sekolah dengan total $N = \sum_{i=1}^{M} n_i$ siswa (`demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 118–119; `hajjem-2011`, Bagian 2.1, hlm. PDF 2):

$$
\ell_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b}) = C - \frac{N}{2}\ln\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^{M} \boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i - \frac{M}{2}\ln|\mathbf{D}| - \frac{1}{2}\sum_{i=1}^{M} \mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i
$$

dengan $\boldsymbol{\epsilon}_i = \mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i\mathbf{b}_i \in \mathbb{R}^{n_i \times 1}$ dan $\boldsymbol{\theta} = (\boldsymbol{\beta}, \sigma^2, \mathbf{D})$.

Pada iterasi ke-$r$, **E-step (*Expectation step*)** membentuk fungsi $Q(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(r-1)})$ dengan mengambil ekspektasi bersyarat dari $\ell_{\text{com}}$ terhadap distribusi bersyarat $\mathbf{b}_i \mid \mathbf{y}_i$ menggunakan parameter dari iterasi sebelumnya $\boldsymbol{\theta}^{(r-1)} = (\hat{\boldsymbol{\beta}}^{(r-1)}, \hat{\sigma}^{2(r-1)}, \hat{\mathbf{D}}^{(r-1)})$. Untuk menyederhanakan penulisan pada subtopik ini, kita menuliskan $\mathbb{E}[\cdot \mid \mathbf{y}_i]$ dan $\operatorname{Cov}(\cdot \mid \mathbf{y}_i)$ sebagai ekspektasi dan kovarians bersyarat pada $\boldsymbol{\theta}^{(r-1)}$.

Dengan menerapkan sifat *trace* untuk skalar ($\mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i = \operatorname{tr}(\mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i) = \operatorname{tr}(\mathbf{D}^{-1}\mathbf{b}_i\mathbf{b}_i^\top)$) serta sifat linearitas ekspektasi dan *trace*:

$$
Q\left(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(r-1)}\right) = C - \frac{N}{2}\ln\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^{M} \mathbb{E}\!\left[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \;\middle|\; \mathbf{y}_i\right] - \frac{M}{2}\ln|\mathbf{D}| - \frac{1}{2}\sum_{i=1}^{M} \operatorname{tr}\!\left(\mathbf{D}^{-1}\,\mathbb{E}\!\left[\mathbf{b}_i\mathbf{b}_i^\top \;\middle|\; \mathbf{y}_i\right]\right)
$$

Artinya, seluruh tugas E-step pada LMM bermuara pada menghitung tepat **dua ekspektasi bentuk kuadratik** untuk setiap sekolah $i = 1, \dots, M$:
1. $\mathbb{E}\!\left[\mathbf{b}_i \mathbf{b}_i^\top \;\middle|\; \mathbf{y}_i\right] \in \mathbb{R}^{q \times q}$ (untuk memperbarui $\mathbf{D}$ pada M-step).
2. $\mathbb{E}\!\left[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \;\middle|\; \mathbf{y}_i\right] \in \mathbb{R}$ (untuk memperbarui $\sigma^2$ pada M-step).

---

### 2. Distribusi Bersyarat $\mathbf{b}_i \mid \mathbf{y}_i$: Momen Pertama dan Kedua

Dari asumsi LMM ($\mathbf{b}_i \sim \mathcal{N}_q(\mathbf{0}, \mathbf{D})$, $\boldsymbol{\epsilon}_i \sim \mathcal{N}_{n_i}(\mathbf{0}, \sigma^2\mathbf{I}_{n_i})$, $\mathbf{b}_i \perp \boldsymbol{\epsilon}_i$) dan hasil $\operatorname{Cov}(\mathbf{b}_i, \mathbf{y}_i) = \mathbf{D}\mathbf{Z}_i^\top$ yang telah diturunkan pada Subtopik 1.3 (`demidenko-2013`, Bab 3 Bagian 3.7, hlm. PDF 176), vektor gabungan $(\mathbf{b}_i^\top, \mathbf{y}_i^\top)^\top$ mengikuti distribusi normal multivariat:

$$
\begin{bmatrix} \mathbf{b}_i \\ \mathbf{y}_i \end{bmatrix} \sim \mathcal{N}_{q + n_i}\!\left( \begin{bmatrix} \mathbf{0}_{q \times 1} \\ \mathbf{X}_i\boldsymbol{\beta} \end{bmatrix}, \; \begin{bmatrix} \mathbf{D} & \mathbf{D}\mathbf{Z}_i^\top \\ \mathbf{Z}_i\mathbf{D} & \mathbf{V}_i \end{bmatrix} \right)
$$

**Ilustrasi isi matriks gabungan ukuran mini ($q = 1, n_i = 2$, model *random intercept*):**
Dengan $\mathbf{Z}_i = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$, $\mathbf{D} = \tau_0^2$, dan $\mathbf{V}_i = \begin{bmatrix} \tau_0^2 + \sigma^2 & \tau_0^2 \\ \tau_0^2 & \tau_0^2 + \sigma^2 \end{bmatrix}$, matriks kovarians gabungan berukuran $3 \times 3$ tersebut berbentuk:

$$
\operatorname{Cov}\!\left(\begin{bmatrix} b_i \\ y_{i1} \\ y_{i2} \end{bmatrix}\right) =
\begin{bmatrix}
\tau_0^2 & \tau_0^2 & \tau_0^2 \\
\tau_0^2 & \tau_0^2 + \sigma^2 & \tau_0^2 \\
\tau_0^2 & \tau_0^2 & \tau_0^2 + \sigma^2
\end{bmatrix}_{3 \times 3}
$$

Sekarang terapkan teorema distribusi bersyarat normal multivariat dari Subtopik 0.2 ($\mathbf{u} \mid \mathbf{v} \sim \mathcal{N}(\boldsymbol{\mu}_u + \boldsymbol{\Sigma}_{uv}\boldsymbol{\Sigma}_{vv}^{-1}(\mathbf{v}-\boldsymbol{\mu}_v), \, \boldsymbol{\Sigma}_{uu} - \boldsymbol{\Sigma}_{uv}\boldsymbol{\Sigma}_{vv}^{-1}\boldsymbol{\Sigma}_{vu})$) dengan $\mathbf{u} = \mathbf{b}_i$ dan $\mathbf{v} = \mathbf{y}_i$:

1. **Rata-rata bersyarat (momen pertama / BLUP):**
   $$
   \hat{\mathbf{b}}_i = \mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i] = \mathbf{0} + \mathbf{D}\mathbf{Z}_i^\top \mathbf{V}_i^{-1}\left(\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta}\right) = \mathbf{D}\mathbf{Z}_i^\top \mathbf{V}_i^{-1}\left(\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta}\right)
   $$
2. **Kovarians bersyarat (momen kedua terpusat):**
   $$
   \boldsymbol{\Omega}_i = \operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i) = \mathbf{D} - \mathbf{D}\mathbf{Z}_i^\top \mathbf{V}_i^{-1}\mathbf{Z}_i\mathbf{D}
   $$

Keterangan simbol dan dimensi:
- $\hat{\mathbf{b}}_i \in \mathbb{R}^{q \times 1}$: ekspektasi bersyarat (BLUP) *random effects* sekolah ke-$i$.
- $\boldsymbol{\Omega}_i \in \mathbb{R}^{q \times q}$: matriks kovarians bersyarat (*posterior covariance*) $\mathbf{b}_i$ setelah mengamati data $\mathbf{y}_i$.
- $\mathbf{V}_i = \mathbf{Z}_i\mathbf{D}\mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i} \in \mathbb{R}^{n_i \times n_i}$: matriks kovarians marginal sekolah ke-$i$.

#### Bentuk Reduksi Dimensi ($q \times q$) dan Asal-Usul Sifat Definit Positif $\boldsymbol{\Omega}_i$

Dari kesamaan aljabar BLUP yang telah kita buktikan pada Subtopik 1.3 ($\mathbf{D}\mathbf{Z}_i^\top \mathbf{V}_i^{-1} = (\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})^{-1}\mathbf{Z}_i^\top$), kita dapat menyederhanakan $\boldsymbol{\Omega}_i$ langkah demi langkah (`demidenko-2013`, Bab 2 Bagian 2.2.3 Persamaan 2.25, hlm. PDF 80, dan Bagian 2.12 Persamaan 2.121, hlm. PDF 119):

$$
\begin{aligned}
\boldsymbol{\Omega}_i
&= \mathbf{D} - \left(\mathbf{D}\mathbf{Z}_i^\top \mathbf{V}_i^{-1}\right)\mathbf{Z}_i\mathbf{D} \\
&= \mathbf{D} - \left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)^{-1}\mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} \\
&= \left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)^{-1} \left[\left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)\mathbf{D} - \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D}\right] \\
&= \left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)^{-1} \left[\mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D} + \sigma^2 \mathbf{I}_q - \mathbf{Z}_i^\top \mathbf{Z}_i \mathbf{D}\right] \\
&= \sigma^2 \left(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)^{-1}
\end{aligned}
$$

- *Sifat penyamaan faktor invers kiri*: $\mathbf{D} = (\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})^{-1}(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})\mathbf{D}$.
- *Sifat invers*: $\mathbf{D}^{-1}\mathbf{D} = \mathbf{I}_q$.

**Asal-usul sifat matriks:** karena $\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}$ telah terbukti simetris definit positif (Subtopik 1.3) dan $\sigma^2 > 0$, maka inversnya $\boldsymbol{\Omega}_i = \sigma^2(\mathbf{Z}_i^\top \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1})^{-1}$ **pasti simetris definit positif**! Sifat inilah yang dipakai `demidenko-2013` (Persamaan 2.121, hlm. PDF 119) untuk membuktikan bahwa pembaruan $\hat{\mathbf{D}}^{(r)}$ pada EM tidak pernah menjadi negatif.

Khusus pada model *random intercept* ($q = 1$, $\mathbf{Z}_i^\top \mathbf{Z}_i = n_i$, $\mathbf{D} = \tau_0^2$), rumus ini langsung menyederhana menjadi skalar yang sangat intuitif:

$$
\Omega_i = \operatorname{Var}(b_i \mid \mathbf{y}_i) = \frac{\sigma^2}{n_i + \sigma^2 / \tau_0^2} = \frac{\sigma^2 \tau_0^2}{n_i \tau_0^2 + \sigma^2} = (1 - \lambda_i)\tau_0^2
$$

dengan $\lambda_i = \frac{n_i \tau_0^2}{n_i \tau_0^2 + \sigma^2}$ adalah faktor *shrinkage*. Perhatikan maknanya: semakin banyak siswa $n_i$ di sekolah ke-$i$, semakin besar $\lambda_i$ mendekati $1$, dan semakin kecil ketidakpastian tersisa $\operatorname{Var}(b_i \mid \mathbf{y}_i) \to 0$.

---

### 3. Penurunan Dua Ekspektasi Bentuk Kuadratik untuk M-Step

#### 3.1 Ekspektasi Kuadrat *Random Effects*: $\mathbb{E}\!\left[\mathbf{b}_i \mathbf{b}_i^\top \;\middle|\; \mathbf{y}_i\right]$

Gunakan definisi matriks kovarians bersyarat $\operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i) = \mathbb{E}[\mathbf{b}_i \mathbf{b}_i^\top \mid \mathbf{y}_i] - \mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]\,\mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]^\top$. Pindahkan suku kedua ke ruas kiri:

$$
\mathbb{E}\!\left[\mathbf{b}_i \mathbf{b}_i^\top \;\middle|\; \mathbf{y}_i\right] = \hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \boldsymbol{\Omega}_i = \hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \left(\mathbf{D} - \mathbf{D}\mathbf{Z}_i^\top \mathbf{V}_i^{-1}\mathbf{Z}_i\mathbf{D}\right)
$$

Bentuk inilah yang langsung muncul pada rumus pembaruan $\hat{\mathbf{D}}_{(r)}$ di `hajjem-2011` (Bagian 2.1, Step 2, hlm. PDF 2).

#### 3.2 Ekspektasi Jumlah Kuadrat Galat: $\mathbb{E}\!\left[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \;\middle|\; \mathbf{y}_i\right]$

Definisikan vektor residual terduga $\hat{\boldsymbol{\epsilon}}_i = \mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i\hat{\mathbf{b}}_i \in \mathbb{R}^{n_i \times 1}$. Kita dapat menguraikan galat sejati $\boldsymbol{\epsilon}_i$ dengan menambah dan mengurangkan $\mathbf{Z}_i\hat{\mathbf{b}}_i$:

$$
\boldsymbol{\epsilon}_i = \mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i\mathbf{b}_i = \underbrace{\left(\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i\hat{\mathbf{b}}_i\right)}_{\hat{\boldsymbol{\epsilon}}_i} - \mathbf{Z}_i\left(\mathbf{b}_i - \hat{\mathbf{b}}_i\right)
$$

Sekarang hitung $\mathbb{E}\!\left[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \;\middle|\; \mathbf{y}_i\right]$ langkah demi langkah (ingat: bersyarat $\mathbf{y}_i$, vektor $\hat{\boldsymbol{\epsilon}}_i$ bersifat konstan karena hanya fungsi dari $\mathbf{y}_i$):

$$
\begin{aligned}
\mathbb{E}\!\left[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \;\middle|\; \mathbf{y}_i\right]
&= \mathbb{E}\!\left[\left(\hat{\boldsymbol{\epsilon}}_i - \mathbf{Z}_i(\mathbf{b}_i - \hat{\mathbf{b}}_i)\right)^\top \left(\hat{\boldsymbol{\epsilon}}_i - \mathbf{Z}_i(\mathbf{b}_i - \hat{\mathbf{b}}_i)\right) \;\middle|\; \mathbf{y}_i\right] \\
&= \hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i - 2\hat{\boldsymbol{\epsilon}}_i^\top \mathbf{Z}_i \underbrace{\mathbb{E}\!\left[\mathbf{b}_i - \hat{\mathbf{b}}_i \;\middle|\; \mathbf{y}_i\right]}_{\hat{\mathbf{b}}_i - \hat{\mathbf{b}}_i = \mathbf{0}} + \mathbb{E}\!\left[(\mathbf{b}_i - \hat{\mathbf{b}}_i)^\top \mathbf{Z}_i^\top \mathbf{Z}_i (\mathbf{b}_i - \hat{\mathbf{b}}_i) \;\middle|\; \mathbf{y}_i\right] \\
&= \hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i + \mathbb{E}\!\left[\operatorname{tr}\!\left(\mathbf{Z}_i^\top \mathbf{Z}_i (\mathbf{b}_i - \hat{\mathbf{b}}_i)(\mathbf{b}_i - \hat{\mathbf{b}}_i)^\top\right) \;\middle|\; \mathbf{y}_i\right] \\
&= \hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i + \operatorname{tr}\!\left(\mathbf{Z}_i^\top \mathbf{Z}_i \, \mathbb{E}\!\left[(\mathbf{b}_i - \hat{\mathbf{b}}_i)(\mathbf{b}_i - \hat{\mathbf{b}}_i)^\top \;\middle|\; \mathbf{y}_i\right]\right) \\
&= \hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i + \operatorname{tr}\!\left(\mathbf{Z}_i^\top \mathbf{Z}_i \boldsymbol{\Omega}_i\right) = \hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i + \operatorname{tr}\!\left(\mathbf{Z}_i \boldsymbol{\Omega}_i \mathbf{Z}_i^\top\right)
\end{aligned}
$$

Catatan sifat pada langkah di atas:
- *Sifat transpos skalar*: $(\mathbf{b}_i - \hat{\mathbf{b}}_i)^\top \mathbf{Z}_i^\top \hat{\boldsymbol{\epsilon}}_i = \hat{\boldsymbol{\epsilon}}_i^\top \mathbf{Z}_i (\mathbf{b}_i - \hat{\mathbf{b}}_i)$.
- *Sifat siklik trace*: untuk skalar $\mathbf{v}^\top \mathbf{A} \mathbf{v} = \operatorname{tr}(\mathbf{v}^\top \mathbf{A} \mathbf{v}) = \operatorname{tr}(\mathbf{A}\mathbf{v}\mathbf{v}^\top)$, dan $\operatorname{tr}(\mathbf{Z}_i^\top \mathbf{Z}_i \boldsymbol{\Omega}_i) = \operatorname{tr}(\mathbf{Z}_i \boldsymbol{\Omega}_i \mathbf{Z}_i^\top)$.
- *Sifat pertukaran ekspektasi dan trace*: $\mathbb{E}[\operatorname{tr}(\mathbf{A}\mathbf{W})] = \operatorname{tr}(\mathbf{A}\,\mathbb{E}[\mathbf{W}])$ karena keduanya operator linear.

#### 3.3 Menyederhanakan $\operatorname{tr}(\mathbf{Z}_i \boldsymbol{\Omega}_i \mathbf{Z}_i^\top)$ Menjadi Bentuk `hajjem-2011` / MERF

Dari definisi $\mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$, kita tulis $\mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top = \mathbf{V}_i - \sigma^2 \mathbf{I}_{n_i}$. Substitusikan ke $\mathbf{Z}_i \boldsymbol{\Omega}_i \mathbf{Z}_i^\top = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top - (\mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top)\mathbf{V}_i^{-1}(\mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top)$:

$$
\begin{aligned}
\mathbf{Z}_i \boldsymbol{\Omega}_i \mathbf{Z}_i^\top
&= (\mathbf{V}_i - \sigma^2 \mathbf{I}_{n_i}) - (\mathbf{V}_i - \sigma^2 \mathbf{I}_{n_i})\mathbf{V}_i^{-1}(\mathbf{V}_i - \sigma^2 \mathbf{I}_{n_i}) \\
&= (\mathbf{V}_i - \sigma^2 \mathbf{I}_{n_i}) - (\mathbf{I}_{n_i} - \sigma^2 \mathbf{V}_i^{-1})(\mathbf{V}_i - \sigma^2 \mathbf{I}_{n_i}) \\
&= (\mathbf{V}_i - \sigma^2 \mathbf{I}_{n_i}) - (\mathbf{V}_i - 2\sigma^2 \mathbf{I}_{n_i} + \sigma^4 \mathbf{V}_i^{-1}) \\
&= \sigma^2 \mathbf{I}_{n_i} - \sigma^4 \mathbf{V}_i^{-1} = \sigma^2 \left(\mathbf{I}_{n_i} - \sigma^2 \mathbf{V}_i^{-1}\right)
\end{aligned}
$$

- *Sifat distributif matriks dan invers*: $(\mathbf{V}_i - \sigma^2 \mathbf{I}_{n_i})\mathbf{V}_i^{-1} = \mathbf{V}_i\mathbf{V}_i^{-1} - \sigma^2 \mathbf{V}_i^{-1} = \mathbf{I}_{n_i} - \sigma^2 \mathbf{V}_i^{-1}$.

Ambil *trace* kedua ruas menggunakan linearitas *trace* dan $\operatorname{tr}(\mathbf{I}_{n_i}) = n_i$:

$$
\operatorname{tr}\!\left(\mathbf{Z}_i \boldsymbol{\Omega}_i \mathbf{Z}_i^\top\right) = \sigma^2 \left[n_i - \sigma^2 \operatorname{tr}\!\left(\mathbf{V}_i^{-1}\right)\right]
$$

Sehingga diperoleh rumus lengkap ekspektasi jumlah kuadrat galat pada E-step:

$$
\mathbb{E}\!\left[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \;\middle|\; \mathbf{y}_i\right] = \hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i + \sigma^2 \left[n_i - \sigma^2 \operatorname{tr}\!\left(\mathbf{V}_i^{-1}\right)\right]
$$

---

### 4. Ilustrasi Numerik Mini (Menyambung Sekolah A dari Subtopik 1.3)

Kita gunakan kembali data **Sekolah A** dari Subtopik 1.3 ($n_A = 2$ siswa, $q = 1$, $\mathbf{Z}_A = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$) dengan parameter sementara $\hat{\beta}_0 = 480$, $\tau_0^2 = 800$, $\sigma^2 = 1600$, vektor skor $\mathbf{y}_A = \begin{bmatrix} 520 \\ 560 \end{bmatrix}$, dan hasil yang sudah dihitung sebelumnya: $\hat{b}_A = +30$ serta $\mathbf{V}_A^{-1} = \frac{1}{6400}\begin{bmatrix} 3 & -1 \\ -1 & 3 \end{bmatrix}$.

1. **Hitung ragam bersyarat $\Omega_A = \operatorname{Var}(b_A \mid \mathbf{y}_A)$:**
   - Rumus simbolik: $\Omega_A = \frac{\sigma^2 \tau_0^2}{n_A \tau_0^2 + \sigma^2}$.
   - Peta simbol: $n_A = 2$, $\tau_0^2 = 800$, $\sigma^2 = 1600$.
   - Substitusi angka:
     $$
     \Omega_A = \frac{1600 \cdot 800}{2 \cdot 800 + 1600} = \frac{1\,280\,000}{3200} = 400
     $$
   *(Verifikasi cepat: $\lambda_A = 0{,}50$, maka $(1 - \lambda_A)\tau_0^2 = (1 - 0{,}50)(800) = 400$, tepat sama.)*

2. **Hitung $\mathbb{E}[b_A^2 \mid \mathbf{y}_A]$:**
   - Rumus simbolik: $\mathbb{E}[b_A^2 \mid \mathbf{y}_A] = \hat{b}_A^2 + \Omega_A$.
   - Peta simbol: $\hat{b}_A = 30$, $\Omega_A = 400$.
   - Substitusi angka:
     $$
     \mathbb{E}[b_A^2 \mid \mathbf{y}_A] = 30^2 + 400 = 900 + 400 = 1300
     $$

3. **Hitung vektor residual terduga $\hat{\boldsymbol{\epsilon}}_A$ dan $\hat{\boldsymbol{\epsilon}}_A^\top \hat{\boldsymbol{\epsilon}}_A$:**
   - Rumus simbolik: $\hat{\boldsymbol{\epsilon}}_A = \mathbf{y}_A - \hat{\beta}_0 \mathbf{1}_2 - \mathbf{Z}_A \hat{b}_A$.
   - Substitusi angka:
     $$
     \hat{\boldsymbol{\epsilon}}_A = \begin{bmatrix} 520 \\ 560 \end{bmatrix} - 480\begin{bmatrix} 1 \\ 1 \end{bmatrix} - 30\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 520 - 510 \\ 560 - 510 \end{bmatrix} = \begin{bmatrix} 10 \\ 50 \end{bmatrix}
     $$
     $$
     \hat{\boldsymbol{\epsilon}}_A^\top \hat{\boldsymbol{\epsilon}}_A = 10^2 + 50^2 = 100 + 2500 = 2600
     $$

4. **Hitung suku koreksi *trace* dengan dua cara (verifikasi kesetaraan):**
   - **Cara 1** ($\operatorname{tr}(\mathbf{Z}_A \Omega_A \mathbf{Z}_A^\top)$):
     $$
     \mathbf{Z}_A \Omega_A \mathbf{Z}_A^\top = \begin{bmatrix} 1 \\ 1 \end{bmatrix} (400) \begin{bmatrix} 1 & 1 \end{bmatrix} = \begin{bmatrix} 400 & 400 \\ 400 & 400 \end{bmatrix} \implies \operatorname{tr}\!\left(\mathbf{Z}_A \Omega_A \mathbf{Z}_A^\top\right) = 400 + 400 = 800
     $$
   - **Cara 2** ($\sigma^2[n_A - \sigma^2 \operatorname{tr}(\mathbf{V}_A^{-1})]$):
     - Peta simbol: $\sigma^2 = 1600$, $n_A = 2$, dan $\operatorname{tr}(\mathbf{V}_A^{-1}) = \frac{3 + 3}{6400} = \frac{6}{6400}$.
     - Substitusi angka:
       $$
       1600 \left[ 2 - 1600 \cdot \frac{6}{6400} \right] = 1600 \left[ 2 - 1{,}5 \right] = 1600 \times 0{,}5 = 800
       $$
   Kedua cara menghasilkan nilai persis sama ($800$).

5. **Hasil akhir $\mathbb{E}[\boldsymbol{\epsilon}_A^\top \boldsymbol{\epsilon}_A \mid \mathbf{y}_A]$:**
   - Rumus simbolik: $\mathbb{E}[\boldsymbol{\epsilon}_A^\top \boldsymbol{\epsilon}_A \mid \mathbf{y}_A] = \hat{\boldsymbol{\epsilon}}_A^\top \hat{\boldsymbol{\epsilon}}_A + \operatorname{tr}(\mathbf{Z}_A \Omega_A \mathbf{Z}_A^\top)$.
   - Substitusi angka: $2600 + 800 = 3400$.

---

### 5. Koneksi ke Skripsi

1. **Kesamaan langsung dengan `hajjem-2011`, `hajjem-2014`, dan `merf.py`:** Kedua hasil E-step di atas ($\hat{\mathbf{b}}_i\hat{\mathbf{b}}_i^\top + \boldsymbol{\Omega}_i$ dan $\hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i + \sigma^2[n_i - \sigma^2 \operatorname{tr}(\mathbf{V}_i^{-1})]$) adalah persis isi suku penjumlahan pada Step 2 algoritma MERF (`hajjem-2014`, Bagian 2, hlm. PDF 4).
2. **Catatan kritis tentang salah cetak di `hajjem-2011` dan `hajjem-2014`:** pada `hajjem-2011` (Bagian 2.1, Step 2, hlm. PDF 2) dan `hajjem-2014` (Bagian 2, Step 2, hlm. PDF 4), tertulis $\operatorname{trace}(\hat{\mathbf{V}}_{i(r-1)})$ tanpa tanda invers pangkat $-1$. Dari penurunan aljabar di Bagian 3.3 dan verifikasi numerik di Bagian 4, jelas bahwa yang benar secara matematis adalah **$\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})$**.

---

## 6. Latihan Pemahaman Singkat

1. **(Hitung mini):** Pada model *random intercept* ($q = 1$), diketahui sebuah sekolah E memiliki $n_E = 4$ siswa, $\tau_0^2 = 500$, $\sigma^2 = 2000$, dan prediksi BLUP $\hat{b}_E = +20$. Hitunglah:
   - Ragam bersyarat $\Omega_E = \operatorname{Var}(b_E \mid \mathbf{y}_E)$ menggunakan rumus skalar $\frac{\sigma^2 \tau_0^2}{n_E \tau_0^2 + \sigma^2}$.
   - Ekspektasi kuadrat $\mathbb{E}[b_E^2 \mid \mathbf{y}_E]$ dan suku koreksi *trace* $\operatorname{tr}(\mathbf{Z}_E \Omega_E \mathbf{Z}_E^\top) = n_E \Omega_E$.
2. **(Konseptual):** Perhatikan rumus $\operatorname{Var}(b_i \mid \mathbf{y}_i) = (1 - \lambda_i)\tau_0^2$. Apa yang terjadi pada besarnya suku koreksi $\operatorname{Var}(b_i \mid \mathbf{y}_i)$ jika jumlah siswa $n_i$ pada sebuah sekolah sangat besar ($n_i \to \infty$)? Jelaskan maknanya secara intuitif!

#### Pembahasan Latihan (Subtopik 2.2)

1. **Perhitungan ragam bersyarat $\Omega_E$, $\mathbb{E}[b_E^2 \mid \mathbf{y}_E]$, dan suku koreksi *trace*:**
   - **Peta simbol:** $n_E = 4$, $\tau_0^2 = 500$, $\sigma^2 = 2000$, dan $\hat{b}_E = +20$.
   - **Ragam bersyarat $\Omega_E$:**
     - Rumus simbolik: $\Omega_E = \operatorname{Var}(b_E \mid \mathbf{y}_E) = \frac{\sigma^2 \tau_0^2}{n_E \tau_0^2 + \sigma^2}$.
     - Substitusi angka:
       $$
       \Omega_E = \frac{2000 \cdot 500}{4 \cdot 500 + 2000} = \frac{1\,000\,000}{2000 + 2000} = \frac{1\,000\,000}{4000} = 250
       $$
     *(Verifikasi cepat: $\lambda_E = \frac{4 \cdot 500}{4000} = 0{,}50$, sehingga $(1 - \lambda_E)\tau_0^2 = (1 - 0{,}50)(500) = 250$.)*
   - **Ekspektasi kuadrat $\mathbb{E}[b_E^2 \mid \mathbf{y}_E]$:**
     - Rumus simbolik: $\mathbb{E}[b_E^2 \mid \mathbf{y}_E] = \hat{b}_E^2 + \Omega_E$.
     - Substitusi angka:
       $$
       \mathbb{E}[b_E^2 \mid \mathbf{y}_E] = 20^2 + 250 = 400 + 250 = 650
       $$
   - **Suku koreksi *trace* $\operatorname{tr}(\mathbf{Z}_E \Omega_E \mathbf{Z}_E^\top)$:**
     - Rumus simbolik: $\operatorname{tr}(\mathbf{Z}_E \Omega_E \mathbf{Z}_E^\top) = n_E \Omega_E$.
     - Substitusi angka:
       $$
       \operatorname{tr}\!\left(\mathbf{Z}_E \Omega_E \mathbf{Z}_E^\top\right) = 4 \cdot 250 = 1000
       $$

2. **Perilaku $\operatorname{Var}(b_i \mid \mathbf{y}_i)$ saat $n_i \to \infty$:**
   Ketika jumlah siswa di sekolah ke-$i$ membesar ($n_i \to \infty$), faktor *shrinkage* $\lambda_i = \frac{n_i \tau_0^2}{n_i \tau_0^2 + \sigma^2} = \frac{\tau_0^2}{\tau_0^2 + \sigma^2/n_i} \to 1$. Akibatnya, ragam bersyarat $\operatorname{Var}(b_i \mid \mathbf{y}_i) = (1 - \lambda_i)\tau_0^2 \to 0$. Secara intuitif, semakin banyak siswa yang diamati di sekolah ke-$i$, semakin besar informasi yang tersedia untuk menduga efek sekolah $b_i$, sehingga ketidakpastian tersisa atas $b_i$ mengecil menuju nol dan prediksi BLUP $\hat{b}_i$ semakin mendekati nilai sejatinya $b_i$.
