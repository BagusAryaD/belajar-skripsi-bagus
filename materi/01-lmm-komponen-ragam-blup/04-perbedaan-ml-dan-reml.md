# Modul 1: Subtopik 1.4 (Perbedaan *Maximum Likelihood* dan *Restricted Maximum Likelihood*)

## 1. Konteks dan Definisi Formal

Pada Subtopik 0.2 dan 1.3, kita telah melihat bahwa fungsi *log-likelihood* standar (*Maximum Likelihood*, ML) menghasilkan estimator GLS $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ ketika komponen ragam $(\mathbf{D}, \sigma^2)$ diketahui. Namun, dalam praktik, komponen ragam $(\mathbf{D}, \sigma^2)$ juga harus diduga dari data.

Berdasarkan sumber utama `demidenko-2013` (Bab 2 Bagian 2.2.6, hlm. PDF 86), estimator ML untuk parameter ragam diketahui **memiliki bias ke bawah pada sampel terbatas**. Contoh paling sederhana terlihat pada regresi linear klasik $\mathbf{y} \sim \mathcal{N}_N(\mathbf{X}\boldsymbol{\beta}, \sigma^2 \mathbf{I}_N)$ dengan $N$ pengamatan dan $p$ koefisien regresi:
- Estimator MLE untuk ragam galat adalah $\hat{\sigma}_{\text{ML}}^2 = \frac{SS}{N}$ (dengan $SS = \|\mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}\|^2$ adalah jumlah kuadrat residual), yang menduga $\sigma^2$ terlalu rendah.
- Estimator tak biasnya adalah $\hat{\sigma}^2 = \frac{SS}{N - p}$, yang mengoreksi hilangnya $p$ derajat bebas (*degrees of freedom*) karena kita telah menggunakan data yang sama untuk menduga vektor $\boldsymbol{\beta} \in \mathbb{R}^{p \times 1}$.

Untuk mengatasi bias ke bawah tersebut pada LMM, Patterson dan Thompson (1971) serta Harville (1974) mengusulkan metode ***Restricted Maximum Likelihood* (REML)** atau ***Residual Maximum Likelihood* (RML)**, yang kemudian diterapkan pada LMM oleh Laird dan Ware (1982) (`demidenko-2013`, Bab 2 Bagian 2.2.6, hlm. PDF 86). Gagasan utamanya adalah memaksimumkan fungsi *log-likelihood* bukan dari vektor respon asli $\mathbf{y}$, melainkan dari **vektor residual GLS** $\hat{\mathbf{e}} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}_{\text{GLS}}$ yang distribusinya sudah bebas dari $\boldsymbol{\beta}$.

> [!NOTE] Konvensi Notasi
> Pada `demidenko-2013` (Bab 2 Bagian 2.2.6, hlm. PDF 86–88), jumlah pengamatan total ditulis $N_T$, jumlah klaster ditulis $N$, jumlah prediktor *fixed effects* ditulis $m$, dan matriks kovarians terskala ditulis $\mathbf{V}_{i,\text{dem}} = \sigma^{-2}\mathbf{V}_i$. Dalam catatan ini, kita menggunakan notasi skripsi yang konsisten: $N$ untuk total siswa, $M$ untuk jumlah sekolah, $p$ untuk jumlah prediktor *fixed effects*, dan $\mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$ tak terskala.

---

## 2. Penurunan Fungsi *Log-Likelihood* REML Langkah demi Langkah

Tinjau bentuk tumpukan (*stacked form*) LMM untuk seluruh $N$ siswa dari $M$ sekolah (`demidenko-2013`, Bab 2 Bagian 2.2.6, hlm. PDF 87):

$$
\mathbf{y} \sim \mathcal{N}_N(\mathbf{X}\boldsymbol{\beta}, \mathbf{V}), \qquad \mathbf{V} = \operatorname{diag}(\mathbf{V}_1, \mathbf{V}_2, \dots, \mathbf{V}_M)
$$

Keterangan simbol dan dimensi:
- $\mathbf{y} \in \mathbb{R}^{N \times 1}$: vektor respon seluruh siswa.
- $\mathbf{X} \in \mathbb{R}^{N \times p}$: matriks desain *fixed effects* berperingkat penuh (*full column rank*, $\operatorname{rank}(\mathbf{X}) = p$).
- $\boldsymbol{\beta} \in \mathbb{R}^{p \times 1}$: vektor parameter *fixed effects*.
- $\mathbf{V} \in \mathbb{R}^{N \times N}$: matriks kovarians marginal blok-diagonal yang bergantung pada parameter komponen ragam $\boldsymbol{\theta} = (\mathbf{D}, \sigma^2)$.

### 2.1 Langkah 1: Membuktikan Independensi $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ dan Residual $\hat{\mathbf{e}}$

Definisikan estimator GLS dan vektor residual GLS sebagai fungsi linear dari $\mathbf{y}$:

$$
\hat{\boldsymbol{\beta}}_{\text{GLS}} = \left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right)^{-1} \mathbf{X}^\top \mathbf{V}^{-1} \mathbf{y}, \qquad \hat{\mathbf{e}} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}_{\text{GLS}} = \left[\mathbf{I}_N - \mathbf{X}\left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right)^{-1}\mathbf{X}^\top \mathbf{V}^{-1}\right]\mathbf{y}
$$

Misalkan $\mathbf{P}_V = \mathbf{I}_N - \mathbf{X}(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{V}^{-1} \in \mathbb{R}^{N \times N}$ sehingga $\hat{\mathbf{e}} = \mathbf{P}_V \mathbf{y}$. Sekarang kita hitung kovarians antara $\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{y}$ dan $\hat{\mathbf{e}}$ (`demidenko-2013`, Bab 2 Bagian 2.2.6, hlm. PDF 87):

$$
\begin{aligned}
\operatorname{Cov}\left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{y}, \, \hat{\mathbf{e}}\right)
&= \operatorname{Cov}\left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{y}, \, \mathbf{P}_V \mathbf{y}\right) \\
&= \left(\mathbf{X}^\top \mathbf{V}^{-1}\right) \operatorname{Cov}(\mathbf{y}) \, \mathbf{P}_V^\top \\
&= \mathbf{X}^\top \mathbf{V}^{-1} \mathbf{V} \left[\mathbf{I}_N - \mathbf{V}^{-1}\mathbf{X}\left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right)^{-1}\mathbf{X}^\top\right] \\
&= \mathbf{X}^\top \left[\mathbf{I}_N - \mathbf{V}^{-1}\mathbf{X}\left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right)^{-1}\mathbf{X}^\top\right] \\
&= \mathbf{X}^\top - \left(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\right)\left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right)^{-1}\mathbf{X}^\top \\
&= \mathbf{X}^\top - \mathbf{I}_p \mathbf{X}^\top = \mathbf{0}_{p \times N}
\end{aligned}
$$

Catatan sifat pada langkah di atas:
- *Sifat transformasi linear kovarians*: $\operatorname{Cov}(\mathbf{A}\mathbf{y}, \mathbf{B}\mathbf{y}) = \mathbf{A}\operatorname{Cov}(\mathbf{y})\mathbf{B}^\top$.
- *Sifat transpos produk matriks dan simetri*: $(\mathbf{A}\mathbf{B}\mathbf{C})^\top = \mathbf{C}^\top \mathbf{B}^\top \mathbf{A}^\top$, serta $\mathbf{V}^{-1}$ dan $(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}$ simetris.
- *Sifat invers*: $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}_N$ dan $(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})(\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})^{-1} = \mathbf{I}_p$.

Karena $\hat{\boldsymbol{\beta}}_{\text{GLS}} = (\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X})^{-1} (\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y})$ hanyalah perkalian matriks konstan dengan $\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y}$, maka $\operatorname{Cov}(\hat{\boldsymbol{\beta}}_{\text{GLS}}, \hat{\mathbf{e}}) = \mathbf{0}_{p \times N}$. Karena keduanya merupakan transformasi linear dari vektor normal multivariat $\mathbf{y}$, kovarians nol menyiratkan bahwa **$\hat{\boldsymbol{\beta}}_{\text{GLS}}$ dan $\hat{\mathbf{e}}$ saling independen**.

### 2.2 Langkah 2: Mengurangkan *Log-Likelihood* $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ dari *Log-Likelihood* $\mathbf{y}$

Karena $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ dan $\hat{\mathbf{e}}$ saling independen, fungsi *likelihood* bersama terfaktorisasi menjadi $L(\mathbf{y}) = L(\hat{\mathbf{e}}) \cdot L(\hat{\boldsymbol{\beta}}_{\text{GLS}})$, sehingga dalam skala logaritma (`demidenko-2013`, Bab 2 Bagian 2.2.6, hlm. PDF 87):

$$
\ell(\hat{\mathbf{e}}; \boldsymbol{\theta}) = \ell(\mathbf{y}; \boldsymbol{\beta}, \boldsymbol{\theta}) - \ell(\hat{\boldsymbol{\beta}}_{\text{GLS}}; \boldsymbol{\beta}, \boldsymbol{\theta})
$$

- *Sifat logaritma hasil bagi*: $\ln(a / b) = \ln a - \ln b$.

Kita ketahui dua distribusi normal multivariat berikut:
1. $\mathbf{y} \sim \mathcal{N}_N(\mathbf{X}\boldsymbol{\beta}, \mathbf{V})$, sehingga (mengabaikan konstanta $\pi$):
   $$
   \ell(\mathbf{y}; \boldsymbol{\beta}, \boldsymbol{\theta}) = -\frac{1}{2} \left[ \ln |\mathbf{V}| + (\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^\top \mathbf{V}^{-1} (\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) \right]
   $$
2. $\hat{\boldsymbol{\beta}}_{\text{GLS}} \sim \mathcal{N}_p\left(\boldsymbol{\beta}, \, (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}\right)$, sehingga (dengan $|\mathbf{A}^{-1}| = |\mathbf{A}|^{-1} \implies \ln |(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}| = -\ln |\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}|$):
   $$
   \ell(\hat{\boldsymbol{\beta}}_{\text{GLS}}; \boldsymbol{\beta}, \boldsymbol{\theta}) = -\frac{1}{2} \left[ -\ln |\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}| + (\hat{\boldsymbol{\beta}}_{\text{GLS}} - \boldsymbol{\beta})^\top \mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X} (\hat{\boldsymbol{\beta}}_{\text{GLS}} - \boldsymbol{\beta}) \right]
   $$

Selanjutnya, gunakan identitas dekomposisi bentuk kuadratik (`demidenko-2013`, Persamaan 2.48, hlm. PDF 87):

$$
(\mathbf{y} - \mathbf{X}\boldsymbol{\beta})^\top \mathbf{V}^{-1} (\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \hat{\mathbf{e}}^\top \mathbf{V}^{-1} \hat{\mathbf{e}} + (\hat{\boldsymbol{\beta}}_{\text{GLS}} - \boldsymbol{\beta})^\top \mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X} (\hat{\boldsymbol{\beta}}_{\text{GLS}} - \boldsymbol{\beta})
$$

Ketika $\ell(\hat{\boldsymbol{\beta}}_{\text{GLS}})$ dikurangkan dari $\ell(\mathbf{y})$, suku kuadratik yang mengandung $\boldsymbol{\beta}$ **saling meniadakan secara persis**, dan kita memperoleh **fungsi *log-likelihood* REML** (`demidenko-2013`, Persamaan 2.49–2.50, hlm. PDF 87–88):

$$
\ell_{\text{REML}}(\boldsymbol{\theta}) = -\frac{1}{2} \left[ \ln |\mathbf{V}| + \ln \left|\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right| + \hat{\mathbf{e}}^\top \mathbf{V}^{-1} \hat{\mathbf{e}} \right]
$$

Atau, karena $\mathbf{V} = \operatorname{diag}(\mathbf{V}_1, \dots, \mathbf{V}_M)$ berbentuk blok-diagonal, ditulis per sekolah:

$$
\ell_{\text{REML}}(\boldsymbol{\theta}) = \underbrace{-\frac{1}{2} \sum_{i=1}^{M} \left[ \ln |\mathbf{V}_i| + (\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}})^\top \mathbf{V}_i^{-1} (\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}}) \right]}_{\ell_{\text{ML}}(\boldsymbol{\theta}) \text{ (tanpa konstanta } 2\pi\text{)}} - \frac{1}{2} \ln \left| \sum_{i=1}^{M} \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{X}_i \right|
$$

Keterangan simbol dan dimensi:
- $\ell_{\text{ML}}(\boldsymbol{\theta}) \in \mathbb{R}$: fungsi *log-likelihood* ML standar.
- $\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X} = \sum_{i=1}^{M} \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{X}_i \in \mathbb{R}^{p \times p}$: matriks informasi *fixed effects*.
- $-\frac{1}{2} \ln \left| \mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X} \right|$: **suku penalti REML** yang mengoreksi derajat bebas yang dipakai untuk mengestimasi $p$ parameter *fixed effects*.

### 2.3 Ilustrasi Mini Matriks $\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}$ dan Asal-Usul Determinan Positif

Sebagai ilustrasi mini untuk $p = 2$ (intersep dan satu prediktor ESCS $x_{ij}$), matriks $\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}$ selalu berukuran $2 \times 2$ berapapun jumlah siswanya:

$$
\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X} = \sum_{i=1}^{M} \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{X}_i = \begin{bmatrix} s_{00} & s_{01} \\ s_{01} & s_{11} \end{bmatrix}_{2 \times 2}, \qquad \left|\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right| = s_{00} s_{11} - s_{01}^2
$$

**Asal-usul sifat matriks (mengapa $\ln |\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}|$ selalu terdefinisi):**
Matriks $\mathbf{V}$ bersifat simetris definit positif, sehingga inversnya $\mathbf{V}^{-1}$ juga simetris definit positif (artinya $\mathbf{w}^\top \mathbf{V}^{-1} \mathbf{w} > 0$ untuk setiap vektor $\mathbf{w} \neq \mathbf{0}$). Karena $\mathbf{X} \in \mathbb{R}^{N \times p}$ diasumsikan berperingkat penuh (*full column rank*), untuk setiap vektor $\mathbf{u} \in \mathbb{R}^{p \times 1}$ tak nol berlaku $\mathbf{w} = \mathbf{X}\mathbf{u} \neq \mathbf{0}$. Akibatnya:

$$
\mathbf{u}^\top \left(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right) \mathbf{u} = (\mathbf{X}\mathbf{u})^\top \mathbf{V}^{-1} (\mathbf{X}\mathbf{u}) > 0
$$

Ini membuktikan bahwa $\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}$ adalah matriks **simetris definit positif**, sehingga seluruh nilai eigennya positif, determinannya pasti positif ($|\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}| > 0$), dan logaritma naturalnya $\ln |\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}|$ terjamin ada dan bernilai riil.

> [!NOTE] Hubungan dengan Bentuk Terskala pada `demidenko-2013` (Persamaan 2.51, hlm. PDF 88)
> Karena $\mathbf{V}_i = \sigma^2 \mathbf{V}_{i,\text{dem}}$, maka $\mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{X}_i = \sigma^{-2} \mathbf{X}_i^\top \mathbf{V}_{i,\text{dem}}^{-1} \mathbf{X}_i$. Menggunakan sifat determinan $|c \mathbf{A}| = c^p |\mathbf{A}|$ untuk matriks $p \times p$:
> $$
> -\frac{1}{2} \ln \left|\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right| = -\frac{1}{2} \ln \left(\sigma^{-2p} \left|\mathbf{X}^\top \mathbf{V}_{\text{dem}}^{-1} \mathbf{X}\right|\right) = +\frac{p}{2} \ln \sigma^2 - \frac{1}{2} \ln \left|\mathbf{X}^\top \mathbf{V}_{\text{dem}}^{-1} \mathbf{X}\right|
> $$
> Suku $+\frac{p}{2}\ln\sigma^2$ inilah yang bergabung dengan $-\frac{N}{2}\ln\sigma^2$ pada $\ell_{\text{ML}}$ menjadi $-\frac{N - p}{2}\ln\sigma^2$ (`demidenko-2013`, Persamaan 2.50 dan 2.52, hlm. PDF 88), sehingga penyebut estimator ragam galat berubah dari $N$ (pada ML) menjadi $N - p$ (pada REML)! Selain itu, `demidenko-2013` (hlm. PDF 87–88) juga mencatat bahwa REML dapat diturunkan secara Bayesian dengan mengintegralkan keluar $\boldsymbol{\beta}$ menggunakan *prior* seragam (*marginal ML*).

---

## 3. Perbandingan Sistematis ML vs REML

| Aspek | *Maximum Likelihood* (ML) | *Restricted Maximum Likelihood* (REML) |
|---|---|---|
| **Fungsi objektif** | $\ell_{\text{ML}}(\boldsymbol{\theta})$ dari vektor respon $\mathbf{y}$ | $\ell_{\text{REML}}(\boldsymbol{\theta}) = \ell_{\text{ML}}(\boldsymbol{\theta}) - \frac{1}{2}\ln\lvert\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}\rvert$ dari residual $\hat{\mathbf{e}}$ |
| **Koreksi derajat bebas** | Tidak ada (membagi $N$) | Ada (membagi $N - p$ untuk $\hat{\sigma}^2$, mengoreksi $p$ parameter *fixed effects*) |
| **Bias komponen ragam ($\hat{\mathbf{D}}, \hat{\sigma}^2$)** | **Bias ke bawah** pada sampel kecil atau $p$ besar | **Jauh lebih tak bias** (bahkan tepat tak bias pada data seimbang) |
| **Perbandingan model beda *fixed effects* (LRT / AIC / BIC)** | **Boleh (wajib dipakai)** karena $\ell_{\text{ML}}$ mengukur *likelihood* dari data $\mathbf{y}$ yang sama | **Tidak boleh** karena suku $-\frac{1}{2}\ln\lvert\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{X}\rvert$ berubah saat kolom $\mathbf{X}$ berubah sehingga dua nilai $\ell_{\text{REML}}$ tidak sebanding |
| **Perbandingan model beda *random effects* (dengan $\mathbf{X}$ sama)** | Boleh | **Boleh dan disarankan** karena komponen ragam lebih tak bias |
| **Perilaku sampel besar ($N \to \infty$)** | **Setara secara asimtotik** dengan REML (`demidenko-2013`, Bab 3 Bagian 3.6.3, Proposition 19, hlm. PDF 174) | **Setara secara asimtotik** dengan ML saat $N \gg p$ |

---

## 4. Ilustrasi Numerik Mini: Dampak Koreksi Derajat Bebas pada Sampel Kecil vs Skala PISA

Misalkan kita membandingkan estimator ragam galat $\hat{\sigma}_{\text{ML}}^2$ dan $\hat{\sigma}_{\text{REML}}^2$ pada rumus profil (`demidenko-2013`, Persamaan 2.52, hlm. PDF 88):

$$
\hat{\sigma}_{\text{ML}}^2 = \frac{SS_V}{N}, \qquad \hat{\sigma}_{\text{REML}}^2 = \frac{SS_V}{N - p}
$$

dengan $SS_V = \sum_{i=1}^{M} (\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}})^\top \mathbf{V}_{i,\text{dem}}^{-1} (\mathbf{y}_i - \mathbf{X}_i \hat{\boldsymbol{\beta}}_{\text{GLS}})$ adalah jumlah kuadrat residual terbobot.

### 4.1 Kasus A: Sampel Kecil ($N = 20$ siswa, $p = 5$ parameter *fixed effects*)

- Peta simbol: $N = 20$, $p = 5$, dan misalkan $SS_V = 15\,000$.
- Substitusi angka ke rumus simbolik:
  $$
  \hat{\sigma}_{\text{ML}}^2 = \frac{15\,000}{20} = 750
  $$
  $$
  \hat{\sigma}_{\text{REML}}^2 = \frac{15\,000}{20 - 5} = \frac{15\,000}{15} = 1000
  $$
- **Interpretasi:** Pada sampel kecil ($N = 20$) dengan $p = 5$, estimator ML menduga ragam galat sebesar $750$, yakni **$25\%$ lebih rendah** daripada estimator REML ($1000$). Bias ke bawah ini sangat terasa apabila kita menguji signifikansi atau melaporkan proporsi ragam.

### 4.2 Kasus B: Skala Data PISA 2025 ($N = 13\,250$ siswa, $p = 20$ parameter *fixed effects*)

- Peta simbol: $N = 13\,250$ (sesuai ukuran data eksplorasi sains PISA pada folder `Analisis/scie/01_klaster/`), $p = 20$, dan misalkan $SS_V = 39\,900\,000$.
- Substitusi angka ke rumus simbolik:
  $$
  \hat{\sigma}_{\text{ML}}^2 = \frac{39\,900\,000}{13\,250} \approx 3011{,}32
  $$
  $$
  \hat{\sigma}_{\text{REML}}^2 = \frac{39\,900\,000}{13\,250 - 20} = \frac{39\,900\,000}{13\,230} \approx 3015{,}87
  $$
- **Interpretasi:** Selisih relatif antara ML dan REML menyusut drastis menjadi hanya $\frac{3015{,}87 - 3011{,}32}{3015{,}87} \approx 0{,}15\%$. Ini mengilustrasikan secara langsung **Proposition 19** (`demidenko-2013`, Bab 3 Bagian 3.6.3, hlm. PDF 174): seiring membesarnya $N$ relatif terhadap $p$, kontribusi suku koreksi $-\frac{1}{2}\ln|\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}|$ menuju nol per pengamatan sehingga ML dan REML menghasilkan dugaan yang hampir identik.

---

## 5. Koneksi ke Skripsi

1. **Pada model pembanding HLM (`WeMix` / `lme4`):** ketika membandingkan dua spesifikasi model yang berbeda struktur prediktor *fixed effects*-nya (misalnya model kosong vs model dengan prediktor level siswa dan sekolah) menggunakan uji rasio *likelihood* (LRT) atau AIC/BIC, estimasi harus menggunakan **ML**. Namun, untuk melaporkan komponen ragam akhir ($\hat{\tau}_0^2, \hat{\sigma}^2$) dan *standard error* koefisien, **REML** adalah standar baku (`demidenko-2013`, Bab 2 Bagian 2.2.7, hlm. PDF 89).
2. **Mengapa MERF (`merf.py`) memakai pendekatan ML (bukan REML)?** Pada MERF, bagian *fixed effects* linear $\mathbf{X}_i\boldsymbol{\beta}$ digantikan oleh ensemble pohon *random forest* $\hat{f}(\mathbf{X}_i)$ yang non-parametrik. Karena tidak ada matriks desain linear $\mathbf{X}$ berdimensi $N \times p$ yang tetap untuk membentuk penalti $-\frac{1}{2}\ln|\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}|$, pembaruan komponen ragam $\hat{\mathbf{D}}$ dan $\hat{\sigma}^2$ pada algoritma EM MERF menggunakan rumus **ML**. Berkat kesetaraan asimtotik ML dan REML (`demidenko-2013`, Proposition 19, hlm. PDF 174) dan besarnya ukuran sampel PISA 2025 ($N = 13\,250$ siswa dari $M = 419$ sekolah), bias sampel terbatas pada ML menjadi sangat kecil dan dapat diabaikan secara praktis.

---

## 6. Latihan Pemahaman Singkat

1. **(Hitung mini):** Misalkan pada sebuah studi kecil dengan $N = 30$ siswa dari $M = 5$ sekolah dan $p = 6$ parameter *fixed effects*, diperoleh jumlah kuadrat residual terbobot $SS_V = 24\,000$. Hitunglah $\hat{\sigma}_{\text{ML}}^2$ dan $\hat{\sigma}_{\text{REML}}^2$, serta berapa persen bias ke bawah ML relatif terhadap REML!
2. **(Konseptual):** Seorang peneliti ingin menguji apakah penambahan 3 variabel level sekolah (status negeri/swasta, rasio guru-siswa, dan indeks fasilitas) ke dalam model *fixed effects* LMM meningkatkan kecocokan model secara signifikan menggunakan *Likelihood Ratio Test* (LRT). Bolehkah peneliti tersebut membandingkan nilai *log-likelihood* dari hasil estimasi **REML** kedua model? Jelaskan alasannya mengacu pada rumus $\ell_{\text{REML}}$!

#### Pembahasan Latihan (Subtopik 1.4)

1. **Perhitungan $\hat{\sigma}_{\text{ML}}^2$, $\hat{\sigma}_{\text{REML}}^2$, dan persentase bias ke bawah:**
   - **Rumus simbolik umum:**
     $$
     \hat{\sigma}_{\text{ML}}^2 = \frac{SS_V}{N}, \qquad \hat{\sigma}_{\text{REML}}^2 = \frac{SS_V}{N - p}, \qquad \text{Bias relatif} = \frac{\hat{\sigma}_{\text{REML}}^2 - \hat{\sigma}_{\text{ML}}^2}{\hat{\sigma}_{\text{REML}}^2} \times 100\%
     $$
   - **Peta simbol:** $N = 30$, $p = 6$, dan $SS_V = 24\,000$.
   - **Substitusi angka:**
     $$
     \hat{\sigma}_{\text{ML}}^2 = \frac{24\,000}{30} = 800
     $$
     $$
     \hat{\sigma}_{\text{REML}}^2 = \frac{24\,000}{30 - 6} = \frac{24\,000}{24} = 1000
     $$
     $$
     \text{Bias relatif} = \frac{1000 - 800}{1000} \times 100\% = \frac{200}{1000} \times 100\% = 20\%
     $$
   - **Kesimpulan:** Estimator ML menduga ragam galat sebesar $800$, yaitu **$20\%$ lebih rendah** dibandingkan estimator REML ($1000$), persis sebesar proporsi derajat bebas yang hilang ($p / N = 6 / 30 = 20\%$).

2. **Bolehkah membandingkan model beda *fixed effects* dengan REML?**
   **Tidak boleh.** Pada rumus:
   $$
   \ell_{\text{REML}}(\boldsymbol{\theta}) = \ell_{\text{ML}}(\boldsymbol{\theta}) - \frac{1}{2} \ln \left|\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}\right|
   $$
   suku koreksi $-\frac{1}{2}\ln |\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{X}|$ secara eksplisit bergantung pada matriks desain *fixed effects* $\mathbf{X}$. Saat peneliti menambahkan 3 variabel level sekolah, dimensi dan isi matriks $\mathbf{X}$ berubah sehingga vektor residual $\hat{\mathbf{e}} = \mathbf{y} - \mathbf{X}\hat{\boldsymbol{\beta}}_{\text{GLS}}$ yang menjadi basis $\ell_{\text{REML}}$ pada kedua model tidak lagi sama. Karena dievaluasi pada data residual yang berbeda, kedua nilai $\ell_{\text{REML}}$ tidak sebanding untuk *Likelihood Ratio Test* (LRT). Prosedur yang benar adalah **mengestimasi kedua model dengan ML** saat melakukan LRT/AIC/BIC untuk memilih struktur *fixed effects*, kemudian mengestimasi ulang model terpilih dengan **REML** untuk melaporkan komponen ragam ($\hat{\tau}_0^2, \hat{\sigma}^2$) dan *standard error* akhir.
