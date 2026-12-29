# Modul 5.1: Sifat Laten IRT dan Penarikan PV

## Subtopik 5.1: Model *Item Response Theory*, *Latent Regression*, dan Penarikan 10 *Plausible Values*

**Sumber primer utama:** `oecd-2024-pisa2022-tr` (Bab 11, PDF hlm. 220 sampai 221 dan 224 sampai 227, tercetak hlm. 218 sampai 219 dan 222 sampai 225) serta `von-davier-2009` (file lokal: `IERI_Monograph_Volume_02_Chapter_01.pdf`, PDF hlm. 1 sampai 20, tercetak hlm. 9 sampai 28).
**Sumber pendamping:** `rubin-1987` (file lokal: `Donald B. Rubin_1987.pdf`, Bab 3 Bagian 3.1, PDF hlm. 102 sampai 103, tercetak hlm. 75 sampai 76) dan `oecd-2026-pisa2025-tr-draft` (Bab 25, PDF hlm. 154 sampai 156).

---

### 1. Konteks: Mengapa Skor PISA Bersifat Laten dan Berbentuk *Plausible Values*?

Pada asesmen berskala besar internasional seperti *Programme for International Student Assessment* (PISA), tujuan utamanya adalah menduga karakteristik distribusi kemampuan pada tingkat populasi dan subpopulasi, bukan menerbitkan nilai rapor individu siswa (`von-davier-2009`, PDF hlm. 2 sampai 4). Agar beban tes tetap masuk akal namun cakupan konten domain luas, PISA menerapkan **desain matriks renggang** (*sparse matrix sampling* atau *rotated booklet design*): setiap siswa hanya mengerjakan sebagian kecil butir soal dari bank soal keseluruhan (`huang-2024-pv`, PDF hlm. 4, `oecd-2024-pisa2022-tr`, Bab 11, PDF hlm. 224 sampai 225).

Akibatnya, kemampuan sejati siswa ke-$v$, dilambangkan $\theta_v$, merupakan **variabel laten** yang tidak pernah teramati secara langsung. Yang teramati dari siswa ke-$v$ hanyalah dua hal:

1. **Vektor respon butir soal** $\mathbf{x}_v$ yang jumlah butirnya relatif sedikit untuk setiap siswa.
2. **Vektor kovariat latar belakang** $\mathbf{y}_v$ yang diperoleh dari kuesioner konteks siswa dan sekolah (misalnya status sosial-ekonomi, jenis kelamin, kelas, atau sarana belajar).

Karena setiap siswa hanya menjawab sedikit butir soal, estimasi kemampuan individu memiliki ketidakpastian pengukuran yang tidak bisa diabaikan (`von-davier-2009`, PDF hlm. 5 sampai 6). Dalam kerangka *multiple imputation* dari `rubin-1987` (Bab 3 Bagian 3.1, PDF hlm. 102 sampai 103), kemampuan laten $\theta_v$ diperlakukan sebagai data yang hilang (*missing data*). Oleh sebab itu, alih-alih memberikan satu angka pasti untuk setiap siswa, PISA memberikan $M = 10$ tarikan acak (*random draws*) dari distribusi posterior kemampuan siswa tersebut. Kesepuluh nilai itulah yang disebut ***plausible values*** (PV) (`oecd-2024-pisa2022-tr`, Bab 11, PDF hlm. 225 dan 227).

> **Padanan Notasi Indeks:** Pada `oecd-2024-pisa2022-tr` (Bab 11, PDF hlm. 220 sampai 227), indeks $v = 1, \dots, N$ melambangkan siswa, indeks $i = 1, \dots, n$ melambangkan butir soal, $\mathbf{x}_v$ adalah vektor respon butir soal, dan $\mathbf{y}_v$ adalah vektor kovariat latar belakang. Hati-hati agar tidak tertukar dengan notasi Modul 1 sampai 4 serta Modul 6, yaitu $\mathbf{y}_i$ berarti vektor variabel respon (skor) dan $\mathbf{X}_i$ berarti matriks prediktor. Di Subtopik 5.1 dan 5.2, kita mempertahankan notasi asli Bab 11 OECD ($\mathbf{x}_v$ untuk respon butir, $\mathbf{y}_v$ untuk kovariat latar belakang, $\boldsymbol{\theta}_v$ untuk kemampuan laten) agar pembacaan lintas PDF langsung sejajar.

---

### 2. Komponen Pertama: Model *Item Response Theory* (IRT)

Untuk menghubungkan kemampuan laten skalar $\theta_v$ pada satu domain dengan jawaban teramati siswa ke-$v$ pada butir soal ke-$i$, PISA memakai model *item response theory* (IRT) unidimensi multi-kelompok (`oecd-2024-pisa2022-tr`, Bab 11, PDF hlm. 220, tercetak hlm. 218):

1. **Butir dikotomi (benar atau salah):** digunakan *two-parameter logistic model* (2PLM), yaitu (`oecd-2024-pisa2022-tr`, Bab 11, `Formula 11.1`, PDF hlm. 220):
   $$P(x_{vi} = 1 \mid \theta_v, b_i, a_i) = \frac{\exp\!\big(D a_i (\theta_v - b_i)\big)}{1 + \exp\!\big(D a_i (\theta_v - b_i)\big)}$$
   Daftar simbol dan dimensi:
   - $x_{vi} \in \{0, 1\}$: skor respon siswa ke-$v$ pada butir dikotomi ke-$i$ (skalar biner).
   - $\theta_v \in \mathbb{R}$: parameter kemampuan laten siswa ke-$v$ pada domain terkait (skalar).
   - $b_i \in \mathbb{R}$: parameter tingkat kesulitan butir ke-$i$ (skalar).
   - $a_i > 0$: parameter daya pembeda (*discrimination*) butir ke-$i$ (skalar).
   - $D = 1{,}7$: konstanta penskalaan logistik (`oecd-2024-pisa2022-tr`, PDF hlm. 220).

2. **Butir politomi (skor berjenjang $0, 1, \dots, m_i$):** digunakan *generalized partial credit model* (GPCM) (`oecd-2024-pisa2022-tr`, Bab 11, `Formula 11.2`, PDF hlm. 220):
   $$P(x_{vi} = k \mid \theta_v, b_i, a_i, \mathbf{d}_i) = \frac{\exp\!\left\{\sum_{r=0}^{k} D a_i (\theta_v - b_i + d_{ir})\right\}}{\sum_{u=0}^{m_i} \exp\!\left\{\sum_{r=0}^{u} D a_i (\theta_v - b_i + d_{ir})\right\}}$$
   Daftar simbol dan dimensi:
   - $k \in \{0, 1, \dots, m_i\}$: kategori skor yang dicapai siswa ke-$v$ pada butir ke-$i$ (skalar cacahan).
   - $d_{ir} \in \mathbb{R}$: parameter ambang (*step parameter*) kategori ke-$r$ butir ke-$i$, dengan kendala $d_{i0} = 0$ dan $\sum_{r=1}^{m_i} d_{ir} = 0$.
   - $\mathbf{d}_i = (d_{i1}, \dots, d_{im_i})^\top \in \mathbb{R}^{m_i \times 1}$: vektor parameter ambang butir ke-$i$.

   Jika $m_i = 1$ (hanya dua kategori skor $0$ dan $1$), maka kendala $\sum_{r=1}^{1} d_{ir} = 0$ memaksa $d_{i1} = 0$ sehingga GPCM menyusut persis menjadi 2PLM.

3. **Fungsi kemungkinan pola respon butir (`conditional independence`):** berdasarkan asumsi independensi lokal (*conditional independence*), peluang jawaban siswa pada suatu butir hanya bergantung pada $\theta_v$ serta parameter butirnya, tidak bergantung pada jawaban butir lain maupun kovariat latar belakang (`oecd-2024-pisa2022-tr`, Bab 11, `Formula 11.3`, PDF hlm. 221):
   $$P(\mathbf{x}_v \mid \theta_v, \boldsymbol{\beta}_{\text{IRT}}) = \prod_{i=1}^{n} P(x_{vi} \mid \theta_v, \boldsymbol{\beta}_{\text{IRT}, i})$$
   Daftar simbol dan dimensi:
   - $\mathbf{x}_v = (x_{v1}, x_{v2}, \dots, x_{vn})^\top \in \mathbb{R}^{n \times 1}$: vektor pola respon siswa ke-$v$ atas $n$ butir yang dikerjakannya.
   - $\boldsymbol{\beta}_{\text{IRT}, i}$: vektor parameter butir ke-$i$ (misalnya $(a_i, b_i)^\top \in \mathbb{R}^{2 \times 1}$ untuk 2PLM).
   - $\boldsymbol{\beta}_{\text{IRT}}$: kumpulan seluruh parameter butir pada domain terkait.

   Pada skala laten multivariat dengan $D_{\text{dom}}$ domain kognitif (misalnya membaca, matematika, sains), kemampuan siswa ke-$v$ menjadi vektor $\boldsymbol{\theta}_v \in \mathbb{R}^{D_{\text{dom}} \times 1}$, dan karena butir pada tiap domain saling independen secara lokal bersyarat pada vektor $\boldsymbol{\theta}_v$, fungsi kemungkinan gabungan tetap berupa perkalian atas seluruh domain dan butir.

---

### 3. Komponen Kedua: *Multivariate Latent Regression* dan Distribusi Posterior

Setelah parameter butir $\boldsymbol{\beta}_{\text{IRT}}$ dikalibrasi secara tetap (*fixed item parameters*) (`oecd-2024-pisa2022-tr`, Bab 11, PDF hlm. 221 dan 225), PISA menggabungkan informasi dari jawaban tes $\mathbf{x}_v$ dan informasi dari kuesioner konteks $\mathbf{y}_v$ melalui **Teorema Bayes**.

#### 3.1. Ilustrasi Bentuk Vektor dan Matriks Ukuran Mini

Untuk memudahkan visualisasi, misalkan terdapat $D_{\text{dom}} = 2$ domain kognitif (misalnya sains dan matematika) serta $p = 3$ kovariat latar belakang (intersep, indeks sosial-ekonomi `ESCS`, dan indikator jenis kelamin). Bentuk eksplisit tiap objek untuk siswa ke-$v$ adalah:

$$\boldsymbol{\theta}_v = \begin{bmatrix} \theta_{v,1} \\ \theta_{v,2} \end{bmatrix} \in \mathbb{R}^{2 \times 1}, \qquad \mathbf{y}_v = \begin{bmatrix} 1 \\ y_{v,1} \\ y_{v,2} \end{bmatrix} \in \mathbb{R}^{3 \times 1}$$

$$\mathbf{\Gamma} = \begin{bmatrix} \gamma_{01} & \gamma_{02} \\ \gamma_{11} & \gamma_{12} \\ \gamma_{21} & \gamma_{22} \end{bmatrix} \in \mathbb{R}^{3 \times 2}, \qquad \mathbf{\Sigma} = \begin{bmatrix} \sigma_{11} & \sigma_{12} \\ \sigma_{21} & \sigma_{22} \end{bmatrix} \in \mathbb{R}^{2 \times 2}$$

Hasil perkalian $\mathbf{\Gamma}^\top \mathbf{y}_v$ berdimensi $(2 \times 3)(3 \times 1) = 2 \times 1$, yaitu vektor rataan prior kemampuan siswa ke-$v$:

$$\mathbf{\Gamma}^\top \mathbf{y}_v = \begin{bmatrix} \gamma_{01} + \gamma_{11} y_{v,1} + \gamma_{21} y_{v,2} \\ \gamma_{02} + \gamma_{12} y_{v,1} + \gamma_{22} y_{v,2} \end{bmatrix} \in \mathbb{R}^{2 \times 1}$$

Dalam praktik PISA yang sebenarnya, vektor $\mathbf{y}_v$ tidak berisi variabel mentah satu per satu, melainkan ratusan skor komponen utama (*principal component* hasil *principal component analysis* / PCA atas seluruh jawaban kuesioner konteks siswa, indikator sekolah, dan variabel desain) agar tetap menangkap hampir seluruh ragam latar belakang sambil menghindari masalah multikolinearitas (`oecd-2024-pisa2022-tr`, Bab 11, PDF hlm. 226).

#### 3.2. Prior Normal Multivariat (*Latent Regression*)

PISA mengasumsikan bahwa kemampuan laten multivariat $\boldsymbol{\theta}_v$ bersyarat pada kovariat latar belakang $\mathbf{y}_v$ mengikuti distribusi normal multivariat (`oecd-2024-pisa2022-tr`, Bab 11, `Formula 11.8`, PDF hlm. 226, tercetak hlm. 224):

$$p(\boldsymbol{\theta}_v \mid \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma}) \sim N_{D_{\text{dom}}}\!\left(\mathbf{\Gamma}^\top \mathbf{y}_v, \, \mathbf{\Sigma}\right)$$

Secara eksplisit, fungsi densitas normal multivariatnya (lihat kembali Modul 0 Subtopik 0.2) adalah:

$$p(\boldsymbol{\theta}_v \mid \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma}) = (2\pi)^{-D_{\text{dom}}/2} \lvert \mathbf{\Sigma} \rvert^{-1/2} \exp\!\left\{-\frac{1}{2}(\boldsymbol{\theta}_v - \mathbf{\Gamma}^\top \mathbf{y}_v)^\top \mathbf{\Sigma}^{-1} (\boldsymbol{\theta}_v - \mathbf{\Gamma}^\top \mathbf{y}_v)\right\}$$

Daftar simbol dan dimensi:
- $\boldsymbol{\theta}_v \in \mathbb{R}^{D_{\text{dom}} \times 1}$: vektor kemampuan laten siswa ke-$v$ lintas $D_{\text{dom}}$ domain.
- $\mathbf{y}_v \in \mathbb{R}^{p \times 1}$: vektor kovariat latar belakang (termasuk elemen $1$ untuk intersep).
- $\mathbf{\Gamma} \in \mathbb{R}^{p \times D_{\text{dom}}}$: matriks koefisien regresi laten (*latent regression coefficients*).
- $\mathbf{\Sigma} \in \mathbb{R}^{D_{\text{dom}} \times D_{\text{dom}}}$: matriks ragam-kovarians residual kemampuan laten setelah mengondisikan pada $\mathbf{y}_v$.

**Asal-usul sifat matriks $\mathbf{\Sigma}$:** karena $\mathbf{\Sigma} = \operatorname{Cov}(\boldsymbol{\theta}_v - \mathbf{\Gamma}^\top \mathbf{y}_v \mid \mathbf{y}_v)$ adalah matriks kovarians, elemen ke-$(r, s)$-nya memenuhi $\sigma_{rs} = \mathbb{E}[e_{vr} e_{vs}] = \mathbb{E}[e_{vs} e_{vr}] = \sigma_{sr}$ sehingga $\mathbf{\Sigma}$ pasti **simetris**. Untuk setiap vektor tak nol $\mathbf{c} \in \mathbb{R}^{D_{\text{dom}} \times 1}$, berlaku $\mathbf{c}^\top \mathbf{\Sigma} \mathbf{c} = \operatorname{Var}(\mathbf{c}^\top \mathbf{e}_v) \ge 0$. Selama tidak ada satu domain yang merupakan kombinasi linear eksak dari domain lain, berlaku $\mathbf{c}^\top \mathbf{\Sigma} \mathbf{c} > 0$, sehingga $\mathbf{\Sigma}$ bersifat **definit positif**. Akibatnya, $\lvert \mathbf{\Sigma} \rvert > 0$ dan invers $\mathbf{\Sigma}^{-1}$ dijamin ada.

#### 3.3. Penurunan Posterior Melalui Teorema Bayes dan Estimasi $(\hat{\mathbf{\Gamma}}, \hat{\mathbf{\Sigma}})$

Menurut `oecd-2024-pisa2022-tr` (Bab 11, `Formula 11.7`, PDF hlm. 226), distribusi posterior kemampuan laten siswa ke-$v$ setelah mengamati pola respon butir $\mathbf{x}_v$ dan kovariat latar belakang $\mathbf{y}_v$ adalah:

$$\begin{aligned}
P(\boldsymbol{\theta}_v \mid \mathbf{x}_v, \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma}) &= \frac{P(\mathbf{x}_v \mid \boldsymbol{\theta}_v, \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma}) \, p(\boldsymbol{\theta}_v \mid \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma})}{P(\mathbf{x}_v \mid \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma})} \\
&\quad \text{[sifat: definisi peluang bersyarat / Teorema Bayes, } P(A \mid B, C) = P(B \mid A, C)P(A \mid C)/P(B \mid C)\text{]} \\
&= \frac{P(\mathbf{x}_v \mid \boldsymbol{\theta}_v) \, p(\boldsymbol{\theta}_v \mid \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma})}{\displaystyle\int_{\mathbb{R}^{D_{\text{dom}}}} P(\mathbf{x}_v \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta} \mid \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma}) \, d\boldsymbol{\theta}} \\
&\quad \text{[sifat: independensi bersyarat } P(\mathbf{x}_v \mid \boldsymbol{\theta}_v, \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma}) = P(\mathbf{x}_v \mid \boldsymbol{\theta}_v) \\
&\quad \text{serta hukum peluang total kontinu untuk penyebut]} \\
&\propto P(\mathbf{x}_v \mid \boldsymbol{\theta}_v) \, p(\boldsymbol{\theta}_v \mid \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma}) \\
&\quad \text{[sifat: integral penyebut tidak bergantung pada } \boldsymbol{\theta}_v\text{]}
\end{aligned}$$

*Keterangan penting:* pada baris kedua, $P(\mathbf{x}_v \mid \boldsymbol{\theta}_v)$ mengasumsikan bahwa setelah kemampuan laten $\boldsymbol{\theta}_v$ diketahui, variabel latar belakang $\mathbf{y}_v$ tidak lagi memengaruhi peluang menjawab benar butir soal (tidak ada *differential item functioning* yang tersisa terhadap $\mathbf{y}_v$).

Parameter populasi $(\mathbf{\Gamma}, \mathbf{\Sigma})$ itu sendiri belum diketahui, sehingga diestimasi terlebih dahulu untuk setiap negara dengan memaksimalkan *weighted marginal likelihood* (`oecd-2024-pisa2022-tr`, Bab 11, `Formula 11.9`, PDF hlm. 226):

$$L(\mathbf{\Gamma}, \mathbf{\Sigma} \mid \mathbf{X}, \mathbf{Y}) = \prod_{v=1}^{N} \left[ \int_{\mathbb{R}^{D_{\text{dom}}}} P(\mathbf{x}_v \mid \boldsymbol{\theta}) \, p(\boldsymbol{\theta} \mid \mathbf{y}_v, \mathbf{\Gamma}, \mathbf{\Sigma}) \, d\boldsymbol{\theta} \right]^{w_v}$$

Daftar simbol dan dimensi:
- $N \in \mathbb{N}$: banyaknya siswa dalam sampel negara tersebut (skalar).
- $w_v > 0$: bobot sampling final siswa ke-$v$ (`W_FSTUWT`) (skalar).
- $\mathbf{X}$: matriks seluruh pola respon butir dari $N$ siswa.
- $\mathbf{Y} \in \mathbb{R}^{N \times p}$: matriks kovariat latar belakang dari $N$ siswa.

Maksimisasi fungsi kemungkinan ini dilakukan dengan algoritma *expectation-maximization* (EM) (konsep yang sudah diturunkan pada Modul 2, dengan $\boldsymbol{\theta}_v$ sebagai *incomplete data*), dan karena integralnya berdimensi tinggi pada domain multivariat, PISA memakai aproksimasi Laplace (*Laplace approximation*) agar komputasinya efisien (`oecd-2024-pisa2022-tr`, Bab 11, PDF hlm. 227). Di sini juga dihasilkan estimasi matriks ragam-kovarians asimtotik parameter regresi laten $\hat{\mathbf{V}}(\hat{\mathbf{\Gamma}})$.

#### 3.4. Penurunan Aproksimasi Konjugat Normal untuk Posterior Satu Dimensi

Untuk melihat secara aljabar bagaimana prior latar belakang $\mathbf{y}_v$ dan bukti tes $\mathbf{x}_v$ digabungkan, perhatikan kasus khusus unidimensi ($D_{\text{dom}} = 1$) ketika *log-likelihood* IRT $\ln P(\mathbf{x}_v \mid \theta_v)$ didekati secara kuadratik di sekitar nilai dugaan *maximum likelihood* siswa $\hat{\theta}_v$ dengan ragam galat pengukuran lokal $s_v^2$:

$$P(\mathbf{x}_v \mid \theta_v) \propto \exp\!\left\{-\frac{(\theta_v - \hat{\theta}_v)^2}{2 s_v^2}\right\}, \qquad p(\theta_v \mid \mathbf{y}_v) \propto \exp\!\left\{-\frac{(\theta_v - \mu_{0v})^2}{2 \tau_0^2}\right\}$$

dengan $\mu_{0v} = \mathbf{y}_v^\top \mathbf{\Gamma}$ dan $\tau_0^2 = \Sigma$ (skalar). Kalikan kedua eksponensial:

$$\begin{aligned}
\ln p(\theta_v \mid \mathbf{x}_v, \mathbf{y}_v) &= -\frac{1}{2}\left[\frac{(\theta_v - \hat{\theta}_v)^2}{s_v^2} + \frac{(\theta_v - \mu_{0v})^2}{\tau_0^2}\right] + c \\
&\quad \text{[sifat: logaritma perkalian, } \ln(AB) = \ln A + \ln B\text{, } c \text{ konstanta terhadap } \theta_v\text{]} \\
&= -\frac{1}{2}\left[\left(\frac{1}{s_v^2} + \frac{1}{\tau_0^2}\right)\theta_v^2 - 2\left(\frac{\hat{\theta}_v}{s_v^2} + \frac{\mu_{0v}}{\tau_0^2}\right)\theta_v\right] + c' \\
&\quad \text{[sifat: ekspansi kuadrat } (a - b)^2 = a^2 - 2ab + b^2\text{, suku } \hat{\theta}_v^2/s_v^2 + \mu_{0v}^2/\tau_0^2 \text{ diserap ke } c'\text{]} \\
&= -\frac{1}{2 \tau_{v,\text{post}}^2}\left(\theta_v - \mu_{v,\text{post}}\right)^2 + c'' \\
&\quad \text{[sifat: melengkapkan kuadrat } A\theta^2 - 2B\theta = A(\theta - B/A)^2 - B^2/A\text{]}
\end{aligned}$$

Dari pencocokan koefisien $A = \frac{1}{s_v^2} + \frac{1}{\tau_0^2}$ dan $B = \frac{\hat{\theta}_v}{s_v^2} + \frac{\mu_{0v}}{\tau_0^2}$, diperoleh distribusi posterior normal $N(\mu_{v,\text{post}}, \, \tau_{v,\text{post}}^2)$ dengan:

$$\tau_{v,\text{post}}^2 = \left(\frac{1}{\tau_0^2} + \frac{1}{s_v^2}\right)^{-1}, \qquad \mu_{v,\text{post}} = \tau_{v,\text{post}}^2 \left(\frac{\mu_{0v}}{\tau_0^2} + \frac{\hat{\theta}_v}{s_v^2}\right)$$

**Arti matematis yang sangat penting:**
- Ragam posterior $\tau_{v,\text{post}}^2$ selalu **lebih kecil** daripada ragam tes saja ($s_v^2$) maupun ragam prior saja ($\tau_0^2$), karena presisi (kebalikan ragam) saling menjumlah.
- Rataan posterior $\mu_{v,\text{post}}$ (disebut nilai *expected a posteriori* / EAP) adalah **rata-rata berbobot** antara rataan prior latar belakang $\mu_{0v}$ dan dugaan tes $\hat{\theta}_v$ dengan bobot masing-masing berupa presisinya. Jika siswa hanya menjawab sedikit butir ($s_v^2$ besar), rataan posterior ditarik lebih kuat ke arah $\mu_{0v}$ (gejala *shrinkage*).
- **Implikasi untuk *plausible values*:** karena PISA tidak hanya mengambil $\mu_{v,\text{post}}$, tetapi **menarik acak** dari $N(\mu_{v,\text{post}}, \tau_{v,\text{post}}^2)$, ketidakpastian pengukuran sebesar $\tau_{v,\text{post}}^2$ tetap dipertahankan dalam keragaman antar-tarikan PV.

---

### 4. Prosedur Algoritmik: 3 Langkah Penarikan 10 *Plausible Values*

Mengacu pada `oecd-2024-pisa2022-tr` (Bab 11, PDF hlm. 227, tercetak hlm. 225), setelah $(\hat{\mathbf{\Gamma}}, \hat{\mathbf{\Sigma}})$ diperoleh dari algoritma EM, penarikan $M = 10$ *plausible values* untuk tiap siswa ke-$v$ dilakukan melalui tiga langkah berurutan:

1. **Langkah 1 (tarik parameter regresi laten):** untuk setiap tarikan ke-$l$ ($l = 1, \dots, M$), tarik satu realisasi vektor parameter $\mathbf{\Gamma}^{(l)}$ dari distribusi posterior asimtotiknya $N\!\left(\hat{\mathbf{\Gamma}}, \, \hat{\mathbf{V}}(\hat{\mathbf{\Gamma}})\right)$. Langkah ini bertujuan mempropagasi ketidakpastian estimasi parameter model latar belakang, selaras dengan syarat *proper multiple imputation* dari `rubin-1987` (Bab 3, PDF hlm. 102 sampai 103).
2. **Langkah 2 (bentuk distribusi posterior siswa):** dengan menggunakan $\mathbf{\Gamma}^{(l)}$ dan $\hat{\mathbf{\Sigma}}$, hitung distribusi posterior kemampuan laten tiap siswa ke-$v$ berdasarkan Teorema Bayes:
   $$p(\boldsymbol{\theta}_v \mid \mathbf{x}_v, \mathbf{y}_v, \mathbf{\Gamma}^{(l)}, \hat{\mathbf{\Sigma}}) \propto P(\mathbf{x}_v \mid \boldsymbol{\theta}_v) \, p(\boldsymbol{\theta}_v \mid \mathbf{y}_v, \mathbf{\Gamma}^{(l)}, \hat{\mathbf{\Sigma}})$$
3. **Langkah 3 (tarik satu nilai kemampuan laten):** tarik secara acak satu vektor $\boldsymbol{\theta}_v^{(l)}$ dari distribusi posterior siswa pada Langkah 2. Ulangi Langkah 1 sampai 3 sebanyak $M = 10$ kali untuk memperoleh sepuluh vektor *plausible values* bagi setiap siswa, lalu transformasikan secara linear ke skala pelaporan PISA (rata-rata OECD sekitar $500$ dan simpangan baku sekitar $100$).

> **Peringatan *Congeniality* / *Conditioning Model*:** menurut `von-davier-2009` (PDF hlm. 6 dan 24) serta `oecd-2024-pisa2022-tr` (Bab 11, PDF hlm. 226), analisis lanjutan yang dilakukan oleh peneliti (disebut *secondary analysis*) hanya menghasilkan dugaan tak bias secara asimtotik jika variabel penjelas utama yang dipakai peneliti sudah tercakup dalam model pengondisian $\mathbf{y}_v$ saat PISA membentuk PV. Jika sebuah variabel tidak ada sama sekali di $\mathbf{y}_v$, korelasi yang diestimasi memakai PV cenderung teredam (*attenuated*) mendekati nol.

---

### 5. Contoh Numerik Mini (Terverifikasi `latihan/verify_modul5.py`)

Misalkan seorang siswa ke-$v$ mengerjakan $n = 3$ butir dikotomi dengan parameter 2PLM berikut ($D = 1{,}7$) dan pola respon $\mathbf{x}_v = (1, 1, 0)^\top$ (benar pada butir 1 dan 2, salah pada butir 3):

- Butir 1: $a_1 = 1{,}0$, $b_1 = -0{,}5$
- Butir 2: $a_2 = 1{,}2$, $b_2 = 0{,}0$
- Butir 3: $a_3 = 0{,}8$, $b_3 = 0{,}8$

**Bagian A: menghitung fungsi kemungkinan $P(\mathbf{x}_v \mid \theta_v)$ pada titik $\theta_v = 0{,}0$**

Rumus simbolik umum:
$$P(x_{vi} = 1 \mid \theta_v) = \frac{\exp\!\big(D a_i (\theta_v - b_i)\big)}{1 + \exp\!\big(D a_i (\theta_v - b_i)\big)}, \qquad L(\theta_v) = P(x_{v1} = 1 \mid \theta_v) \cdot P(x_{v2} = 1 \mid \theta_v) \cdot \big(1 - P(x_{v3} = 1 \mid \theta_v)\big)$$

Pemetaan simbol ke contoh pada $\theta_v = 0{,}0$: $D = 1{,}7$, $(a_1, b_1) = (1{,}0, -0{,}5)$, $(a_2, b_2) = (1{,}2, 0{,}0)$, $(a_3, b_3) = (0{,}8, 0{,}8)$. Substitusi angka:

$$\begin{aligned}
P(x_{v1} = 1 \mid 0{,}0) &= \frac{\exp\!\big(1{,}7 \cdot 1{,}0 \cdot (0{,}0 - (-0{,}5))\big)}{1 + \exp\!\big(1{,}7 \cdot 1{,}0 \cdot 0{,}5\big)} = \frac{\exp(0{,}85)}{1 + \exp(0{,}85)} = 0{,}7006 \\
P(x_{v2} = 1 \mid 0{,}0) &= \frac{\exp\!\big(1{,}7 \cdot 1{,}2 \cdot (0{,}0 - 0{,}0)\big)}{1 + \exp(0)} = \frac{1}{1 + 1} = 0{,}5000 \\
P(x_{v3} = 1 \mid 0{,}0) &= \frac{\exp\!\big(1{,}7 \cdot 0{,}8 \cdot (0{,}0 - 0{,}8)\big)}{1 + \exp(-1{,}088)} = 0{,}2520 \\
L(0{,}0) &= 0{,}7006 \times 0{,}5000 \times (1 - 0{,}2520) = 0{,}26201
\end{aligned}$$

Evaluasi serupa di titik lain memberi $L(-1{,}0) = 0{,}03171$, $L(0{,}5) = 0{,}37324$, dan $L(1{,}0) = 0{,}35494$ (puncak fungsi kemungkinan berada di dekat $\theta_v \approx 0{,}5$).

**Bagian B: menggabungkan prior *latent regression* dan aproksimasi *likelihood***

Misalkan *latent regression* unidimensi memakai vektor latar belakang $\mathbf{y}_v = (1, \text{ESCS}_v)^\top$, parameter $\mathbf{\Gamma} = (0{,}0, \, 0{,}6)^\top$, dan ragam residual $\tau_0^2 = \Sigma = 0{,}64$. Untuk tiga siswa dengan nilai $\text{ESCS} \in \{-1{,}0, \, 0{,}0, \, 1{,}0\}$:

$$\mathbf{Y} \mathbf{\Gamma} = \begin{bmatrix} 1 & -1{,}0 \\ 1 & 0{,}0 \\ 1 & 1{,}0 \end{bmatrix} \begin{bmatrix} 0{,}0 \\ 0{,}6 \end{bmatrix} = \begin{bmatrix} -0{,}6 \\ 0{,}0 \\ 0{,}6 \end{bmatrix}$$

Tinjau siswa ke-3 ($\text{ESCS} = 1{,}0$), sehingga rataan priornya $\mu_{0v} = 0{,}6$ dengan ragam prior $\tau_0^2 = 0{,}64$. Misalkan aproksimasi kuadratik dari *likelihood* jawaban tes siswa tersebut memberikan $\hat{\theta}_v = 0{,}2$ dan $s_v^2 = 0{,}36$ (seolah-olah jawaban tesnya lebih rendah daripada rata-rata siswa dengan $\text{ESCS} = 1{,}0$).

Rumus simbolik umum:
$$\tau_{v,\text{post}}^2 = \left(\frac{1}{\tau_0^2} + \frac{1}{s_v^2}\right)^{-1}, \qquad \mu_{v,\text{post}} = \tau_{v,\text{post}}^2 \left(\frac{\mu_{0v}}{\tau_0^2} + \frac{\hat{\theta}_v}{s_v^2}\right)$$

Pemetaan simbol ke angka: $\tau_0^2 = 0{,}64$, $s_v^2 = 0{,}36$, $\mu_{0v} = 0{,}6$, $\hat{\theta}_v = 0{,}2$. Substitusi angka:

$$\begin{aligned}
\tau_{v,\text{post}}^2 &= \left(\frac{1}{0{,}64} + \frac{1}{0{,}36}\right)^{-1} = \left(1{,}5625 + 2{,}7778\right)^{-1} = (4{,}3403)^{-1} = 0{,}2304 \\
\tau_{v,\text{post}} &= \sqrt{0{,}2304} = 0{,}4800 \\
\mu_{v,\text{post}} &= 0{,}2304 \left(\frac{0{,}6}{0{,}64} + \frac{0{,}2}{0{,}36}\right) = 0{,}2304 \left(0{,}9375 + 0{,}5556\right) = 0{,}2304 \times 1{,}4931 = 0{,}3440
\end{aligned}$$

Jika ditransformasi ke skala pelaporan PISA ($S = 500 + 100\,\theta$), maka siswa tersebut memiliki distribusi posterior $N(534{,}40, \, 48{,}00^2)$. Lima tarikan acak contoh (*seed* `2025`) dari distribusi posterior tersebut menghasilkan $\theta_v^{(l)} \in \{-0{,}722, \, 0{,}356, \, 0{,}085, \, -0{,}198, \, -0{,}828\}$ atau pada skala PISA:

$$\mathbf{PV}_v = \begin{bmatrix} 427{,}78 & 535{,}65 & 508{,}53 & 480{,}20 & 417{,}19 \end{bmatrix}$$

Tampak bahwa satu siswa yang sama tidak memiliki satu skor tunggal, melainkan rentang nilai yang mencerminkan ketidakpastian pengukuran sebesar simpangan baku $48{,}00$ poin.

---

### 6. Koneksi ke Skripsi PISA 2025

1. **Variabel respon sains:** pada berkas `IDN_CY09_MS_STU_PUF.sav` ($14.168$ siswa, $419$ sekolah), domain utama PISA 2025 adalah sains dengan sepuluh kolom *plausible values* yaitu `PV1SCIE` sampai `PV10SCIE` (`../Analisis/scie/DECISIONS.md`, Bagian 6, `ref/SCOPE.md`).
2. **Pencegahan kebocoran data pada Pool A:** seluruh kolom berpola `PV[0-9]+[A-Z]+` wajib dibuang dari matriks prediktor $\mathbf{X}$ untuk *random forest* (RF) dan MERF (`../Analisis/scie/DECISIONS.md`, Bagian 2), karena memasukkan PV domain lain sebagai prediktor akan membocorkan informasi laten yang ditarik bersama melalui *multivariate latent regression* ($\mathbf{\Sigma}$ antar-domain tidak nol).
3. **Catatan transparansi siklus 2025:** kompilasi 8 bab draft `oecd-2026-pisa2025-tr-draft` (rilis 14 September 2026) belum memuat bab *population modelling* khusus PISA 2025, sehingga dasar matematis 2PLM/GPCM dan *latent regression* di atas merujuk pada laporan resmi siklus sebelumnya (`oecd-2024-pisa2022-tr`, Bab 11), sementara struktur berkas PUF dan *design effects* PISA 2025 dikonfirmasi dari `oecd-2026-pisa2025-tr-draft` Bab 14 dan 25.

---

### Latihan Cek Pemahaman

1. **Konseptual:** dalam rumus posterior konjugat $\mu_{v,\text{post}} = \tau_{v,\text{post}}^2(\mu_{0v}/\tau_0^2 + \hat{\theta}_v/s_v^2)$, apa yang terjadi pada $\mu_{v,\text{post}}$ dan $\tau_{v,\text{post}}^2$ apabila seorang siswa hanya menjawab sangat sedikit butir soal sehingga $s_v^2 \to \infty$? Mengapa hal tersebut menjelaskan alasan PISA tidak mengizinkan pemakaian variabel prediktor yang tidak masuk ke $\mathbf{y}_v$?
2. **Hitung kecil:** dengan memakai $\mu_{0v} = 0{,}6$ dan $\tau_0^2 = 0{,}64$ seperti pada Bagian B contoh numerik, misalkan seorang siswa mengerjakan jauh lebih banyak butir soal sehingga $\hat{\theta}_v = 0{,}2$ memiliki ragam galat lokal jauh lebih kecil, yaitu $s_v^2 = 0{,}16$. Hitunglah $\tau_{v,\text{post}}^2$, $\tau_{v,\text{post}}$, dan $\mu_{v,\text{post}}$ beserta versi skala PISA-nya, lalu bandingkan dengan hasil $s_v^2 = 0{,}36$!
