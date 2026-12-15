# Modul 1: *Linear Mixed Models* (LMM), Komponen Ragam, dan BLUP

## Subtopik 1.2: Komponen Ragam ($\sigma^2, \tau_0^2, \mathbf{D}$), *Intraclass Correlation Coefficient* (ICC), dan *Design Effect* Klaster

**Sumber utama:** `demidenko-2013` (*Mixed Models: Theory and Applications with R*, Bab 1 Bagian 1.1 sampai 1.2 PDF hlm. 34 sampai 35, serta Bab 2 Bagian 2.4 PDF hlm. 94 sampai 95 dan 101).
**Sumber pendamping (terminologi ICC dan *design effect*):** `snijders-2012` (*Multilevel Analysis*, Bagian 4 PDF hlm. 12 sampai 13, serta Bagian 11 PDF hlm. 75 sampai 77).

---

### 1. Definisi Formal Komponen Ragam pada Model *Random Intercept*

Pada model *linear mixed models* (LMM) paling sederhana tanpa variabel prediktor, yaitu *empty model* atau *null model* (disebut juga model VARCOMP pada `demidenko-2013`, Bab 1 Bagian 1.2, PDF hlm. 35, Persamaan 1.8, dan *empty model* pada `snijders-2012`, Bagian 4, PDF hlm. 12), skor siswa ke-$j$ di sekolah ke-$i$ dimodelkan sebagai:

$$
y_{ij} = \beta_0 + b_i + \epsilon_{ij}, \qquad i = 1, \dots, M, \quad j = 1, \dots, n_i
$$

Keterangan simbol dan dimensi:
- $y_{ij} \in \mathbb{R}$: skor variabel respon (misalnya skor sains) siswa ke-$j$ di sekolah ke-$i$.
- $\beta_0 \in \mathbb{R}$: rata-rata populasi keseluruhan (*fixed intercept*).
- $b_i \overset{\text{iid}}{\sim} \mathcal{N}(0, \tau_0^2)$: *random intercept* sekolah ke-$i$, dengan $\tau_0^2 \ge 0$ adalah **ragam antar klaster** (*between-cluster variance*). Pada `demidenko-2013` (Bab 1 Bagian 1.1, PDF hlm. 34), ragam ini ditulis $\sigma_b^2$, sedangkan pada `snijders-2012` (Bagian 4, PDF hlm. 12) ditulis $\tau_0^2$.
- $\epsilon_{ij} \overset{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)$: galat acak level individu siswa ke-$j$ di sekolah ke-$i$, independen dari $b_i$, dengan $\sigma^2 > 0$ adalah **ragam dalam klaster** (*within-cluster variance*).

Kedua parameter $\tau_0^2$ dan $\sigma^2$ inilah yang disebut **komponen ragam** (*variance components*). Pada model LMM yang lebih umum dengan $q$ buah *random effects* (misalnya *random intercept* dan *random slope* sekaligus), komponen ragam level-2 diperluas dari skalar $\tau_0^2$ menjadi matriks kovarians $\mathbf{D} \in \mathbb{R}^{q \times q}$ (`demidenko-2013`, Bab 2 Bagian 2.2.1, PDF hlm. 76).

Pada `demidenko-2013` (Bab 2 Bagian 2.4, PDF hlm. 94 sampai 95, Persamaan 2.66 sampai 2.67), sering pula didefinisikan **ragam terskala** (*scaled variance*) $d$ sebagai rasio ragam antar sekolah terhadap ragam dalam sekolah:

$$
d = \frac{\tau_0^2}{\sigma^2} \ge 0
$$

Dengan parameter $d$, matriks kovarians $\mathbf{V}_i \in \mathbb{R}^{n_i \times n_i}$ untuk sekolah ke-$i$ dapat ditulis dengan menarik $\sigma^2$ keluar:

$$
\mathbf{V}_i = \tau_0^2 \mathbf{1}_{n_i}\mathbf{1}_{n_i}^\top + \sigma^2 \mathbf{I}_{n_i} = \sigma^2 \left(\mathbf{I}_{n_i} + d \mathbf{1}_{n_i}\mathbf{1}_{n_i}^\top\right)
$$

---

### 2. Ilustrasi Eksplisit Isi Matriks Kovarians, Matriks Korelasi, dan Matriks $\mathbf{D}$

#### A. Matriks kovarians $\mathbf{V}_i$ dan matriks korelasi $\operatorname{Corr}(\mathbf{y}_i)$ ($n_i = 3$ siswa)

Untuk sebuah sekolah dengan $n_i = 3$ siswa pada model *random intercept*, matriks kovarians marginal $\mathbf{V}_i \in \mathbb{R}^{3 \times 3}$ dan versi terskalanya berbentuk:

$$
\mathbf{V}_i =
\begin{pmatrix}
\tau_0^2 + \sigma^2 & \tau_0^2 & \tau_0^2 \\
\tau_0^2 & \tau_0^2 + \sigma^2 & \tau_0^2 \\
\tau_0^2 & \tau_0^2 & \tau_0^2 + \sigma^2
\end{pmatrix}
= \sigma^2
\begin{pmatrix}
1 + d & d & d \\
d & 1 + d & d \\
d & d & 1 + d
\end{pmatrix}
$$

Jika setiap elemen $\mathbf{V}_i$ dibagi dengan ragam total $\tau_0^2 + \sigma^2$, diperoleh **matriks korelasi** $\operatorname{Corr}(\mathbf{y}_i) \in \mathbb{R}^{3 \times 3}$:

$$
\operatorname{Corr}(\mathbf{y}_i) =
\begin{pmatrix}
1 & \rho_I & \rho_I \\
\rho_I & 1 & \rho_I \\
\rho_I & \rho_I & 1
\end{pmatrix}
$$

dengan $\rho_I = \frac{\tau_0^2}{\tau_0^2 + \sigma^2}$ adalah korelasi konstan antara setiap pasangan siswa berbeda di sekolah yang sama (struktur *compound symmetry* atau *exchangeable*, `demidenko-2013`, Bab 2 Bagian 2.4, PDF hlm. 95).

#### B. Matriks komponen ragam $\mathbf{D}$ untuk $q = 2$ (*random intercept* dan *random slope*)

Jika model memiliki *random intercept* $b_{i0}$ dan satu *random slope* $b_{i1}$, maka $\mathbf{D} \in \mathbb{R}^{2 \times 2}$ memuat tiga parameter komponen ragam level-2:

$$
\mathbf{D} =
\begin{pmatrix}
\tau_{00} & \tau_{01} \\
\tau_{01} & \tau_{11}
\end{pmatrix}
$$

Keterangan elemen:
- $\tau_{00} = \operatorname{Var}(b_{i0}) \ge 0$: ragam *random intercept* antar sekolah.
- $\tau_{11} = \operatorname{Var}(b_{i1}) \ge 0$: ragam *random slope* antar sekolah.
- $\tau_{01} = \operatorname{Cov}(b_{i0}, b_{i1})$: kovarians antara intersep dan *slope* sekolah (misalnya apakah sekolah dengan rata-rata skor tinggi cenderung memiliki *slope* ESCS yang lebih curam atau lebih landai), dengan korelasi $\rho_{01} = \frac{\tau_{01}}{\sqrt{\tau_{00}\tau_{11}}}$.

> **Catatan asal-usul syarat $\mathbf{D}$ semidefinit positif:** agar $\mathbf{D} \in \mathbb{R}^{2 \times 2}$ menjadi matriks kovarians yang valid, determinannya harus non-negatif, yaitu $|\mathbf{D}| = \tau_{00}\tau_{11} - \tau_{01}^2 \ge 0$. Syarat ini ekuivalen dengan $\frac{\tau_{01}^2}{\tau_{00}\tau_{11}} \le 1 \iff |\rho_{01}| \le 1$, yang menjamin korelasi antara intersep dan *slope* selalu berada dalam selang $[-1, 1]$.

---

### 3. Penurunan Matematis Langkah demi Langkah

#### A. Dekomposisi ragam dan *Intraclass Correlation Coefficient* (ICC)

Berdasarkan `demidenko-2013` (Bab 1 Bagian 1.1, PDF hlm. 34, Persamaan 1.4 sampai 1.5) dan `snijders-2012` (Bagian 4, PDF hlm. 12), kita turunkan ragam total, kovarians dalam sekolah, dan ICC dari $y_{ij} = \beta_0 + b_i + \epsilon_{ij}$:

1. **Ragam total skor satu siswa $\operatorname{Var}(y_{ij})$:**
   $$
   \begin{aligned}
   \operatorname{Var}(y_{ij}) &= \operatorname{Var}(\beta_0 + b_i + \epsilon_{ij}) \\
   &= \operatorname{Var}(b_i + \epsilon_{ij}) && \text{[Sifat Pergeseran Konstanta: } \operatorname{Var}(c + u) = \operatorname{Var}(u)\text{]} \\
   &= \operatorname{Var}(b_i) + \operatorname{Var}(\epsilon_{ij}) + 2\operatorname{Cov}(b_i, \epsilon_{ij}) && \text{[Sifat Ragam Penjumlahan]} \\
   &= \tau_0^2 + \sigma^2 + 2(0) && \text{[asumsi } b_i \text{ dan } \epsilon_{ij} \text{ independen]} \\
   &= \tau_0^2 + \sigma^2
   \end{aligned}
   $$
   Hasil ini menunjukkan **dekomposisi ragam total**: seluruh keragaman skor siswa terpecah persis menjadi jumlah ragam antar sekolah ($\tau_0^2$) dan ragam dalam sekolah ($\sigma^2$).

2. **Kovarians dua siswa berbeda ($j \neq k$) di sekolah $i$ yang sama:**
   $$
   \begin{aligned}
   \operatorname{Cov}(y_{ij}, y_{ik}) &= \operatorname{Cov}(\beta_0 + b_i + \epsilon_{ij}, \, \beta_0 + b_i + \epsilon_{ik}) \\
   &= \operatorname{Cov}(b_i + \epsilon_{ij}, \, b_i + \epsilon_{ik}) && \text{[Sifat Kovarians Konstanta: } \operatorname{Cov}(c + u, c + v) = \operatorname{Cov}(u, v)\text{]} \\
   &= \operatorname{Cov}(b_i, b_i) + \operatorname{Cov}(b_i, \epsilon_{ik}) + \operatorname{Cov}(\epsilon_{ij}, b_i) + \operatorname{Cov}(\epsilon_{ij}, \epsilon_{ik}) && \text{[Sifat Bilinearitas Kovarians]} \\
   &= \operatorname{Var}(b_i) + 0 + 0 + 0 && \text{[independen: } b_i \perp \epsilon_{ij}, \, b_i \perp \epsilon_{ik}, \, \epsilon_{ij} \perp \epsilon_{ik} \text{ untuk } j \neq k\text{]} \\
   &= \tau_0^2
   \end{aligned}
   $$

3. ***Intraclass Correlation Coefficient* (ICC, $\rho_I$):**
   Menggunakan definisi korelasi Pearson $\operatorname{Corr}(u, v) = \frac{\operatorname{Cov}(u, v)}{\sqrt{\operatorname{Var}(u)\operatorname{Var}(v)}}$:
   $$
   \begin{aligned}
   \rho_I = \operatorname{Corr}(y_{ij}, y_{ik}) &= \frac{\operatorname{Cov}(y_{ij}, y_{ik})}{\sqrt{\operatorname{Var}(y_{ij}) \cdot \operatorname{Var}(y_{ik})}} \\
   &= \frac{\tau_0^2}{\sqrt{(\tau_0^2 + \sigma^2)(\tau_0^2 + \sigma^2)}} \\
   &= \frac{\tau_0^2}{\tau_0^2 + \sigma^2}
   \end{aligned}
   $$
   Jika pembilang dan penyebut dibagi $\sigma^2$, kita juga memperoleh bentuk rasio terskala dari `demidenko-2013` (Bab 2 Bagian 2.4, PDF hlm. 95):
   $$
   \rho_I = \frac{\tau_0^2 / \sigma^2}{(\tau_0^2 / \sigma^2) + 1} = \frac{d}{1 + d}
   $$

> **Dua interpretasi setara dari ICC ($\rho_I$):**
> 1. **Proporsi ragam:** bagian (persentase) dari total ragam skor siswa yang berasal dari perbedaan antar sekolah.
> 2. **Korelasi intraklaster:** korelasi harapan antara skor dua siswa berbeda yang dipilih secara acak dari sekolah yang sama.
>
> Karena $\tau_0^2 \ge 0$ dan $\sigma^2 > 0$, nilai ICC selalu memenuhi $0 \le \rho_I < 1$. Nilai $\rho_I = 0$ berarti tidak ada perbedaan antar sekolah ($\tau_0^2 = 0$, sehingga LMM menyusut kembali ke regresi OLS biasa). Pada riset ilmu sosial dan pendidikan, nilai ICC umumnya berkisar antara $0.05$ sampai $0.25$ (`snijders-2012`, Bagian 4, PDF hlm. 12), bahkan pada data PISA di sejumlah negara dapat melebihi $0.30$.

#### B. Penurunan *Design Effect* (DEFF) Klaster dan *Effective Sample Size* ($N_{\text{eff}}$)

Misalkan kita memiliki sampel berklaster seimbang terdiri atas $M$ sekolah, dan setiap sekolah berisi $n$ siswa sehingga total pengamatan adalah $N = Mn$. Kita ingin menduga rata-rata populasi $\beta_0$ menggunakan rata-rata sampel keseluruhan (`snijders-2012`, Bagian 11, PDF hlm. 75 sampai 76, Persamaan 1):

$$
\bar{y} = \frac{1}{Mn} \sum_{i=1}^M \sum_{j=1}^n y_{ij} = \frac{1}{M} \sum_{i=1}^M \bar{y}_i
$$

dengan rata-rata skor Sekolah ke-$i$ adalah:

$$
\bar{y}_i = \frac{1}{n} \sum_{j=1}^n (\beta_0 + b_i + \epsilon_{ij}) = \beta_0 + b_i + \bar{\epsilon}_i, \qquad \bar{\epsilon}_i = \frac{1}{n} \sum_{j=1}^n \epsilon_{ij}
$$

**Langkah 1: Hitung ragam rata-rata satu sekolah $\operatorname{Var}(\bar{y}_i)$**

$$
\begin{aligned}
\operatorname{Var}(\bar{y}_i) &= \operatorname{Var}(\beta_0 + b_i + \bar{\epsilon}_i) \\
&= \operatorname{Var}(b_i) + \operatorname{Var}(\bar{\epsilon}_i) + 2\operatorname{Cov}(b_i, \bar{\epsilon}_i) && \text{[Sifat Pergeseran Konstanta dan Ragam Penjumlahan]} \\
&= \tau_0^2 + \operatorname{Var}\!\left(\frac{1}{n} \sum_{j=1}^n \epsilon_{ij}\right) + 0 && \text{[asumsi } b_i \perp \epsilon_{ij}\text{]} \\
&= \tau_0^2 + \frac{1}{n^2} \sum_{j=1}^n \operatorname{Var}(\epsilon_{ij}) && \text{[Sifat Ragam Skalar } \operatorname{Var}(cu) = c^2\operatorname{Var}(u) \text{ dan } \epsilon_{ij} \text{ iid]} \\
&= \tau_0^2 + \frac{n\sigma^2}{n^2} = \tau_0^2 + \frac{\sigma^2}{n}
\end{aligned}
$$

**Langkah 2: Hitung ragam rata-rata keseluruhan $\operatorname{Var}(\bar{y}_{\text{klaster}})$**

Karena $M$ sekolah saling independen ($\bar{y}_1, \dots, \bar{y}_M$ independen dan berdistribusi identik):

$$
\begin{aligned}
\operatorname{Var}(\bar{y}_{\text{klaster}}) &= \operatorname{Var}\!\left(\frac{1}{M} \sum_{i=1}^M \bar{y}_i\right) \\
&= \frac{1}{M^2} \sum_{i=1}^M \operatorname{Var}(\bar{y}_i) && \text{[Sifat Ragam Skalar dan independensi antar sekolah]} \\
&= \frac{1}{M^2} \cdot M \left(\tau_0^2 + \frac{\sigma^2}{n}\right) \\
&= \frac{\tau_0^2}{M} + \frac{\sigma^2}{Mn} = \frac{n\tau_0^2 + \sigma^2}{Mn}
\end{aligned}
$$

**Langkah 3: Bandingkan dengan ragam *Simple Random Sample* (SRS)**

Jika $N = Mn$ siswa diambil secara acak sederhana (independen, tanpa klaster) dari populasi yang sama dengan ragam total tiap siswa $\operatorname{Var}(y_{ij}) = \tau_0^2 + \sigma^2$, maka ragam rata-ratanya adalah (`snijders-2012`, Bagian 11, PDF hlm. 75):

$$
\operatorname{Var}(\bar{y}_{\text{SRS}}) = \frac{\tau_0^2 + \sigma^2}{Mn}
$$

**Langkah 4: Definisi dan penurunan *Design Effect* (DEFF)**

***Design effect*** (DEFF) didefinisikan sebagai rasio ragam penduga di bawah sampel berklaster terhadap ragam penduga di bawah sampel acak sederhana berukuran sama (`snijders-2012`, Bagian 11, PDF hlm. 76, Persamaan 1):

$$
\begin{aligned}
\text{DEFF} &= \frac{\operatorname{Var}(\bar{y}_{\text{klaster}})}{\operatorname{Var}(\bar{y}_{\text{SRS}})} \\
&= \frac{(n\tau_0^2 + \sigma^2) / (Mn)}{(\tau_0^2 + \sigma^2) / (Mn)} \\
&= \frac{n\tau_0^2 + \sigma^2}{\tau_0^2 + \sigma^2} && \text{[faktor } Mn \text{ saling menghilangkan]} \\
&= \frac{(n - 1)\tau_0^2 + \tau_0^2 + \sigma^2}{\tau_0^2 + \sigma^2} && \text{[pecah } n\tau_0^2 = (n - 1)\tau_0^2 + \tau_0^2\text{]} \\
&= \frac{\tau_0^2 + \sigma^2}{\tau_0^2 + \sigma^2} + (n - 1)\frac{\tau_0^2}{\tau_0^2 + \sigma^2} && \text{[pisahkan pecahan]} \\
&= 1 + (n - 1)\rho_I && \text{[substitusi definisi } \rho_I = \frac{\tau_0^2}{\tau_0^2 + \sigma^2}\text{]}
\end{aligned}
$$

Dari sini langsung didefinisikan ***effective sample size*** ($N_{\text{eff}}$), yaitu ukuran sampel acak sederhana setara yang menghasilkan presisi sama dengan sampel berklaster berukuran $N$:

$$
N_{\text{eff}} = \frac{N}{\text{DEFF}} = \frac{N}{1 + (n - 1)\rho_I}
$$

> **Catatan untuk ukuran klaster tidak seimbang ($n_i$ berbeda antar sekolah):** pada data survei nyata seperti PISA, nilai $n$ pada rumus DEFF diaproksimasi dengan rata-rata jumlah siswa per sekolah $\bar{n} = N / M$, sehingga $\text{DEFF} \approx 1 + (\bar{n} - 1)\rho_I$. Selain itu, `snijders-2012` (Bagian 11, PDF hlm. 77) membuktikan bahwa inflasi ragam sebesar $1 + (n - 1)\rho_I$ juga berlaku persis pada penduga koefisien **variabel prediktor level-2** (variabel level sekolah).

---

### 4. Contoh Numerik Mini (Skala Realistis Survei Pendidikan)

Misalkan sebuah survei pendidikan mengambil $M = 100$ sekolah, dan di setiap sekolah diuji $n = 35$ siswa (total $N = Mn = 3500$ siswa). Dari *null model*, diperoleh estimasi komponen ragam:
- Ragam antar sekolah $\tau_0^2 = 2000$.
- Ragam dalam sekolah $\sigma^2 = 6000$.

Mari kita hitung ragam total, ICC, rasio terskala $d$, DEFF, $N_{\text{eff}}$, dan perbandingan *standard error* rata-rata langkah demi langkah.

**Pemetaan simbol:**
- $M = 100$, $n = 35$, $N = Mn = 3500$
- $\tau_0^2 = 2000$, $\sigma^2 = 6000$

1. **Ragam total skor siswa $\operatorname{Var}(y_{ij})$:**
   $$
   \begin{aligned}
   \operatorname{Var}(y_{ij}) &= \tau_0^2 + \sigma^2 && \text{[rumus simbolik]} \\
   &= 2000 + 6000 && \text{[substitusi } \tau_0^2 = 2000, \, \sigma^2 = 6000\text{]} \\
   &= 8000
   \end{aligned}
   $$

2. ***Intraclass Correlation Coefficient* ($\rho_I$) dan rasio terskala ($d$):**
   $$
   \begin{aligned}
   \rho_I &= \frac{\tau_0^2}{\tau_0^2 + \sigma^2} && \text{[rumus simbolik]} \\
   &= \frac{2000}{2000 + 6000} && \text{[substitusi } \tau_0^2 = 2000, \, \sigma^2 = 6000\text{]} \\
   &= \frac{2000}{8000} = 0.25
   \end{aligned}
   $$
   $$
   \begin{aligned}
   d &= \frac{\tau_0^2}{\sigma^2} = \frac{2000}{6000} = \frac{1}{3} \approx 0.333
   \end{aligned}
   $$
   Artinya, $25\%$ dari total keragaman skor siswa berasal dari perbedaan antar sekolah. (Cek silang: $\frac{d}{1+d} = \frac{1/3}{4/3} = \frac{1}{4} = 0.25$.)

3. ***Design Effect* ($\text{DEFF}$) dan *Effective Sample Size* ($N_{\text{eff}}$):**
   $$
   \begin{aligned}
   \text{DEFF} &= 1 + (n - 1)\rho_I && \text{[rumus simbolik]} \\
   &= 1 + (35 - 1)(0.25) && \text{[substitusi } n = 35, \, \rho_I = 0.25\text{]} \\
   &= 1 + 34 \times 0.25 = 1 + 8.5 = 9.5
   \end{aligned}
   $$
   $$
   \begin{aligned}
   N_{\text{eff}} &= \frac{N}{\text{DEFF}} && \text{[rumus simbolik]} \\
   &= \frac{3500}{9.5} \approx 368.4
   \end{aligned}
   $$
   Hasil ini sangat mencolok: meskipun kita menguji **$3500$ siswa**, karena mereka mengelompok dalam $100$ sekolah dengan $\rho_I = 0.25$, informasi efektif untuk menduga rata-rata populasi setara dengan hanya sekitar **$368$ siswa** dari sampel acak sederhana!

4. **Perbandingan *Standard Error* rata-rata ($\text{SE}_{\text{klaster}}$ vs $\text{SE}_{\text{SRS}}$):**
   $$
   \begin{aligned}
   \operatorname{Var}(\bar{y}_{\text{SRS}}) &= \frac{\tau_0^2 + \sigma^2}{Mn} = \frac{8000}{3500} \approx 2.286 \implies \text{SE}_{\text{SRS}} = \sqrt{2.286} \approx 1.512 \\
   \operatorname{Var}(\bar{y}_{\text{klaster}}) &= \frac{\tau_0^2}{M} + \frac{\sigma^2}{Mn} = \frac{2000}{100} + \frac{6000}{3500} = 20 + 1.714 = 21.714 \implies \text{SE}_{\text{klaster}} = \sqrt{21.714} \approx 4.660
   \end{aligned}
   $$
   Periksa rasionya: $\frac{21.714}{2.286} = 9.5 = \text{DEFF}$, dan $\frac{\text{SE}_{\text{klaster}}}{\text{SE}_{\text{SRS}}} = \sqrt{9.5} \approx 3.08$. Jika kita memakai OLS biasa yang mengasumsikan siswa independen, *standard error* yang dilaporkan ($1.512$) lebih kecil lebih dari **tiga kali lipat** dibandingkan *standard error* sejatinya ($4.660$).

> **Cek silang dengan Modul 0 Subtopik 0.1:** pada contoh mini $4$ siswa dari $2$ sekolah ($n = 2$, $\rho_I = 50/100 = 0.5$) di Modul 0, kita mendapati $\operatorname{Var}_{\text{sebenarnya}} = 37.5$ dan $\operatorname{Var}_{\text{klasik}} = 25$, dengan rasio $37.5 / 25 = 1.5$. Rumus DEFF langsung menghasilkan nilai yang persis sama: $\text{DEFF} = 1 + (2 - 1)(0.5) = 1.5$.

---

### 5. Koneksi ke Skripsi

1. **Justifikasi kuantitatif pemodelan multilevel pada PISA 2025:** pada tahap eksplorasi awal analisis skor sains PISA Indonesia, fitting *null model* (`WeMix` maupun `lme4`) menghasilkan estimasi $\hat{\tau}_0^2$, $\hat{\sigma}^2$, ICC ($\hat{\rho}_I$), dan $\text{DEFF}$. Karena desain sampling PISA umumnya mengambil sekitar $35$ siswa per sekolah, nilai ICC yang moderat saja sudah menghasilkan DEFF sangat besar, sehingga metode yang mengabaikan klaster sekolah (seperti OLS atau *random forest* standar) mengabaikan struktur dependensi yang sangat kuat.
2. **Pembaruan komponen ragam pada MERF (`merf.py`, `hajjem-2014`, Bagian 2, PDF hlm. 4):** pada setiap iterasi algoritma EM di MERF, Step 2 memperbarui estimasi komponen ragam $\hat{\sigma}^2$ dan $\hat{\mathbf{D}}$. Rasio antara $\hat{\mathbf{D}}$ dan $\hat{\sigma}^2$ inilah yang mengendalikan seberapa besar *random effects* sekolah dipertahankan (dan seberapa kuat efek *shrinkage* pada BLUP $\hat{\mathbf{b}}_i$, yang akan diturunkan di Subtopik 1.3).

---

### 6. Latihan Cek Pemahaman (Subtopik 1.2)

1. **(Hitung mini):** Pada suatu survei pendidikan yang melibatkan $M = 200$ sekolah dengan masing-masing $n = 25$ siswa (total $N = 5000$ siswa), hasil estimasi *null model* memberikan $\hat{\tau}_0^2 = 1500$ dan $\hat{\sigma}^2 = 4500$. Dengan menuliskan rumus simbolik dan pemetaan simbolnya terlebih dahulu, hitung: (a) ICC $\rho_I$, (b) *design effect* $\text{DEFF}$, dan (c) *effective sample size* $N_{\text{eff}}$.
2. **(Konseptual):** Seorang peneliti memperoleh nilai ICC yang tampak "kecil", yaitu $\rho_I = 0.05$ ($5\%$ ragam berada di level sekolah), sehingga ia menyimpulkan efek klaster boleh diabaikan dan langsung memakai OLS biasa. Jika rata-rata jumlah siswa per sekolah pada datanya adalah $n = 41$, hitunglah nilai $\text{DEFF}$-nya dan jelaskan mengapa kesimpulan peneliti tersebut keliru.

---

#### Pembahasan Latihan (Subtopik 1.2)

**Nomor 1:**

Pemetaan simbol dari soal: $M = 200$, $n = 25$, $N = Mn = 5000$, $\hat{\tau}_0^2 = 1500$, dan $\hat{\sigma}^2 = 4500$.

- **(a) *Intraclass Correlation Coefficient* ($\rho_I$):**
  $$
  \begin{aligned}
  \rho_I &= \frac{\tau_0^2}{\tau_0^2 + \sigma^2} && \text{[rumus simbolik]} \\
  &= \frac{1500}{1500 + 4500} = \frac{1500}{6000} = 0.25 && \text{[substitusi } \tau_0^2 = 1500, \, \sigma^2 = 4500\text{]}
  \end{aligned}
  $$
- **(b) *Design Effect* ($\text{DEFF}$):**
  $$
  \begin{aligned}
  \text{DEFF} &= 1 + (n - 1)\rho_I && \text{[rumus simbolik]} \\
  &= 1 + (25 - 1)(0.25) && \text{[substitusi } n = 25, \, \rho_I = 0.25\text{]} \\
  &= 1 + 24 \times 0.25 = 1 + 6 = 7
  \end{aligned}
  $$
  (Perhatikan suku $1 +$ di depan: $(n - 1)\rho_I = 6$ adalah *tambahan* inflasi ragamnya, sehingga $\text{DEFF}$ totalnya adalah $1 + 6 = 7$.)
- **(c) *Effective Sample Size* ($N_{\text{eff}}$):**
  $$
  \begin{aligned}
  N_{\text{eff}} &= \frac{N}{\text{DEFF}} && \text{[rumus simbolik]} \\
  &= \frac{5000}{7} \approx 714.3 && \text{[substitusi } N = 5000, \, \text{DEFF} = 7\text{]}
  \end{aligned}
  $$

**Nomor 2:**

Pemetaan simbol: $\rho_I = 0.05$ dan $n = 41$.

$$
\begin{aligned}
\text{DEFF} &= 1 + (n - 1)\rho_I && \text{[rumus simbolik]} \\
&= 1 + (41 - 1)(0.05) = 1 + 40 \times 0.05 = 1 + 2 = 3
\end{aligned}
$$

Kesimpulan peneliti tersebut keliru karena besarnya dampak klaster tidak hanya ditentukan oleh $\rho_I$, melainkan oleh perkalian $(n - 1)\rho_I$. Walaupun $\rho_I = 0.05$ terlihat kecil, ukuran klaster $n = 41$ membuat $\text{DEFF} = 3$. Artinya, ragam penduga di bawah data berklaster sebenarnya $3$ kali lebih besar daripada yang diasumsikan OLS. Jika ia tetap memakai OLS biasa, *standard error* yang dilaporkan akan terlalu kecil sebesar $\sqrt{3} \approx 1.732$ kali dibandingkan *standard error* sebenarnya, sehingga uji signifikansi menjadi terlalu mudah menolak $H_0$ (selang kepercayaan terlalu sempit).

<div style="page-break-before: always;"></div>

#### Catatan Tambahan Hasil Diskusi (Subtopik 1.2)

1. **Interpretasi $\text{DEFF}$ dan $N_{\text{eff}}$ dalam Konteks OLS vs *Mixed Model*:**
   Selain digunakan dalam perencanaan survei (*sampling*), $\text{DEFF}$ dan $N_{\text{eff}}$ memiliki arti langsung saat kita membandingkan model satu level (OLS) dengan *linear mixed models* (LMM):
   - **Mengapa OLS gagal pada penduga level-2?** Pada regresi OLS, rumus ragam klasik $\sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}$ menganggap seolah-olah seluruh $N$ siswa memberikan informasi yang saling bebas. Padahal, untuk rata-rata global maupun koefisien prediktor yang hanya bervariasi di level sekolah (`snijders-2012`, Bagian 11, PDF hlm. 77), informasi efektif yang tersedia hanyalah sekitar $N_{\text{eff}} = N / \text{DEFF}$ (bukan $N$). Akibatnya, OLS menghasilkan *standard error* yang terlalu kecil sebesar $\sqrt{\text{DEFF}}$ kali.
   - **Bagaimana *mixed model* (LMM) menanganinya?** LMM tidak menyusutkan jumlah baris data menjadi $N_{\text{eff}}$, melainkan langsung memodelkan korelasi antar siswa dalam sekolah melalui matriks kovarians $\mathbf{V}_i = \mathbf{Z}_i\mathbf{D}\mathbf{Z}_i^\top + \sigma^2\mathbf{I}_{n_i}$ (`demidenko-2013`, Bab 2 Bagian 2.4.2, PDF hlm. 101). Dengan memasukkan $\mathbf{V}_i^{-1}$ ke estimator GLS $(\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{X})^{-1}$, LMM secara otomatis menimbang kontribusi informasi antar sekolah dan dalam sekolah secara tepat sehingga *standard error* prediktor level sekolah kembali realistis.

2. **Angka Nyata Eksplorasi Awal Data Sains PISA (`Analisis/scie/01_klaster/`):**
   Pada tahap diagnostik klaster cabang `scie/` (`Analisis/scie/01_klaster/out/laporan.md`), model kosong (*null model*) `PV1SCIE ~ 1 + (1 | schid)` dijalankan pada $N = 13250$ siswa dari $M = 419$ sekolah (rata-rata $\bar{n} = 31.62$ siswa per sekolah), dan diperoleh hasil berikut:
   - $\hat{\tau}^2 = 1897.08$ (simpangan baku antar sekolah $\sqrt{1897.08} \approx 43.6$ poin pada skala PISA) dan $\hat{\sigma}^2 = 3014.49$.
   - $\text{ICC} = \frac{1897.08}{1897.08 + 3014.49} = 0.3862$, artinya **$38.62\%$** keragaman skor sains siswa berada di level antar sekolah (jauh di atas kisaran umum $0.05$ sampai $0.25$ pada `snijders-2012`, Bagian 4, PDF hlm. 12).
   - $\text{DEFF}_{\text{klaster}} = 1 + (31.62 - 1) \times 0.3862 = 12.83$.
   - Akibatnya, ukuran sampel efektif untuk rata-rata skor sains dari $13250$ siswa menyusut menjadi $N_{\text{eff}} = \frac{13250}{12.83} \approx 1033$ siswa. Jika digabungkan dengan efek bobot survei ($\text{DEFF}_{\text{bobot}} = 2.02$), total inflasi ragam mencapai $\text{DEFF}_{\text{total}} = 25.96$. Angka empiris ini membuktikan secara langsung bahwa pemodelan satu level (OLS atau *random forest* standar tanpa *random effects*) sangat tidak memadai untuk data sains PISA Indonesia.
