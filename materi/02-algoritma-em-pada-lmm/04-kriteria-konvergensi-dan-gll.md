# Modul 2.4: Kriteria Konvergensi Log-Likelihood dan GLL

## Memantau Konvergensi EM pada LMM, MERT, dan MERF

---

### 1. Kriteria Konvergensi pada LMM Klasik (`demidenko-2013`)

Pada algoritma iteratif untuk memaksimalkan *observed-data log-likelihood* $\ell_{\text{obs}}(\boldsymbol{\theta})$ pada LMM, kita memerlukan aturan berhenti (*stopping criterion*) untuk memutuskan kapan iterasi sudah konvergen (`demidenko-2013`, Bab 2 Bagian 2.15.5, hlm. PDF 135–136).

Secara praktis, ada dua kriteria berbasis selisih antar iterasi berturut-turut dengan toleransi kecil $\varepsilon > 0$ (misalnya $\varepsilon = 10^{-5}$ atau $10^{-6}$):

1. **Selisih nilai *log-likelihood*:**
   $$
   \left|\ell_{\text{obs}}\!\left(\boldsymbol{\theta}^{(r)}\right) - \ell_{\text{obs}}\!\left(\boldsymbol{\theta}^{(r-1)}\right)\right| < \varepsilon
   $$
   (atau versi relatifnya, $\frac{|\ell_{\text{obs}}(\boldsymbol{\theta}^{(r)}) - \ell_{\text{obs}}(\boldsymbol{\theta}^{(r-1)})|}{|\ell_{\text{obs}}(\boldsymbol{\theta}^{(r-1)})|} < \varepsilon$).
2. **Selisih nilai parameter:**
   $$
   \left\|\boldsymbol{\theta}^{(r)} - \boldsymbol{\theta}^{(r-1)}\right\| < \varepsilon
   $$

Namun, `demidenko-2013` (Bagian 2.15.5, hlm. PDF 135–136) memberikan **peringatan kritis**: dua iterasi berturut-turut yang sangat berdekatan hanya menunjukkan bahwa iterasi berikutnya tidak lagi menaikkan $\ell_{\text{obs}}$ secara berarti, **belum otomatis menjamin titik maksimum lokal telah tercapai** (terutama pada algoritma EM yang laju konvergensinya bisa melambat sangat drastis saat $\mathbf{D}$ mendekati $\mathbf{0}$, seperti dibahas di `demidenko-2013` Bagian 2.12, hlm. PDF 119–121).

Untuk memastikan titik maksimum lokal benar-benar tercapai pada LMM parametrik:
- Bila $\hat{\mathbf{D}}$ di titik akhir bersifat **definit positif** (berada di bagian dalam ruang parameter), syarat perlu orde pertama adalah vektor gradien bernilai nol:
  $$
  \left\|\frac{\partial \ell_{\text{obs}}}{\partial \boldsymbol{\theta}}\right\| \approx 0
  $$
  Pada Newton-Raphson atau Fisher Scoring, `demidenko-2013` (hlm. PDF 136) menggunakan kriteria gradien relatif $(\mathbf{g}^\top \mathbf{H}^{-1}\mathbf{g})^{1/2} < \varepsilon$ dengan $\varepsilon \approx 10^{-5}$.
- Bila $\hat{\mathbf{D}}$ di titik akhir bersifat **singular** (berada di batas ruang parameter semidefinit positif), gradien tidak harus nol dan syarat optimalitasnya mengikuti kondisi Kuhn-Tucker (`demidenko-2013`, Persamaan 2.141, hlm. PDF 136).

---

### 2. Kriteria *Generalized Log-Likelihood* (GLL) pada MERT dan MERF

Ketika bagian *fixed effects* linear $\mathbf{X}_i\boldsymbol{\beta}$ diganti oleh pohon regresi tunggal (MERT, `hajjem-2011`, Bagian 2.2, Persamaan 3, hlm. PDF 3) atau *random forest* (MERF, `hajjem-2014`, Bagian 2, Persamaan 2, hlm. PDF 4), kita **tidak lagi memiliki gradien analitik** $\partial \ell_{\text{obs}} / \partial \boldsymbol{\beta}$ karena $f(\mathbf{X}_i)$ berbentuk nonparametrik.

Sebagai gantinya, `hajjem-2011` (hlm. PDF 3) dan `hajjem-2014` (hlm. PDF 4) memantau konvergensi pada setiap iterasi menggunakan kriteria ***generalized log-likelihood* (GLL)**:

$$
\operatorname{GLL}\!\left(f, \mathbf{b}_i \mid \mathbf{y}\right) = \sum_{i=1}^{M}\left\{\left[\mathbf{y}_i - f(\mathbf{X}_i) - \mathbf{Z}_i\mathbf{b}_i\right]^\top \mathbf{R}_i^{-1}\left[\mathbf{y}_i - f(\mathbf{X}_i) - \mathbf{Z}_i\mathbf{b}_i\right] + \mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i + \ln|\mathbf{D}| + \ln|\mathbf{R}_i|\right\}
$$

Keterangan simbol dan dimensi:
- $\hat{\boldsymbol{\epsilon}}_i = \mathbf{y}_i - \hat{f}(\mathbf{X}_i) - \mathbf{Z}_i\hat{\mathbf{b}}_i \in \mathbb{R}^{n_i \times 1}$: vektor residual terduga sekolah ke-$i$.
- $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i} \in \mathbb{R}^{n_i \times n_i}$: matriks kovarians galat bersyarat (diagonal).
- $\mathbf{D} \in \mathbb{R}^{q \times q}$: matriks kovarians *random effects* $\mathbf{b}_i \in \mathbb{R}^{q \times 1}$.

#### Ilustrasi Isi Matriks $\mathbf{R}_i^{-1}$ dan $|\mathbf{R}_i|$ Ukuran Mini ($n_i = 2$)

Karena $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}$ berbentuk matriks diagonal, invers dan determinannya dapat dihitung secara langsung tanpa operasi matriks mahal:

$$
\mathbf{R}_i = \begin{bmatrix} \sigma^2 & 0 \\ 0 & \sigma^2 \end{bmatrix}_{2 \times 2}, \qquad
\mathbf{R}_i^{-1} = \begin{bmatrix} \frac{1}{\sigma^2} & 0 \\ 0 & \frac{1}{\sigma^2} \end{bmatrix}_{2 \times 2} = \frac{1}{\sigma^2}\mathbf{I}_2, \qquad
|\mathbf{R}_i| = (\sigma^2)^2 \implies \ln|\mathbf{R}_i| = 2\ln\sigma^2
$$

Secara umum untuk sekolah dengan $n_i$ siswa, $|\mathbf{R}_i| = (\sigma^2)^{n_i}$ sehingga $\ln|\mathbf{R}_i| = n_i\ln\sigma^2$, dan $\hat{\boldsymbol{\epsilon}}_i^\top \mathbf{R}_i^{-1}\hat{\boldsymbol{\epsilon}}_i = \frac{1}{\sigma^2}\hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i$.

---

### 3. Asal-Usul Matematis GLL: Hubungan Langsung dengan $\ell_{\text{com}}$

Dari mana sebenarnya rumus GLL berasal? Mari kita bandingkan langsung dengan *complete-data log-likelihood* $\ell_{\text{com}}$ yang telah kita turunkan pada Subtopik 2.1 (`demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 118–119; `hajjem-2011`, Bagian 2.2, hlm. PDF 3).

Dari Subtopik 2.1, kepadatan bersama lengkap adalah $f(\mathbf{y}, \mathbf{b}) = \prod_{i=1}^{M} f(\mathbf{y}_i \mid \mathbf{b}_i)\,f(\mathbf{b}_i)$, sehingga:

$$
\begin{aligned}
\ell_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b})
&= \sum_{i=1}^{M}\left[-\frac{n_i}{2}\ln(2\pi) - \frac{1}{2}\ln|\mathbf{R}_i| - \frac{1}{2}\boldsymbol{\epsilon}_i^\top \mathbf{R}_i^{-1}\boldsymbol{\epsilon}_i\right]
+ \sum_{i=1}^{M}\left[-\frac{q}{2}\ln(2\pi) - \frac{1}{2}\ln|\mathbf{D}| - \frac{1}{2}\mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i\right] \\
&= -\frac{N + Mq}{2}\ln(2\pi) - \frac{1}{2}\sum_{i=1}^{M}\left\{\boldsymbol{\epsilon}_i^\top \mathbf{R}_i^{-1}\boldsymbol{\epsilon}_i + \mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i + \ln|\mathbf{D}| + \ln|\mathbf{R}_i|\right\}
\end{aligned}
$$

- *Sifat logaritma produk*: $\ln\prod_{i=1}^{M} a_i = \sum_{i=1}^{M} \ln a_i$, dan $\sum_{i=1}^{M} n_i = N$.
- *Sifat eksponen dan faktorisasi*: mengeluarkan faktor $-\frac{1}{2}$ dari keempat suku variabel menghasilkan persis isi penjumlahan pada rumus GLL.

Kalikan kedua ruas dengan $-2$ lalu pindahkan konstanta $(N + Mq)\ln(2\pi)$:

$$
\operatorname{GLL}\!\left(f, \mathbf{b}_i \mid \mathbf{y}\right) = -2\,\ell_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b}) - (N + Mq)\ln(2\pi)
$$

Hasil ini menjelaskan tiga sifat kunci GLL secara sekaligus:

1. **Arah optimasi berlawanan tanda dengan $\ell_{\text{com}}$:** Karena dikalikan $-2$, **memaksimalkan $\ell_{\text{com}}$ setara dengan meminimalkan GLL**. Maka selama iterasi berjalan baik, nilai GLL cenderung **menurun** hingga stabil mendatar.
2. **Keseimbangan antara *fit* dan kompleksitas ragam:**
   - Suku $\hat{\boldsymbol{\epsilon}}_i^\top \mathbf{R}_i^{-1}\hat{\boldsymbol{\epsilon}}_i$ mengukur ketidaksesuaian (*residual fit*) yang diskalakan oleh $\sigma^2$.
   - Suku $\hat{\mathbf{b}}_i^\top \mathbf{D}^{-1}\hat{\mathbf{b}}_i$ memberi penalti bila dugaan *random effects* $\hat{\mathbf{b}}_i$ terlalu besar relatif terhadap ragamnya $\mathbf{D}$.
   - Suku $\ln|\mathbf{D}| + \ln|\mathbf{R}_i|$ mencegah $\sigma^2$ dan $\mathbf{D}$ membesar tak terbatas hanya untuk mengecilkan dua suku pertama.
3. **Perbedaan dengan $\ell_{\text{obs}}$:** Berbeda dengan $\ell_{\text{obs}}$ yang mengintegralkan $\mathbf{b}_i$ keluar sehingga membutuhkan $\mathbf{V}_i^{-1}$ dan $\ln|\mathbf{V}_i|$ berukuran $n_i \times n_i$, GLL hanya menyubstitusikan dugaan titik $\hat{\mathbf{b}}_i$ langsung ke $-2\ell_{\text{com}}$. Ini membuat GLL sangat cepat dihitung pada setiap iterasi.

#### Tabel Perbandingan $\ell_{\text{obs}}$ vs $\operatorname{GLL}$

| Aspek | *Observed-Data Log-Likelihood* ($\ell_{\text{obs}}$) | *Generalized Log-Likelihood* ($\operatorname{GLL}$) |
|---|---|---|
| Basis rumus | Distribusi marginal $\mathbf{y}_i \sim \mathcal{N}(\mathbf{X}_i\boldsymbol{\beta}, \mathbf{V}_i)$ | $-2\ell_{\text{com}}$ (tanpa konstanta $2\pi$) dievaluasi di $(\hat{f}, \hat{\mathbf{b}}_i)$ |
| Arah target | Dimaksimalkan (naik monoton pada EM LMM) | Diminimalkan (cenderung turun lalu mendatar) |
| Matriks yang diinvers | $\mathbf{V}_i \in \mathbb{R}^{n_i \times n_i}$ (penuh) | $\mathbf{R}_i = \sigma^2\mathbf{I}_{n_i}$ (diagonal) dan $\mathbf{D} \in \mathbb{R}^{q \times q}$ |
| Dipakai pada | LMM parametrik (`demidenko-2013`) | MERT (`hajjem-2011`) dan MERF (`hajjem-2014`) |

---

### 4. Aturan Penghentian Praktis GLL pada MERF (`hajjem-2014`)

Pada `hajjem-2014` (Bagian 3, hlm. PDF 5), kriteria berhenti berbasis GLL tidak langsung menghentikan loop pada iterasi pertama kali perubahan GLL kecil, karena pada MERF langkah *random forest* mengandung keacakan *bootstrap* dan pemilihan acak prediktor sehingga nilai GLL dapat sedikit berfluktuasi (*jitter*) antar iterasi.

Oleh karena itu, `hajjem-2014` (hlm. PDF 5) menerapkan aturan penghentian tiga lapis:
1. **Batas iterasi minimum:** memaksa minimal iterasi tertentu (pada simulasi `hajjem-2014`: $100$ iterasi untuk MERF dan $50$ iterasi untuk MERT) untuk menghindari *early stopping* dini.
2. **Kriteria perubahan absolut GLL:** setelah melewati iterasi minimum, iterasi berhenti bila:
   $$
   \left|\operatorname{GLL}^{(r)} - \operatorname{GLL}^{(r-1)}\right| < \varepsilon
   $$
   dengan $\varepsilon = 10^{-4}$ pada simulasi `hajjem-2014` (hlm. PDF 5).
3. **Batas iterasi maksimum:** menghentikan loop jika mencapai batas maksimum (misalnya $200$ iterasi) agar tidak berjalan tanpa henti bila terjadi fluktuasi kecil di sekitar optimum.

---

### 5. Ilustrasi Numerik Mini: Menghitung Nilai $\operatorname{GLL}^{(1)}$

Kita sambung langsung hasil iterasi $r = 1$ dari Subtopik 2.3 untuk $M = 2$ sekolah (**Sekolah A** dan **Sekolah B**, $n_A = n_B = 2$, $N = 4$, $q = 1$):
- Residual terduga: $\hat{\boldsymbol{\epsilon}}_{A(1)}^\top \hat{\boldsymbol{\epsilon}}_{A(1)} = 2600$ dan $\hat{\boldsymbol{\epsilon}}_{B(1)}^\top \hat{\boldsymbol{\epsilon}}_{B(1)} = 2600$.
- Prediksi BLUP: $\hat{b}_{A(1)} = +30$ dan $\hat{b}_{B(1)} = -30$.
- Parameter hasil M-step iterasi $r = 1$: $\hat{\sigma}^2_{(1)} = 1700$ dan $\hat{\tau}^2_{0(1)} = 1300$.

**Rumus simbolik umum** (untuk $q = 1$, $\mathbf{R}_i = \hat{\sigma}^2\mathbf{I}_{n_i}$, $\mathbf{D} = \hat{\tau}_0^2$):

$$
\operatorname{GLL}^{(1)} = \sum_{i \in \{A, B\}}\left\{\frac{\hat{\boldsymbol{\epsilon}}_{i(1)}^\top \hat{\boldsymbol{\epsilon}}_{i(1)}}{\hat{\sigma}^2_{(1)}} + \frac{\hat{b}_{i(1)}^2}{\hat{\tau}^2_{0(1)}} + \ln\!\left(\hat{\tau}^2_{0(1)}\right) + n_i\ln\!\left(\hat{\sigma}^2_{(1)}\right)\right\}
$$

**Peta simbol:** $n_A = n_B = 2$, $M = 2$, $N = 4$, $\hat{\boldsymbol{\epsilon}}_{A(1)}^\top \hat{\boldsymbol{\epsilon}}_{A(1)} = \hat{\boldsymbol{\epsilon}}_{B(1)}^\top \hat{\boldsymbol{\epsilon}}_{B(1)} = 2600$, $\hat{b}_{A(1)}^2 = \hat{b}_{B(1)}^2 = 900$, $\hat{\sigma}^2_{(1)} = 1700$, dan $\hat{\tau}^2_{0(1)} = 1300$.

**Substitusi angka per suku:**
1. **Suku residual terstandardisasi:**
   $$
   \frac{2600 + 2600}{1700} = \frac{5200}{1700} \approx 3{,}0588
   $$
2. **Suku penalti *random effects*:**
   $$
   \frac{900 + 900}{1300} = \frac{1800}{1300} \approx 1{,}3846
   $$
3. **Suku log-determinan $\mathbf{D}$:**
   $$
   2\ln(1300) \approx 2 \times 7{,}1701 = 14{,}3402
   $$
4. **Suku log-determinan $\mathbf{R}_i$:**
   $$
   (2 + 2)\ln(1700) = 4\ln(1700) \approx 4 \times 7{,}4384 = 29{,}7535
   $$

**Hasil akhir:**

$$
\operatorname{GLL}^{(1)} \approx 3{,}0588 + 1{,}3846 + 14{,}3402 + 29{,}7535 = 48{,}5372
$$

Pada iterasi $r = 2$, proses yang sama diulang untuk memperoleh $\operatorname{GLL}^{(2)}$, lalu diperiksa apakah $|\operatorname{GLL}^{(2)} - \operatorname{GLL}^{(1)}| < \varepsilon$.

---

### 6. Koneksi ke Skripsi

1. **Pemantauan konvergensi pada MERF PISA 2025:** Kriteria GLL inilah yang dipakai di dalam loop utama MERF untuk memastikan *random forest* dan komponen ragam $(\hat{\sigma}^2, \hat{\mathbf{D}})$ sudah stabil sebelum berhenti, termasuk untuk mendeteksi bila terjadi osilasi akibat sifat stokastik *random forest*.
2. **Jembatan ke Modul 6 (bobot sampling dua level):** Saat nanti kita memodifikasi MERF agar mengakomodasi bobot siswa ($\mathbf{W}_i$) dan bobot sekolah ($w_i^{(2)}$), fungsi GLL juga perlu disesuaikan dengan bobot dua level tersebut agar konsisten dengan *pseudo-log-likelihood* terbobot.

---

## 7. Latihan Pemahaman Singkat

1. **(Konseptual):** Perhatikan rumus GLL pada Bagian 2. Mengapa suku penalti $\ln|\mathbf{D}| + \ln|\mathbf{R}_i|$ wajib ada di dalam GLL? Apa yang akan terjadi pada nilai GLL seandainya kedua suku log-determinan itu dihapus dan kita hanya meminimalkan $\sum_{i=1}^{M}\left(\hat{\boldsymbol{\epsilon}}_i^\top \mathbf{R}_i^{-1}\hat{\boldsymbol{\epsilon}}_i + \hat{\mathbf{b}}_i^\top \mathbf{D}^{-1}\hat{\mathbf{b}}_i\right)$?
2. **(Konseptual / Penerapan MERF):** Pada EM untuk LMM parametrik, nilai $\ell_{\text{obs}}(\boldsymbol{\theta}^{(r)})$ dijamin naik secara monoton pada setiap iterasi. Mengapa pada MERF (`hajjem-2014`, hlm. PDF 5) nilai GLL bisa sedikit berfluktuasi (tidak selalu turun mulus) antar iterasi, dan bagaimana `hajjem-2014` mengantisipasinya agar algoritma tidak berhenti terlalu cepat?

#### Pembahasan Latihan (Subtopik 2.4)

1. **Mengapa suku penalti $\ln|\mathbf{D}| + \ln|\mathbf{R}_i|$ wajib ada di dalam GLL:**
   Seandainya kedua suku log-determinan dihapus dan kita hanya meminimalkan $\sum_{i=1}^{M}\left(\hat{\boldsymbol{\epsilon}}_i^\top \mathbf{R}_i^{-1}\hat{\boldsymbol{\epsilon}}_i + \hat{\mathbf{b}}_i^\top \mathbf{D}^{-1}\hat{\mathbf{b}}_i\right) = \sum_{i=1}^{M}\left(\frac{\hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i}{\sigma^2} + \hat{\mathbf{b}}_i^\top \mathbf{D}^{-1}\hat{\mathbf{b}}_i\right)$, maka nilai fungsi tersebut dapat dibuat **mendekati nol secara trivial** hanya dengan memperbesar $\sigma^2 \to \infty$ dan nilai eigen $\mathbf{D} \to \infty$ (tanpa memperbaiki kecocokan model sama sekali!). Suku $\ln|\mathbf{D}| + \ln|\mathbf{R}_i| = \ln|\mathbf{D}| + n_i\ln\sigma^2$ berfungsi sebagai **suku penalti kompleksitas/skala ragam** (berasal langsung dari faktor normalisasi distribusi normal multivariat pada $-2\ell_{\text{com}}$) yang membesar menuju $+\infty$ bila $\sigma^2$ atau $\mathbf{D}$ diperbesar, sehingga menyeimbangkan suku kecocokan kuadratik dan menghasilkan titik minimum yang bermakna.

2. **Mengapa nilai GLL pada MERF bisa berfluktuasi dan cara antisipasi `hajjem-2014`:**
   Pada LMM parametrik, pembaruan *fixed effects* $\hat{\boldsymbol{\beta}}_{(r)}$ bersifat deterministik dan eksak (GLS), sehingga $\ell_{\text{obs}}$ dijamin naik monoton. Sebaliknya, pada MERF (`hajjem-2014`, Bagian 2–3, hlm. PDF 4–5), fungsi *fixed effects* $\hat{f}(\mathbf{X}_i)_{(r)}$ diestimasi ulang pada setiap iterasi menggunakan *random forest* yang bersifat **stokastik** (melibatkan penarikan sampel *bootstrap* acak dan pemilihan acak subhimpunan prediktor pada setiap pemisahan simpul, serta evaluasi *out-of-bag*). Akibat keacakan (*Monte Carlo noise*) antar iterasi tersebut, nilai GLL tidak selalu turun mulus dan bisa sedikit naik-turun di sekitar titik konvergensi. Untuk mengantisipasi *early stopping* akibat kebetulan dua iterasi berdekatan memiliki selisih GLL kecil sebelum model benar-benar stabil, `hajjem-2014` (hlm. PDF 5) menerapkan **aturan tiga lapis**: memaksa jumlah iterasi minimum (misalnya $100$ iterasi pada simulasi MERF), baru kemudian memeriksa syarat $|\operatorname{GLL}^{(r)} - \operatorname{GLL}^{(r-1)}| < \varepsilon$ (dengan $\varepsilon = 10^{-4}$), serta menetapkan batas iterasi maksimum (misalnya $200$ iterasi).
