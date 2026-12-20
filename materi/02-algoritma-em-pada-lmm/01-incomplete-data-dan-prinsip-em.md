# Modul 2: Subtopik 2.1 (Data Tak Teramati dan Prinsip Algoritma EM pada LMM)

## 1. Konteks dan Definisi Formal

Pada Modul 1, kita telah menurunkan estimator *Generalized Least Squares* (GLS) untuk $\boldsymbol{\beta}$ dan BLUP untuk $\mathbf{b}_i$ dengan mengasumsikan bahwa komponen ragam $(\mathbf{D}, \sigma^2)$ sudah diketahui. Namun, dalam praktik, parameter $\boldsymbol{\theta} = (\boldsymbol{\beta}, \sigma^2, \mathbf{D})$ harus diestimasi secara bersamaan dari data respon $\mathbf{y}$.

Mengapa kita tidak bisa langsung memperoleh rumus tertutup (*closed-form*) untuk $\hat{\sigma}^2$ dan $\hat{\mathbf{D}}$ seperti pada regresi linear biasa? Karena pada fungsi *observed-data log-likelihood* LMM:

$$
\ell_{\text{obs}}(\boldsymbol{\theta}; \mathbf{y}) = -\frac{N}{2}\ln(2\pi) - \frac{1}{2}\sum_{i=1}^{M} \left[ \ln\left|\mathbf{V}_i\right| + (\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta})^\top \mathbf{V}_i^{-1} (\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta}) \right]
$$

parameter $(\mathbf{D}, \sigma^2)$ terjebak di dalam determinan $\ln|\mathbf{V}_i|$ dan invers matriks $\mathbf{V}_i^{-1} = (\mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i})^{-1}$, sementara $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ juga bergantung pada $\mathbf{V}_i^{-1}$. Akibatnya, sistem persamaan turunan $\frac{\partial \ell_{\text{obs}}}{\partial \sigma^2} = 0$ dan $\frac{\partial \ell_{\text{obs}}}{\partial \mathbf{D}} = \mathbf{0}$ bersifat non-linear dan saling terkait sehingga memerlukan algoritma iteratif (`demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 118–119).

**Algoritma *Expectation-Maximization* (EM)** (`demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 118–120, didampingi pengantar umum `wu-2010`, Bab 3 Bagian 3.4.1, hlm. PDF 121–122, dan notasi LMM-MERF `hajjem-2011`, Bagian 2.1, hlm. PDF 2) memecahkan masalah ini dengan satu gagasan kunci: **memperlakukan vektor *random effects* $\mathbf{b}_i$ sebagai data tak teramati (*missing / unobservable data*)**.

Secara formal, kita membagi struktur data menjadi tiga komponen (`wu-2010`, Bab 3 Bagian 3.4.1, hlm. PDF 122):
1. **Data teramati (*observed / incomplete data*):** $\mathbf{y}_{\text{obs}} = \{\mathbf{y}_1, \dots, \mathbf{y}_M\}$, yaitu vektor skor respon seluruh siswa yang tercatat di dalam data.
2. **Data tak teramati (*missing / latent data*):** $\mathbf{y}_{\text{mis}} = \mathbf{b} = \{\mathbf{b}_1, \dots, \mathbf{b}_M\}$, yaitu vektor *random effects* tiap sekolah yang ada di dalam model tetapi tidak pernah tercatat di tabel data.
3. **Data lengkap (*complete data*):** $\mathbf{y}_{\text{com}} = (\mathbf{y}, \mathbf{b}) = \{(\mathbf{y}_1, \mathbf{b}_1), \dots, (\mathbf{y}_M, \mathbf{b}_M)\}$.

---

## 2. Ilustrasi Visual Struktur *Incomplete Data* vs *Complete Data*

Bayangkan data mini terdiri atas $M = 2$ sekolah, masing-masing $n_1 = 2$ dan $n_2 = 2$ siswa, pada model *random intercept* $y_{ij} = \beta_0 + b_i + \epsilon_{ij}$:

| Sekolah ($i$) | Siswa ($j$) | Skor Teramati ($y_{ij}$) | Efek Sekolah ($b_i$) pada Data Nyata | Efek Sekolah ($b_i$) pada *Complete Data* |
| :---: | :---: | :---: | :---: | :---: |
| 1 | 1 | $515$ | $?$ (tak teramati) | $b_1$ (dianggap diketahui) |
| 1 | 2 | $525$ | $?$ (tak teramati) | $b_1$ (dianggap diketahui) |
| 2 | 1 | $470$ | $?$ (tak teramati) | $b_2$ (dianggap diketahui) |
| 2 | 2 | $490$ | $?$ (tak teramati) | $b_2$ (dianggap diketahui) |

Dalam bentuk vektor per sekolah ($n_1 = 2, q = 1$):

$$
\mathbf{y}_1 = \begin{bmatrix} 515 \\ 525 \end{bmatrix}_{2 \times 1} \text{ (teramati)}, \qquad \mathbf{b}_1 = \begin{bmatrix} ? \end{bmatrix}_{1 \times 1} \text{ (tak teramati)}
$$

Pertanyaan kunci yang menggerakkan algoritma EM adalah: **andaikan kolom $b_1, \dots, b_M$ tersebut benar-benar teramati, seberapa mudah kita menduga $\boldsymbol{\beta}$, $\sigma^2$, dan $\mathbf{D}$?** Jawabannya akan langsung terlihat pada penurunan *complete-data log-likelihood* berikut.

---

## 3. Penurunan *Complete-Data Log-Likelihood* ($\ell_{\text{com}}$) Langkah demi Langkah

Untuk satu sekolah ke-$i$, kita membentuk fungsi kepadatan peluang bersama (*joint density*) dari pasangan $(\mathbf{y}_i, \mathbf{b}_i)$ menggunakan aturan perkalian peluang bersyarat:

$$
f(\mathbf{y}_i, \mathbf{b}_i \mid \boldsymbol{\theta}) = f(\mathbf{y}_i \mid \mathbf{b}_i, \boldsymbol{\beta}, \sigma^2) \cdot f(\mathbf{b}_i \mid \mathbf{D})
$$

Perhatikan distribusi masing-masing faktor dari definisi LMM (`hajjem-2011`, Bagian 2.1, Persamaan 1, hlm. PDF 2):
1. **Distribusi bersyarat $\mathbf{y}_i \mid \mathbf{b}_i$:** ketika $\mathbf{b}_i$ sudah diketahui (diperlakukan tetap), satu-satunya sumber keacakan tersisa adalah $\boldsymbol{\epsilon}_i \sim \mathcal{N}_{n_i}(\mathbf{0}, \sigma^2 \mathbf{I}_{n_i})$, sehingga:
   $$
   \mathbf{y}_i \mid \mathbf{b}_i \sim \mathcal{N}_{n_i}\left(\mathbf{X}_i \boldsymbol{\beta} + \mathbf{Z}_i \mathbf{b}_i, \; \sigma^2 \mathbf{I}_{n_i}\right)
   $$
   Fungsi kepadatannya adalah:
   $$
   f(\mathbf{y}_i \mid \mathbf{b}_i, \boldsymbol{\beta}, \sigma^2) = (2\pi)^{-n_i/2} \left|\sigma^2 \mathbf{I}_{n_i}\right|^{-1/2} \exp\left( -\frac{1}{2\sigma^2} (\mathbf{y}_i - \mathbf{X}_i \boldsymbol{\beta} - \mathbf{Z}_i \mathbf{b}_i)^\top (\mathbf{y}_i - \mathbf{X}_i \boldsymbol{\beta} - \mathbf{Z}_i \mathbf{b}_i) \right)
   $$
2. **Distribusi marginal $\mathbf{b}_i$:**
   $$
   \mathbf{b}_i \sim \mathcal{N}_q(\mathbf{0}, \mathbf{D})
   $$
   Fungsi kepadatannya adalah:
   $$
   f(\mathbf{b}_i \mid \mathbf{D}) = (2\pi)^{-q/2} \left|\mathbf{D}\right|^{-1/2} \exp\left( -\frac{1}{2} \mathbf{b}_i^\top \mathbf{D}^{-1} \mathbf{b}_i \right)
   $$

**Asal-usul sifat matriks pada determinan dan invers:**
- Karena $\sigma^2 \mathbf{I}_{n_i}$ adalah matriks diagonal berukuran $n_i \times n_i$ dengan seluruh elemen diagonal bernilai $\sigma^2 > 0$, determinannya adalah hasil kali semua elemen diagonal, yaitu $\left|\sigma^2 \mathbf{I}_{n_i}\right| = (\sigma^2)^{n_i}$.
- Matriks $\mathbf{D} \in \mathbb{R}^{q \times q}$ diasumsikan simetris definit positif sehingga determinannya $|\mathbf{D}| > 0$ (logaritmanya terdefinisi) dan inversnya $\mathbf{D}^{-1}$ ada.

Karena antar sekolah $i = 1, \dots, M$ saling independen, *complete-data likelihood* adalah perkalian dari seluruh sekolah:

$$
L_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b}) = \prod_{i=1}^{M} f(\mathbf{y}_i \mid \mathbf{b}_i, \boldsymbol{\beta}, \sigma^2) \cdot f(\mathbf{b}_i \mid \mathbf{D})
$$

Sekarang ambil logaritma natural ($\ln$) pada kedua ruas langkah demi langkah:

$$
\begin{aligned}
\ell_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b})
&= \ln L_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b}) \\
&= \sum_{i=1}^{M} \left[ \ln f(\mathbf{y}_i \mid \mathbf{b}_i, \boldsymbol{\beta}, \sigma^2) + \ln f(\mathbf{b}_i \mid \mathbf{D}) \right] \\
&= \sum_{i=1}^{M} \left[ -\frac{n_i}{2}\ln(2\pi) - \frac{1}{2}\ln\left((\sigma^2)^{n_i}\right) - \frac{1}{2\sigma^2} \|\mathbf{y}_i - \mathbf{X}_i \boldsymbol{\beta} - \mathbf{Z}_i \mathbf{b}_i\|^2 \right] \\
&\quad + \sum_{i=1}^{M} \left[ -\frac{q}{2}\ln(2\pi) - \frac{1}{2}\ln|\mathbf{D}| - \frac{1}{2}\mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i \right]
\end{aligned}
$$

Catatan sifat pada langkah di atas:
- *Sifat logaritma perkalian*: $\ln\left(\prod_{i=1}^{M} a_i b_i\right) = \sum_{i=1}^{M} (\ln a_i + \ln b_i)$.
- *Sifat logaritma pangkat*: $\ln\left((\sigma^2)^{n_i}\right) = n_i \ln\sigma^2$ dan $\ln(|\mathbf{D}|^{-1/2}) = -\frac{1}{2}\ln|\mathbf{D}|$.
- *Sifat logaritma eksponensial*: $\ln(\exp(u)) = u$.

Dengan mengumpulkan konstanta $C = -\frac{N + Mq}{2}\ln(2\pi)$ dan memakai $\sum_{i=1}^{M} n_i = N$, diperoleh bentuk akhir ***complete-data log-likelihood***:

$$
\ell_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b}) = C \underbrace{-\frac{N}{2}\ln\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^{M} \|\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i\mathbf{b}_i\|^2}_{\text{hanya bergantung pada } (\boldsymbol{\beta}, \, \sigma^2)} \underbrace{-\frac{M}{2}\ln|\mathbf{D}| - \frac{1}{2}\sum_{i=1}^{M} \mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i}_{\text{hanya bergantung pada } \mathbf{D}}
$$

Keterangan simbol dan dimensi:
- $N = \sum_{i=1}^{M} n_i$: total siswa pada seluruh sekolah.
- $M$: jumlah sekolah (klaster).
- $\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i\mathbf{b}_i = \boldsymbol{\epsilon}_i \in \mathbb{R}^{n_i \times 1}$: vektor galat level siswa jika $\mathbf{b}_i$ diketahui.
- $\mathbf{b}_i \in \mathbb{R}^{q \times 1}$: vektor *random effects* sekolah ke-$i$.

**Mengapa $\ell_{\text{com}}$ jauh lebih sederhana daripada $\ell_{\text{obs}}$?**
1. **Tidak ada lagi invers $\mathbf{V}_i^{-1}$ atau determinan $\ln|\mathbf{V}_i|$** berukuran $n_i \times n_i$!
2. **Parameter terpisah sempurna (*separable*):** $(\boldsymbol{\beta}, \sigma^2)$ dan $\mathbf{D}$ berada pada dua blok penjumlahan yang benar-benar terpisah.
3. **Andaikan $\mathbf{b}_i$ diketahui**, menyamakan turunan $\ell_{\text{com}}$ dengan nol langsung menghasilkan **rumus tertutup instan**:
   $$
   \hat{\sigma}^2_{\text{com}} = \frac{1}{N}\sum_{i=1}^{M} \|\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i\mathbf{b}_i\|^2, \qquad \hat{\mathbf{D}}_{\text{com}} = \frac{1}{M}\sum_{i=1}^{M} \mathbf{b}_i \mathbf{b}_i^\top
   $$

---

## 4. Arsitektur Dua Langkah Algoritma EM dan Sifat Konvergensinya

Masalahnya, di dunia nyata $\mathbf{b}_i$ **tidak pernah teramati**. Jadi kita tidak bisa langsung menghitung $\|\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i\mathbf{b}_i\|^2$ maupun $\mathbf{b}_i \mathbf{b}_i^\top$.

Algoritma EM (`wu-2010`, Bab 3 Bagian 3.4.1, hlm. PDF 122; `demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 118–119) menjembatani celah ini dengan mengulang dua langkah secara bergantian pada setiap iterasi $r = 1, 2, \dots$:

1. **E-step (*Expectation step*):**
   Hitung **ekspektasi bersyarat** dari *complete-data log-likelihood* terhadap distribusi bersyarat data tak teramati $\mathbf{b}$ given data teramati $\mathbf{y}$ dan dugaan parameter sementara $\boldsymbol{\theta}^{(r-1)}$:
   $$
   Q\left(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(r-1)}\right) = \mathbb{E}\left[ \ell_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b}) \;\middle|\; \mathbf{y}, \, \boldsymbol{\theta}^{(r-1)} \right]
   $$
   > [!IMPORTANT] Jebakan Konseptual yang Wajib Dihindari
   > E-step **bukan** sekadar menebak $\mathbf{b}_i$ dengan $\hat{\mathbf{b}}_i = \mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]$ lalu memasukkannya begitu saja ke rumus $\hat{\mathbf{D}}_{\text{com}} = \frac{1}{M}\sum \hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top$! Karena $\ell_{\text{com}}$ mengandung suku kuadratik $\mathbf{b}_i \mathbf{b}_i^\top$, ekspektasi kuadrat tidak sama dengan kuadrat ekspektasi:
   > $$
   > \mathbb{E}\left[\mathbf{b}_i \mathbf{b}_i^\top \mid \mathbf{y}_i\right] = \hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \operatorname{Cov}\left(\mathbf{b}_i \mid \mathbf{y}_i\right)
   > $$
   > Suku tambahan $\operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i)$ inilah yang akan kita turunkan utuh pada Subtopik 2.2 dan 2.3 untuk memunculkan suku koreksi *trace* pada $\hat{\sigma}^2$ dan $\hat{\mathbf{D}}$.

2. **M-step (*Maximization step*):**
   Cari parameter baru $\boldsymbol{\theta}^{(r)} = (\hat{\boldsymbol{\beta}}^{(r)}, \hat{\sigma}^{2(r)}, \hat{\mathbf{D}}^{(r)})$ yang memaksimumkan fungsi $Q(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(r-1)})$:
   $$
   \boldsymbol{\theta}^{(r)} = \arg\max_{\boldsymbol{\theta}} Q\left(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(r-1)}\right)
   $$

**Dua keunggulan dan satu kelemahan EM pada LMM (`demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 119):**
- **Keunggulan 1 (Kenaikan monoton):** pada setiap iterasi, *observed-data log-likelihood* pasti meningkat (tidak pernah turun), yakni $\ell_{\text{obs}}(\boldsymbol{\theta}^{(r)}) \ge \ell_{\text{obs}}(\boldsymbol{\theta}^{(r-1)})$, sehingga algoritma sangat stabil tanpa perlu memilih *step size*.
- **Keunggulan 2 (Matriks ragam selalu definit positif):** apabila matriks awal $\hat{\mathbf{D}}^{(0)}$ definit positif, pembaruan EM menjamin $\hat{\mathbf{D}}^{(r)}$ **selalu simetris definit positif** pada setiap iterasi (Persamaan 2.121, hlm. PDF 119), berbeda dengan Newton-Raphson atau Fisher Scoring yang dapat melompat ke nilai ragam negatif.
- **Kelemahan:** laju konvergensi EM dapat melambat apabila nilai sejati $\mathbf{D}$ sangat dekat dengan $\mathbf{0}$ (`demidenko-2013`, hlm. PDF 119).

---

## 5. Ilustrasi Numerik Mini: *Complete Data* vs Bahaya Mengabaikan Ketidakpastian $\mathbf{b}_i$

Gunakan kembali data mini $M = 2$ sekolah ($n_1 = 2, n_2 = 2$, total $N = 4$) dengan model *random intercept* ($q = 1$, $\mathbf{Z}_i = \mathbf{1}_2$, $\beta_0 = 500$):
- Sekolah 1: $y_{11} = 515$, $y_{12} = 525$.
- Sekolah 2: $y_{21} = 470$, $y_{22} = 490$.

### 5.1 Andaikan $b_1$ dan $b_2$ Benar-Benar Teramati (*Complete Data*)

Misalkan nilai sejati yang sebenarnya adalah $b_1 = +20$ dan $b_2 = -20$.

1. **Hitung $\hat{\sigma}^2_{\text{com}}$:**
   - Rumus simbolik umum:
     $$
     \hat{\sigma}^2_{\text{com}} = \frac{1}{N}\sum_{i=1}^{M}\sum_{j=1}^{n_i} \left(y_{ij} - \beta_0 - b_i\right)^2
     $$
   - Peta simbol: $N = 4$, $\beta_0 = 500$, $b_1 = +20$, $b_2 = -20$, $y_{11} = 515$, $y_{12} = 525$, $y_{21} = 470$, $y_{22} = 490$.
   - Substitusi angka:
     $$
     \begin{aligned}
     \hat{\sigma}^2_{\text{com}}
     &= \frac{1}{4}\left[(515 - 500 - 20)^2 + (525 - 500 - 20)^2 + (470 - 500 - (-20))^2 + (490 - 500 - (-20))^2\right] \\
     &= \frac{1}{4}\left[(-5)^2 + 5^2 + (-10)^2 + 10^2\right] \\
     &= \frac{25 + 25 + 100 + 100}{4} = \frac{250}{4} = 62{,}5
     \end{aligned}
     $$
2. **Hitung $\hat{\tau}^2_{0,\text{com}}$:**
   - Rumus simbolik umum: $\hat{\tau}^2_{0,\text{com}} = \frac{1}{M}\sum_{i=1}^{M} b_i^2$.
   - Peta simbol: $M = 2$, $b_1 = +20$, $b_2 = -20$.
   - Substitusi angka:
     $$
     \hat{\tau}^2_{0,\text{com}} = \frac{20^2 + (-20)^2}{2} = \frac{400 + 400}{2} = 400
     $$

### 5.2 Mengapa Mengganti $b_i$ Hanya dengan Tebakan $\hat{b}_i$ (Tanpa $\operatorname{Var}(b_i \mid \mathbf{y}_i)$) Menghasilkan Bias?

Di dunia nyata, $b_1$ dan $b_2$ tidak diketahui. Jika kita hanya memprediksi keduanya dengan BLUP $\hat{b}_i$ (yang mengalami *shrinkage* menuju $0$, misalkan $\hat{b}_1 = +14$ dan $\hat{b}_2 = -14$) lalu langsung menghitung $\frac{1}{M}\sum \hat{b}_i^2$ secara naif:
- Substitusi angka:
  $$
  \hat{\tau}^2_{0,\text{naif}} = \frac{14^2 + (-14)^2}{2} = \frac{196 + 196}{2} = 196
  $$
Nilainya ($196$) jauh lebih kecil daripada ragam sebenarnya ($400$)! Karena $\hat{b}_i$ sudah mengalami *shrinkage* (ragam prediksi $\hat{b}_i$ selalu lebih kecil daripada ragam variabel acak aslinya $b_i$), E-step wajib menambahkan kembali ragam bersyarat $\operatorname{Var}(b_i \mid \mathbf{y}_i)$ agar dugaan $\hat{\tau}_0^2$ tidak menyusut bias ke bawah.

---

## 6. Koneksi ke Skripsi

Kerangka *incomplete data* pada algoritma EM inilah yang menjadi **jembatan utama lahirnya MERF** (`hajjem-2011`, Bagian 2.1, hlm. PDF 2; `hajjem-2014`, Bagian 2, hlm. PDF 3–4):
- Metode optimasi lain seperti Newton-Raphson atau Fisher Scoring membutuhkan turunan pertama dan kedua dari *log-likelihood* terhadap parameter *fixed effects* $\boldsymbol{\beta}$. Jika $\mathbf{X}_i\boldsymbol{\beta}$ diganti oleh *random forest* $f(\mathbf{X}_i)$, turunan semacam itu tidak ada.
- Sebaliknya, karena algoritma EM memisahkan pembaruan *fixed effects* (seolah $\mathbf{b}_i$ diketahui sehingga targetnya hanyalah $\mathbf{y}_i - \mathbf{Z}_i\hat{\mathbf{b}}_i$) dari pembaruan komponen ragam $(\hat{\sigma}^2, \hat{\mathbf{D}})$, `merf.py` cukup melatih *random forest* pada respon terkoreksi $\mathbf{y}_i^* = \mathbf{y}_i - \mathbf{Z}_i\hat{\mathbf{b}}_i$ di dalam loop EM, lalu memperbarui $\hat{\mathbf{b}}_i$, $\hat{\sigma}^2$, dan $\hat{\mathbf{D}}$ dengan rumus EM LMM yang sama persis!

---

## 7. Latihan Pemahaman Singkat

1. **(Konseptual):** Mengapa pada fungsi *complete-data log-likelihood* $\ell_{\text{com}}(\boldsymbol{\theta}; \mathbf{y}, \mathbf{b})$, matriks kovarians $\mathbf{V}_i = \mathbf{Z}_i\mathbf{D}\mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$ menghilang dan berganti menjadi matriks diagonal $\sigma^2 \mathbf{I}_{n_i}$? Hubungkan jawaban Anda dengan konsep *independensi bersyarat* dari Subtopik 1.1!
2. **(Konseptual & Hitung Mini):** Misalkan pada sebuah iterasi EM untuk model *random intercept* dengan $M = 2$ sekolah, diperoleh prediksi BLUP $\hat{b}_1 = +10$ dan $\hat{b}_2 = -10$, serta ragam bersyarat $\operatorname{Var}(b_1 \mid \mathbf{y}_1) = \operatorname{Var}(b_2 \mid \mathbf{y}_2) = 50$. Hitunglah:
   - Dugaan naif $\hat{\tau}^2_{0,\text{naif}} = \frac{1}{M}\sum_{i=1}^{M} \hat{b}_i^2$.
   - Dugaan EM yang benar $\hat{\tau}^2_{0,\text{EM}} = \frac{1}{M}\sum_{i=1}^{M} \mathbb{E}[b_i^2 \mid \mathbf{y}_i]$ dengan memakai identitas $\mathbb{E}[b_i^2 \mid \mathbf{y}_i] = \hat{b}_i^2 + \operatorname{Var}(b_i \mid \mathbf{y}_i)$.

#### Pembahasan Latihan (Subtopik 2.1)

1. **Mengapa $\mathbf{V}_i$ menghilang dan berganti menjadi $\sigma^2 \mathbf{I}_{n_i}$ pada $\ell_{\text{com}}$:**
   Pada *observed-data log-likelihood* $\ell_{\text{obs}}$, kita memodelkan distribusi **marginal** $\mathbf{y}_i$ ketika $\mathbf{b}_i$ belum diketahui. Karena seluruh siswa di sekolah ke-$i$ berbagi faktor sekolah $\mathbf{b}_i$ yang sama dan masih acak, skor mereka saling berkorelasi sehingga matriks kovariansnya berbentuk $\mathbf{V}_i = \mathbf{Z}_i\mathbf{D}\mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$ (tidak diagonal). Sebaliknya, pada *complete-data log-likelihood* $\ell_{\text{com}}$, kita memfaktorisasi kepadatan bersama menjadi $f(\mathbf{y}_i \mid \mathbf{b}_i) \, f(\mathbf{b}_i)$. Ketika **bersyarat $\mathbf{b}_i$ diketahui** (diperlakukan konstan), sumber korelasi antar siswa di dalam sekolah sudah dikeluarkan dari komponen acak. Sesuai asumsi **independensi bersyarat** pada Subtopik 1.1 (`demidenko-2013`, Bab 2 Bagian 2.2.1, hlm. PDF 75–77), sisa keacakan hanyalah galat individual $\boldsymbol{\epsilon}_i \sim \mathcal{N}_{n_i}(\mathbf{0}, \sigma^2 \mathbf{I}_{n_i})$ yang saling independen, sehingga kovarians bersyaratnya menjadi matriks diagonal sederhana $\sigma^2 \mathbf{I}_{n_i}$.

2. **Perhitungan dugaan naif $\hat{\tau}^2_{0,\text{naif}}$ vs dugaan EM yang benar $\hat{\tau}^2_{0,\text{EM}}$:**
   - **Rumus simbolik umum:**
     $$
     \hat{\tau}^2_{0,\text{naif}} = \frac{1}{M}\sum_{i=1}^{M} \hat{b}_i^2, \qquad
     \hat{\tau}^2_{0,\text{EM}} = \frac{1}{M}\sum_{i=1}^{M} \left[\hat{b}_i^2 + \operatorname{Var}(b_i \mid \mathbf{y}_i)\right]
     $$
   - **Peta simbol:** $M = 2$, $\hat{b}_1 = +10$, $\hat{b}_2 = -10$, $\operatorname{Var}(b_1 \mid \mathbf{y}_1) = 50$, dan $\operatorname{Var}(b_2 \mid \mathbf{y}_2) = 50$.
   - **Substitusi angka:**
     $$
     \hat{\tau}^2_{0,\text{naif}} = \frac{10^2 + (-10)^2}{2} = \frac{100 + 100}{2} = 100
     $$
     $$
     \hat{\tau}^2_{0,\text{EM}} = \frac{(10^2 + 50) + ((-10)^2 + 50)}{2} = \frac{150 + 150}{2} = 150
     $$
   - **Kesimpulan:** Dugaan naif ($100$) terlalu rendah karena mengabaikan ketidakpastian prediksi $\hat{b}_i$ (yang menyusut akibat *shrinkage*). Penambahan $\operatorname{Var}(b_i \mid \mathbf{y}_i) = 50$ pada E-step memulihkan ragam antar sekolah yang hilang menjadi $150$.

<div style="page-break-before: always;"></div>

#### Catatan Tambahan Hasil Diskusi (Subtopik 2.1)

1. **Penurunan $\hat{\sigma}^2_{\text{com}}$ dan $\hat{\tau}^2_{0,\text{com}}$ dari $\ell_{\text{com}}$ Andaikan $\mathbf{b}_i$ Diketahui:**
   Untuk kasus *random intercept* ($q = 1$, $\mathbf{D} = \tau_0^2$), tulis ulang *complete-data log-likelihood* dari Bagian 3 dengan mendefinisikan jumlah kuadrat galat $S_\epsilon = \sum_{i=1}^{M} \|\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i b_i\|^2$ dan jumlah kuadrat *random effects* $S_b = \sum_{i=1}^{M} b_i^2$:
   $$
   \ell_{\text{com}}(\boldsymbol{\beta}, \sigma^2, \tau_0^2; \mathbf{y}, \mathbf{b}) = C - \frac{N}{2}\ln\sigma^2 - \frac{S_\epsilon}{2\sigma^2} - \frac{M}{2}\ln\tau_0^2 - \frac{S_b}{2\tau_0^2}
   $$
   - **Menurunkan $\hat{\sigma}^2_{\text{com}}$:** ambil turunan parsial $\ell_{\text{com}}$ terhadap skalar $\sigma^2$ (suku $C$, $-\frac{M}{2}\ln\tau_0^2$, dan $-\frac{S_b}{2\tau_0^2}$ tidak mengandung $\sigma^2$ sehingga turunannya $0$):
     $$
     \frac{\partial \ell_{\text{com}}}{\partial \sigma^2} = -\frac{N}{2} \cdot \frac{1}{\sigma^2} - \frac{S_\epsilon}{2} \cdot \left(-\frac{1}{(\sigma^2)^2}\right) = -\frac{N}{2\sigma^2} + \frac{S_\epsilon}{2(\sigma^2)^2}
     $$
     - *Sifat turunan logaritma dan pangkat*: $\frac{d(\ln u)}{du} = \frac{1}{u}$ dan $\frac{d(u^{-1})}{du} = -u^{-2}$ dengan $u = \sigma^2$.

     Samakan turunan dengan nol lalu kalikan kedua ruas dengan $2(\sigma^2)^2$ (karena $\sigma^2 > 0$):
     $$
     -\frac{N}{2\sigma^2} + \frac{S_\epsilon}{2(\sigma^2)^2} = 0 \implies \frac{S_\epsilon}{2(\sigma^2)^2} = \frac{N}{2\sigma^2} \implies S_\epsilon = N \sigma^2 \implies \hat{\sigma}^2_{\text{com}} = \frac{S_\epsilon}{N} = \frac{1}{N}\sum_{i=1}^{M} \|\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta} - \mathbf{Z}_i b_i\|^2
     $$
   - **Menurunkan $\hat{\tau}^2_{0,\text{com}}$:** ambil turunan parsial $\ell_{\text{com}}$ terhadap skalar $\tau_0^2$ (suku yang hanya mengandung $\sigma^2$ turunannya $0$):
     $$
     \frac{\partial \ell_{\text{com}}}{\partial \tau_0^2} = -\frac{M}{2} \cdot \frac{1}{\tau_0^2} - \frac{S_b}{2} \cdot \left(-\frac{1}{(\tau_0^2)^2}\right) = -\frac{M}{2\tau_0^2} + \frac{S_b}{2(\tau_0^2)^2}
     $$
     - *Sifat turunan logaritma dan pangkat*: $\frac{d(\ln u)}{du} = \frac{1}{u}$ dan $\frac{d(u^{-1})}{du} = -u^{-2}$ dengan $u = \tau_0^2$.

     Samakan turunan dengan nol lalu kalikan kedua ruas dengan $2(\tau_0^2)^2$:
     $$
     -\frac{M}{2\tau_0^2} + \frac{S_b}{2(\tau_0^2)^2} = 0 \implies \frac{S_b}{2(\tau_0^2)^2} = \frac{M}{2\tau_0^2} \implies S_b = M \tau_0^2 \implies \hat{\tau}^2_{0,\text{com}} = \frac{S_b}{M} = \frac{1}{M}\sum_{i=1}^{M} b_i^2
     $$
   - **Perumuman ke matriks $\mathbf{D} \in \mathbb{R}^{q \times q}$:** untuk $q \ge 1$, bagian kedua $\ell_{\text{com}}$ ditulis $-\frac{M}{2}\ln|\mathbf{D}| - \frac{1}{2}\operatorname{tr}\left(\mathbf{D}^{-1}\sum_{i=1}^{M}\mathbf{b}_i\mathbf{b}_i^\top\right)$ memakai sifat $\mathbf{b}_i^\top \mathbf{D}^{-1}\mathbf{b}_i = \operatorname{tr}(\mathbf{D}^{-1}\mathbf{b}_i\mathbf{b}_i^\top)$. Menggunakan turunan matriks $\frac{\partial \ln|\mathbf{D}|}{\partial \mathbf{D}^{-1}} = -\mathbf{D}$ dan $\frac{\partial \operatorname{tr}(\mathbf{D}^{-1}\mathbf{A})}{\partial \mathbf{D}^{-1}} = \mathbf{A}$, menyamakan $\frac{\partial \ell_{\text{com}}}{\partial \mathbf{D}^{-1}} = \mathbf{0}$ menghasilkan $\frac{M}{2}\mathbf{D} - \frac{1}{2}\sum_{i=1}^{M}\mathbf{b}_i\mathbf{b}_i^\top = \mathbf{0}$, sehingga diperoleh $\hat{\mathbf{D}}_{\text{com}} = \frac{1}{M}\sum_{i=1}^{M}\mathbf{b}_i\mathbf{b}_i^\top$.
