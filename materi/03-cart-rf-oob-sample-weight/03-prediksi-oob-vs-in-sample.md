# Modul 3.3: Prediksi Out-of-Bag vs In-Sample

## Probabilitas Bootstrap, Dekomposisi Residual, dan Implikasinya pada MERF

**Sumber utama:** `breiman-2001` (*Random Forests*, Machine Learning 45(1), 5–32), Bagian 3.1, hlm. PDF 7 (hlm. artikel 11), didampingi `hastie-2009` (*The Elements of Statistical Learning*, ed. ke-2), Bab 15 Bagian 15.3.1, hlm. PDF 611 sampai 612 (hlm. buku 592 sampai 593), serta konteks MERF dari `hajjem-2014`, Bagian 2 sampai 3, hlm. PDF 4 (hlm. artikel 1315).

---

### 1. Definisi Formal *Out-of-Bag* (OOB) dan Struktur Matriks Keanggotaan

Pada *random forest*, setiap pohon ke-$b$ ($b = 1, \dots, B$) dilatih pada sampel *bootstrap* $\mathcal{T}_b$ berukuran $N$ yang ditarik secara acak **dengan pengembalian** dari data latih $\mathcal{D} = \{(\mathbf{x}_1, y_1), \dots, (\mathbf{x}_N, y_N)\}$. Karena penarikan dilakukan dengan pengembalian, beberapa amatan muncul lebih dari sekali di dalam $\mathcal{T}_b$ (disebut amatan ***in-bag***), sedangkan sebagian amatan lain **tidak terpilih sama sekali** di dalam $\mathcal{T}_b$ (disebut amatan ***out-of-bag*** atau **OOB**) (`breiman-2001`, Bagian 3.1, hlm. PDF 7, dan `hastie-2009`, Bab 15 Bagian 15.3.1, hlm. PDF 611 sampai 612).

Untuk memformalkan mekanisme ini, definisikan **matriks indikator keanggotaan *bootstrap*** $\mathbf{A} \in \{0, 1\}^{N \times B}$ dan **matriks prediksi seluruh pohon** $\mathbf{T} \in \mathbb{R}^{N \times B}$:

$$
A_{ib} = \begin{cases}
1, & \text{jika amatan ke-}i \text{ masuk ke sampel } \mathcal{T}_b \text{ (\emph{in-bag})} \\
0, & \text{jika amatan ke-}i \text{ tidak masuk ke sampel } \mathcal{T}_b \text{ (\emph{out-of-bag})}
\end{cases}
$$

$$
T_{ib} = T_b(\mathbf{x}_i) \in \mathbb{R}
$$

dengan arti simbol dan dimensi:
- $\mathbf{A} \in \{0, 1\}^{N \times B}$: matriks biner keanggotaan *bootstrap* (baris = amatan $i = 1, \dots, N$, kolom = pohon $b = 1, \dots, B$).
- $\mathbf{T} \in \mathbb{R}^{N \times B}$: matriks nilai prediksi pohon ke-$b$ untuk amatan ke-$i$.
- $\mathcal{O}_i = \{b \in \{1, \dots, B\} \mid A_{ib} = 0\}$: himpunan indeks pohon yang **tidak menggunakan** amatan ke-$i$ saat pelatihan.
- $B_i^{\text{OOB}} = \lvert \mathcal{O}_i \rvert = \sum_{b=1}^{B} (1 - A_{ib})$: banyaknya pohon OOB untuk amatan ke-$i$, dan $B_i^{\text{in}} = \sum_{b=1}^{B} A_{ib} = B - B_i^{\text{OOB}}$ banyaknya pohon *in-bag*.

**Definisi prediksi *out-of-bag* (OOB)** (`hastie-2009`, Bab 15 Bagian 15.3.1, hlm. PDF 612, dan `breiman-2001`, Bagian 3.1, hlm. PDF 7): untuk setiap amatan ke-$i$ (dengan $B_i^{\text{OOB}} \ge 1$), prediksi OOB dibentuk dengan **merata-ratakan hanya pohon-pohon yang sampel *bootstrap*-nya tidak memuat amatan ke-$i$**:

$$
\hat{f}_{\text{OOB}}(\mathbf{x}_i) = \frac{1}{B_i^{\text{OOB}}} \sum_{b \in \mathcal{O}_i} T_b(\mathbf{x}_i) = \frac{\sum_{b=1}^{B} (1 - A_{ib}) \, T_{ib}}{\sum_{b=1}^{B} (1 - A_{ib})}
$$

Sebaliknya, **prediksi *in-sample*** menggunakan seluruh $B$ pohon (termasuk pohon yang sudah melihat amatan ke-$i$ saat pelatihan):

$$
\hat{f}_{\text{in}}(\mathbf{x}_i) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x}_i)
$$

Dari prediksi OOB, diperoleh **galat kuadrat tengah OOB (*OOB MSE*)** sebagai penduga galat generalisasi tanpa perlu memisahkan data uji (*test set*) tersendiri:

$$
\text{MSE}_{\text{OOB}} = \frac{1}{N} \sum_{i=1}^{N} \left(y_i - \hat{f}_{\text{OOB}}(\mathbf{x}_i)\right)^2
$$

#### Ilustrasi Eksplisit Matriks Keanggotaan $\mathbf{A}$ dan Matriks Prediksi $\mathbf{T}$

Untuk dataset mini berisi $N = 4$ siswa dan $B = 5$ pohon, struktur matriks $\mathbf{A} \in \{0, 1\}^{4 \times 5}$ dan $\mathbf{T} \in \mathbb{R}^{4 \times 5}$ tampak sebagai berikut:

$$
\mathbf{A} = \begin{bmatrix}
1 & \mathbf{0} & 1 & \mathbf{0} & 1 \\
\mathbf{0} & 1 & 1 & 1 & \mathbf{0} \\
1 & 1 & \mathbf{0} & 1 & \mathbf{0} \\
\mathbf{0} & 1 & \mathbf{0} & 1 & 1
\end{bmatrix}_{4 \times 5},
\qquad
\mathbf{T} = \begin{bmatrix}
422 & \mathbf{440} & 418 & \mathbf{436} & 420 \\
\mathbf{440} & 462 & 458 & 460 & \mathbf{444} \\
502 & 498 & \mathbf{520} & 500 & \mathbf{516} \\
\mathbf{524} & 540 & \mathbf{520} & 538 & 542
\end{bmatrix}_{4 \times 5}
$$

Entri yang dicetak tebal pada $\mathbf{T}$ adalah entri dengan $A_{ib} = 0$ (pohon OOB). Untuk menghitung $\hat{f}_{\text{OOB}}(\mathbf{x}_1)$, kita hanya mengambil entri tebal pada baris pertama ($T_{12} = 440$ dan $T_{14} = 436$), sedangkan $\hat{f}_{\text{in}}(\mathbf{x}_1)$ mengambil rata-rata kelima angka pada baris pertama.

---

### 2. Penurunan Matematis Probabilitas OOB dan Bias Residual *In-Sample*

#### 2.1. Bukti Mengapa Sekitar Sepertiga ($36{,}8\%$) Amatan Menjadi OOB

`breiman-2001` (Bagian 3.1, hlm. PDF 7) menyatakan bahwa pada setiap sampel *bootstrap*, sekitar sepertiga amatan tertinggal di luar sampel. Berikut penurunan matematis langkah demi langkahnya:

1. Data latih berukuran $N$. Pada **satu kali tarikan** acak seragam (*uniform*) dari $N$ amatan, peluang amatan ke-$i$ terpilih adalah $\frac{1}{N}$, sehingga peluang amatan ke-$i$ **tidak terpilih** pada satu tarikan adalah:
   $$
   P(\text{amatan } i \text{ tidak terpilih pada tarikan ke-}t) = 1 - \frac{1}{N}
   $$
2. Karena sampel *bootstrap* $\mathcal{T}_b$ terdiri atas $N$ tarikan yang **saling independen** dengan pengembalian, gunakan sifat perkalian peluang kejadian independen $P(E_1 \cap \dots \cap E_N) = \prod_{t=1}^{N} P(E_t)$:
   $$
   P(A_{ib} = 0) = P(i \notin \mathcal{T}_b) = \prod_{t=1}^{N} \left(1 - \frac{1}{N}\right) = \left(1 - \frac{1}{N}\right)^N
   $$
3. Untuk ukuran sampel besar ($N \to \infty$), gunakan limit fundamental bilangan Euler $\lim_{N \to \infty}\left(1 + \frac{a}{N}\right)^N = e^a$ dengan $a = -1$:
   $$
   \lim_{N \to \infty} P(A_{ib} = 0) = \lim_{N \to \infty} \left(1 - \frac{1}{N}\right)^N = e^{-1} \approx 0{,}3679
   $$
4. Peluang amatan ke-$i$ masuk *in-bag* (terpilih minimal satu kali) adalah komplemennya:
   $$
   \lim_{N \to \infty} P(A_{ib} = 1) = 1 - e^{-1} \approx 0{,}6321
   $$

Nilai eksak $\left(1 - \frac{1}{N}\right)^N$ konvergen sangat cepat: untuk $N = 10$ nilainya $0{,}3487$, untuk $N = 100$ nilainya $0{,}3660$, dan untuk $N = 1.000$ nilainya $0{,}3677$. Akibatnya, dalam hutan berisi $B$ pohon:
- Rata-rata banyaknya pohon OOB untuk setiap amatan adalah $\mathbb{E}[B_i^{\text{OOB}}] \approx 0{,}3679\,B$ (sekitar $B/3$ pohon).
- `breiman-2001` (Bagian 3.1, hlm. PDF 7) memberi **peringatan penting**: karena prediksi OOB hanya menggabungkan sekitar $B/3$ pohon, jika $B$ masih kecil maka galat OOB cenderung sedikit lebih besar (*overestimate*) daripada galat hutan penuh berisi $B$ pohon. Oleh karena itu, jumlah pohon $B$ perlu dipilih cukup besar hingga galat OOB stabil (misalnya `hajjem-2014`, hlm. PDF 4, memakai $B = 300$ pohon agar setiap amatan diprediksi oleh sekitar $100$ pohon OOB).

#### 2.2. Dekomposisi Residual *In-Sample* dan Bukti *Overfitting* Semu

Hubungan antara prediksi *in-sample* dan prediksi OOB dapat dinyatakan secara eksak sebagai rata-rata berbobot konveks dari prediksi pohon *in-bag* dan pohon OOB:

$$
\begin{aligned}
\hat{f}_{\text{in}}(\mathbf{x}_i)
&= \frac{1}{B} \left( \sum_{b:\, A_{ib}=1} T_b(\mathbf{x}_i) + \sum_{b:\, A_{ib}=0} T_b(\mathbf{x}_i) \right) && \text{(partisi indeks } \{1,\dots,B\} \text{ menjadi \emph{in-bag} dan OOB)} \\
&= \frac{B_i^{\text{in}}}{B} \left(\frac{1}{B_i^{\text{in}}}\sum_{b:\, A_{ib}=1} T_b(\mathbf{x}_i)\right) + \frac{B_i^{\text{OOB}}}{B} \left(\frac{1}{B_i^{\text{OOB}}}\sum_{b:\, A_{ib}=0} T_b(\mathbf{x}_i)\right) \\
&= \frac{B_i^{\text{in}}}{B} \hat{f}_{\text{in-bag}}(\mathbf{x}_i) + \frac{B_i^{\text{OOB}}}{B} \hat{f}_{\text{OOB}}(\mathbf{x}_i)
\end{aligned}
$$

Sekarang hitung residual *in-sample* $e_i^{\text{in}} = y_i - \hat{f}_{\text{in}}(\mathbf{x}_i)$ menggunakan fakta $\frac{B_i^{\text{in}}}{B} + \frac{B_i^{\text{OOB}}}{B} = 1$:

$$
\begin{aligned}
e_i^{\text{in}}
&= \left(\frac{B_i^{\text{in}}}{B} + \frac{B_i^{\text{OOB}}}{B}\right) y_i - \frac{B_i^{\text{in}}}{B}\hat{f}_{\text{in-bag}}(\mathbf{x}_i) - \frac{B_i^{\text{OOB}}}{B}\hat{f}_{\text{OOB}}(\mathbf{x}_i) \\
&= \frac{B_i^{\text{in}}}{B} \underbrace{\left(y_i - \hat{f}_{\text{in-bag}}(\mathbf{x}_i)\right)}_{e_i^{\text{in-bag}}} + \frac{B_i^{\text{OOB}}}{B} \underbrace{\left(y_i - \hat{f}_{\text{OOB}}(\mathbf{x}_i)\right)}_{e_i^{\text{OOB}}}
\end{aligned}
$$

Perhatikan konsekuensi ekstremnya pada *random forest* yang pohon-pohonnya tumbuh dalam tanpa *pruning* ($n_{\min}$ kecil):
- Untuk pohon *in-bag*, amatan ke-$i$ ikut menentukan *split* dan rata-rata *leaf node*, sehingga $\hat{f}_{\text{in-bag}}(\mathbf{x}_i) \approx y_i$ dan residualnya mendekati nol ($e_i^{\text{in-bag}} \approx 0$).
- Akibatnya, $e_i^{\text{in}} \approx \frac{B_i^{\text{OOB}}}{B} e_i^{\text{OOB}} \approx e^{-1} e_i^{\text{OOB}} \approx 0{,}368\, e_i^{\text{OOB}}$.
- Saat dikuadratkan untuk menghitung MSE atau menduga ragam galat $\hat{\sigma}^2$:
  $$
  \left(e_i^{\text{in}}\right)^2 \approx \left(e^{-1}\right)^2 \left(e_i^{\text{OOB}}\right)^2 = e^{-2} \left(e_i^{\text{OOB}}\right)^2 \approx 0{,}135 \, \left(e_i^{\text{OOB}}\right)^2
  $$

Artinya, jika pohon tumbuh penuh hingga menghafal amatan *in-bag*, **lebih dari $86\%$ ragam residual menghilang secara semu** pada prediksi *in-sample*! Sebaliknya, pada prediksi OOB, tidak ada satu pun pohon yang pernah melihat amatan ke-$i$ saat pelatihan, sehingga $\text{MSE}_{\text{OOB}}$ memberikan estimasi galat generalisasi yang hampir identik dengan *$N$-fold cross-validation* (`hastie-2009`, hlm. PDF 612) dan bebas bias optimisme *in-sample* (`breiman-2001`, hlm. PDF 7).

---

### 3. Contoh Numerik Mini: Perbandingan OOB vs *In-Sample*

Gunakan dataset mini $N = 4$ siswa dengan skor respon $\mathbf{y} = (420, 460, 500, 540)^\top$, matriks keanggotaan $\mathbf{A}_{4 \times 5}$, dan matriks prediksi $\mathbf{T}_{4 \times 5}$ dari Bagian 1.

#### Langkah 1: Hitung Prediksi OOB dan *In-Sample* untuk Siswa 1 ($y_1 = 420$)

Rumus simbolik:

$$
\hat{f}_{\text{OOB}}(\mathbf{x}_1) = \frac{1}{B_1^{\text{OOB}}}\sum_{b \in \mathcal{O}_1} T_{1b},
\qquad
\hat{f}_{\text{in}}(\mathbf{x}_1) = \frac{1}{B}\sum_{b=1}^{B} T_{1b}
$$

Pemetaan simbol dari baris pertama $\mathbf{A}$ dan $\mathbf{T}$:
- $B = 5$, $\mathbf{T}_{1\cdot} = (422, 440, 418, 436, 420)$.
- Indeks *in-bag* ($A_{1b} = 1$): $\{1, 3, 5\}$ ($B_1^{\text{in}} = 3$, prediksi $422, 418, 420$).
- Indeks OOB ($A_{1b} = 0$): $\mathcal{O}_1 = \{2, 4\}$ ($B_1^{\text{OOB}} = 2$, prediksi $440, 436$).

Substitusi angka:

$$
\hat{f}_{\text{OOB}}(\mathbf{x}_1) = \frac{440 + 436}{2} = \frac{876}{2} = 438{,}0
\implies e_1^{\text{OOB}} = 420 - 438{,}0 = -18{,}0
$$

$$
\hat{f}_{\text{in}}(\mathbf{x}_1) = \frac{422 + 440 + 418 + 436 + 420}{5} = \frac{2.136}{5} = 427{,}2
\implies e_1^{\text{in}} = 420 - 427{,}2 = -7{,}2
$$

Verifikasi dengan rumus dekomposisi $e_1^{\text{in}} = \frac{B_1^{\text{in}}}{B} e_1^{\text{in-bag}} + \frac{B_1^{\text{OOB}}}{B} e_1^{\text{OOB}}$:
- $\hat{f}_{\text{in-bag}}(\mathbf{x}_1) = \frac{422 + 418 + 420}{3} = 420{,}0 \implies e_1^{\text{in-bag}} = 420 - 420{,}0 = 0$.
- $e_1^{\text{in}} = \frac{3}{5}(0) + \frac{2}{5}(-18{,}0) = -7{,}2$ (cocok persis).

#### Langkah 2: Rekapitulasi Seluruh $N = 4$ Siswa dan Perbandingan MSE

Dengan perhitungan yang sama pada baris 2 sampai 4 matriks $\mathbf{A}$ dan $\mathbf{T}$:

| Siswa ($i$) | $y_i$ | $\hat{f}_{\text{in-bag}}(\mathbf{x}_i)$ | $\hat{f}_{\text{OOB}}(\mathbf{x}_i)$ | $e_i^{\text{OOB}}$ | $\hat{f}_{\text{in}}(\mathbf{x}_i)$ | $e_i^{\text{in}}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $1$ | $420$ | $420{,}0$ | $438{,}0$ | $-18{,}0$ | $427{,}2$ | $-7{,}2$ |
| $2$ | $460$ | $460{,}0$ | $442{,}0$ | $+18{,}0$ | $452{,}8$ | $+7{,}2$ |
| $3$ | $500$ | $500{,}0$ | $518{,}0$ | $-18{,}0$ | $507{,}2$ | $-7{,}2$ |
| $4$ | $540$ | $540{,}0$ | $522{,}0$ | $+18{,}0$ | $532{,}8$ | $+7{,}2$ |

Substitusi ke rumus simbolik $\text{MSE} = \frac{1}{N}\sum_{i=1}^{N} e_i^2$ dengan $N = 4$:

$$
\text{MSE}_{\text{OOB}} = \frac{(-18{,}0)^2 + (18{,}0)^2 + (-18{,}0)^2 + (18{,}0)^2}{4} = \frac{1.296}{4} = 324{,}00 \quad (\text{RMSE}_{\text{OOB}} = 18{,}00)
$$

$$
\text{MSE}_{\text{in}} = \frac{(-7{,}2)^2 + (7{,}2)^2 + (-7{,}2)^2 + (7{,}2)^2}{4} = \frac{207{,}36}{4} = 51{,}84 \quad (\text{RMSE}_{\text{in}} = 7{,}20)
$$

Rasio $\frac{\text{MSE}_{\text{in}}}{\text{MSE}_{\text{OOB}}} = \frac{51{,}84}{324{,}00} = 0{,}16 = \left(\frac{2}{5}\right)^2$. Nilai $\text{MSE}_{\text{in}}$ tampak $84\%$ lebih kecil dari galat sebenarnya hanya karena $3$ dari $5$ pohon sudah melihat data latihnya.

---

### 4. Koneksi ke Skripsi (MERF `hajjem-2014` vs `manifoldai/merf`)

1. **Alasan `hajjem-2014` mewajibkan prediksi OOB di dalam loop EM:** pada Langkah 1 algoritma MERF (`hajjem-2014`, Bagian 2, hlm. PDF 4), *random forest* dipasang pada respon terkoreksi $y_{ij}^* = y_{ij} - \mathbf{z}_{ij}^\top \hat{\mathbf{b}}_i$, lalu prediksinya $\hat{f}(\mathbf{X}_i)_{(r)}$ dipakai untuk menghitung:
   - BLUP *random effects* $\hat{\mathbf{b}}_{i(r)} = \hat{\mathbf{D}}_{(r-1)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\!\left(\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}\right)$,
   - Residual $\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)} - \mathbf{Z}_i\hat{\mathbf{b}}_{i(r)}$,
   - Pembaruan komponen ragam $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ serta kriteria GLL.
   `hajjem-2014` (hlm. PDF 4) secara tegas menggunakan **prediksi OOB** *"to minimize overfitting"*. Jika prediksi *in-sample* yang dipakai, residual $\mathbf{y}_i - \hat{f}_{\text{in}}(\mathbf{X}_i)$ menyusut drastis secara semu (seperti rasio $0{,}16$ di atas), sehingga dugaan $\hat{\sigma}^2$ menjadi terlalu rendah dan estimasi $\hat{\mathbf{b}}_i$ serta $\hat{\mathbf{D}}$ ikut terdistorsi.
2. **Jembatan langsung ke Modul 4 Subtopik 4.4:** implementasi pustaka Python `manifoldai/merf` dikenal berbeda dari artikel asli `hajjem-2014` karena memakai prediksi *in-sample* (`rf.predict(X)`) alih-alih OOB (`rf.oob_prediction_`). Pemahaman dekomposisi residual pada subtopik ini menjadi kunci untuk membedah konsekuensi perbedaan tersebut pada Modul 4.
3. **Catatan untuk amatan baru (*test set*):** mekanisme OOB hanya berlaku saat mengevaluasi amatan di dalam **data latih** (dan di dalam iterasi EM MERF). Saat memprediksi **siswa baru di data uji** yang belum pernah dilihat oleh satu pun pohon, seluruh $B$ pohon otomatis bersifat "luar sampel", sehingga prediksi tetap memakai rata-rata seluruh $B$ pohon $\hat{f}_{\text{rf}}^{B}(\mathbf{x}_{\text{baru}})$.

---

## Latihan Pemahaman (Subtopik 3.3)

1. **Hitung mini (peluang OOB dan dekomposisi residual):**
   - Suatu dataset latih berukuran $N = 5$ siswa. Hitung peluang eksak $P(A_{ib} = 0) = \left(1 - \frac{1}{N}\right)^N$ bahwa siswa ke-$1$ tidak terpilih sama sekali dalam satu sampel *bootstrap*, lalu bandingkan dengan batas asimtotiknya $e^{-1} \approx 0{,}3679$.
   - Pada sebuah *random forest* dengan $B = 300$ pohon, seorang siswa tercatat *in-bag* pada $190$ pohon dengan rata-rata prediksi $\hat{f}_{\text{in-bag}} = 500$ (padahal skor aslinya $y_i = 500$, sehingga $e_i^{\text{in-bag}} = 0$) dan OOB pada $110$ pohon dengan rata-rata prediksi $\hat{f}_{\text{OOB}} = 470$. Hitung residual OOB ($e_i^{\text{OOB}}$), residual *in-sample* ($e_i^{\text{in}}$), serta rasio kuadratnya $\left(e_i^{\text{in}}\right)^2 / \left(e_i^{\text{OOB}}\right)^2$.
2. **Konseptual:**
   Mengapa pada MERF (`hajjem-2014`, hlm. PDF 4) kita menggunakan **prediksi OOB** untuk $\hat{f}(\mathbf{X}_i)$ selama iterasi EM pada data latih, tetapi tetap menggunakan **rata-rata seluruh $B$ pohon** saat memprediksi siswa baru pada data uji?

#### Pembahasan Latihan (Subtopik 3.3)

1. **Hitung mini (peluang OOB dan dekomposisi residual):**
   - **Peluang eksak OOB untuk $N = 5$:**
     Rumus simbolik: $P(A_{ib} = 0) = \left(1 - \frac{1}{N}\right)^N$.
     Pemetaan simbol: $N = 5$.
     Substitusi angka:
     $$
     P(A_{ib} = 0) = \left(1 - \frac{1}{5}\right)^5 = (0{,}8)^5 = 0{,}32768
     $$
     Nilai ini sedikit lebih kecil daripada batas asimtotiknya $e^{-1} \approx 0{,}3679$ (selisih sekitar $0{,}0402$). Semakin besar $N$, nilai $\left(1 - \frac{1}{N}\right)^N$ semakin mendekati $0{,}3679$ dari bawah.

   - **Residual OOB vs *in-sample* ($B = 300$):**
     Rumus simbolik:
     $$
     e_i^{\text{OOB}} = y_i - \hat{f}_{\text{OOB}}(\mathbf{x}_i), \qquad
     e_i^{\text{in}} = \frac{B_i^{\text{in}}}{B} e_i^{\text{in-bag}} + \frac{B_i^{\text{OOB}}}{B} e_i^{\text{OOB}}
     $$
     Pemetaan simbol: $B = 300$, $B_i^{\text{in}} = 190$, $B_i^{\text{OOB}} = 110$, $y_i = 500$, $\hat{f}_{\text{in-bag}} = 500$ ($e_i^{\text{in-bag}} = 0$), dan $\hat{f}_{\text{OOB}} = 470$.
     Substitusi angka:
     $$
     e_i^{\text{OOB}} = 500 - 470 = +30
     $$
     $$
     e_i^{\text{in}} = \frac{190}{300}(0) + \frac{110}{300}(30) = \frac{11}{30} \times 30 = +11
     $$
     (Verifikasi langsung: $\hat{f}_{\text{in}} = \frac{190(500) + 110(470)}{300} = \frac{146.700}{300} = 489$, sehingga $e_i^{\text{in}} = 500 - 489 = +11$.)
     Rasio kuadrat residualnya adalah:
     $$
     \frac{\left(e_i^{\text{in}}\right)^2}{\left(e_i^{\text{OOB}}\right)^2} = \frac{11^2}{30^2} = \frac{121}{900} \approx 0{,}1344
     $$
     Angka ini hampir persis sama dengan batas asimtotik $e^{-2} \approx 0{,}1353$: lebih dari $86\%$ besaran kuadrat residual hilang secara semu pada prediksi *in-sample*.

2. **Konseptual (OOB saat pelatihan MERF vs seluruh $B$ pohon pada data uji):**
   - Selama iterasi EM pada **data latih**, setiap siswa ke-$i$ berada di dalam sampel pelatihan sehingga sekitar $63{,}2\%$ pohon sudah melihatnya. Jika prediksi *in-sample* dipakai, residual $\mathbf{y}_i - \hat{f}(\mathbf{X}_i)$ menyusut secara semu dan mendistorsi dugaan $\hat{\mathbf{b}}_i$, $\hat{\sigma}^2$, serta $\hat{\mathbf{D}}$. Prediksi OOB mencegah *overfitting* tersebut karena hanya memakai pohon yang tidak pernah melihat siswa ke-$i$ (`hajjem-2014`, hlm. PDF 4).
   - Sebaliknya, pada **data uji** (siswa baru), tidak ada satu pun dari $B$ pohon yang pernah melihat amatan tersebut saat pelatihan. Seluruh $B$ pohon otomatis bersifat *out-of-sample*, sehingga merata-ratakan seluruh $B$ pohon memberikan ragam prediksi paling kecil tanpa risiko bias *in-sample*.

<div style="page-break-before: always;"></div>

#### Catatan Tambahan Hasil Diskusi (Subtopik 3.3)

1. **Relevansi OOB pada data baru / *test set*:** Untuk memprediksi amatan di *test set* atau data baru (*unseen data*), mekanisme OOB memang tidak dipakai karena seluruh $B$ pohon belum pernah melihat amatan tersebut saat pelatihan, sehingga prediksi selalu menggunakan rata-rata penuh seluruh $B$ pohon.
2. **Mengapa OOB tetap vital meskipun sudah ada *train-test split*:** Meskipun data sudah dipisah menjadi *train* dan *test*, *test set* harus dikunci sampai evaluasi akhir agar bebas *data leakage*. Di dalam fase *training* itu sendiri, OOB menjalankan tiga peran penting: (a) menyediakan prediksi *out-of-sample* bagi data *train* di dalam loop EM MERF agar estimasi BLUP $\hat{\mathbf{b}}_i$ dan komponen ragam $(\hat{\sigma}^2, \hat{\mathbf{D}})$ tidak terdistorsi oleh *overfitting* *in-sample* (`hajjem-2014`, hlm. PDF 4), (b) menjadi ukuran galat generalisasi gratis untuk *tuning* $m_{\text{try}}$, $n_{\min}$, dan pemantauan konvergensi jumlah pohon $B$ tanpa *cross-validation* berulang (`hastie-2009`, hlm. PDF 612), serta (c) menjadi basis evaluasi *permutation variable importance* (`breiman-2001`, hlm. PDF 7 dan 19).
