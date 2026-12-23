# Modul 3.1: Pemisahan Rekursif CART Regresi

## Kriteria Penurunan SSE/MSE, Pemangkasan, dan Ketidakstabilan Pohon Tunggal

**Sumber utama:** `hastie-2009` (*The Elements of Statistical Learning*, ed. ke-2), Bab 9 Bagian 9.2.1 sampai 9.2.4, hlm. PDF 324 sampai 331 (hlm. buku 305 sampai 312).  
**Catatan sumber hulu:** Buku asli CART oleh Breiman, Friedman, Olshen, & Stone (1984) tidak tersedia di `ref/`. Sesuai kesepakatan pada awal Modul 3, pembahasan matematis CART regresi mengacu langsung pada `hastie-2009` yang sudah terverifikasi.

---

### 1. Definisi Formal dan Struktur Matriks Data CART Regresi

Pada pemodelan *linear mixed models* (Modul 1 dan 2), hubungan antara variabel prediktor dan variabel respon diasumsikan linear melalui suku $\mathbf{X}_i \boldsymbol{\beta}$. Pendekatan berbasis pohon (*tree-based methods*), khususnya *Classification and Regression Trees* (CART), melepaskan asumsi linearitas tersebut dengan cara **mempartisi ruang fitur (*feature space*) menjadi sekumpulan wilayah berbentuk persegi panjang (*rectangles*) yang saling lepas**, lalu memasang model sederhana berupa konstanta di dalam masing-masing wilayah (`hastie-2009`, Bab 9 Bagian 9.2.1, hlm. PDF 324).

Misalkan kita memiliki dataset berisi $N$ pengamatan dengan $p$ variabel prediktor dan satu variabel respon kontinu (`hastie-2009`, Bab 9 Bagian 9.2.2, hlm. PDF 326):

$$
\mathcal{D} = \{(\mathbf{x}_1, y_1), (\mathbf{x}_2, y_2), \dots, (\mathbf{x}_N, y_N)\}
$$

dengan arti simbol dan dimensi:
- $\mathbf{x}_i = (x_{i1}, x_{i2}, \dots, x_{ip})^\top \in \mathbb{R}^{p \times 1}$: vektor variabel prediktor untuk pengamatan ke-$i$ ($i = 1, \dots, N$).
- $y_i \in \mathbb{R}$: nilai variabel respon kontinu untuk pengamatan ke-$i$.
- $\mathbf{X} \in \mathbb{R}^{N \times p}$: matriks prediktor yang baris ke-$i$-nya adalah $\mathbf{x}_i^\top$.
- $\mathbf{y} \in \mathbb{R}^{N \times 1}$: vektor kolom respon seluruh pengamatan.

Apabila ruang fitur $\mathbb{R}^p$ dipartisi menjadi $M$ wilayah saling lepas $R_1, R_2, \dots, R_M$ (yang masing-masing bersesuaian dengan satu **simpul terminal** atau **daun** pohon), maka fungsi regresi pohon didefinisikan sebagai fungsi konstanta per wilayah (`hastie-2009`, Bab 9 Bagian 9.2.2, Persamaan 9.10, hlm. PDF 326):

$$
f(\mathbf{x}) = \sum_{m=1}^{M} c_m \, I(\mathbf{x} \in R_m)
$$

dengan:
- $M \in \mathbb{N}$: banyaknya wilayah partisi (banyaknya simpul terminal atau daun pohon, juga ditulis $|T|$).
- $R_m \subset \mathbb{R}^p$: wilayah ke-$m$ pada ruang fitur ($m = 1, \dots, M$), memenuhi $R_m \cap R_{m'} = \emptyset$ untuk $m \neq m'$ dan $\bigcup_{m=1}^{M} R_m = \mathbb{R}^p$.
- $c_m \in \mathbb{R}$: nilai konstanta prediksi pada wilayah $R_m$.
- $I(\mathbf{x} \in R_m) \in \{0, 1\}$: fungsi indikator yang bernilai $1$ jika $\mathbf{x} \in R_m$ dan $0$ jika tidak.

#### Ilustrasi Eksplisit Matriks Data dan Matriks Indikator Partisi

Bayangkan dataset mini berisi $N = 6$ siswa dengan $p = 2$ variabel prediktor, yaitu $X_1$ (indeks status sosial ekonomi / ESCS) dan $X_2$ (jam belajar sains per minggu), serta respon $y$ (skor literasi sains):

$$
\mathbf{X} = \begin{bmatrix}
-1{,}0 & 2 \\
-0{,}5 & 3 \\
0{,}0 & 6 \\
0{,}5 & 4 \\
1{,}0 & 7 \\
1{,}5 & 8
\end{bmatrix}_{6 \times 2},
\qquad
\mathbf{y} = \begin{bmatrix}
410 \\
430 \\
450 \\
510 \\
530 \\
550
\end{bmatrix}_{6 \times 1}
$$

Jika sebuah pohon mempartisi ruang fitur menjadi $M = 2$ wilayah dengan aturan $R_1 = \{\mathbf{x} \mid X_1 \le 0{,}25\}$ dan $R_2 = \{\mathbf{x} \mid X_1 > 0{,}25\}$, maka keanggotaan setiap siswa dapat dinyatakan dalam matriks indikator $\mathbf{M} \in \{0, 1\}^{6 \times 2}$ dan vektor konstanta daun $\mathbf{c} \in \mathbb{R}^{2 \times 1}$:

$$
\mathbf{M} = \begin{bmatrix}
1 & 0 \\
1 & 0 \\
1 & 0 \\
0 & 1 \\
0 & 1 \\
0 & 1
\end{bmatrix}_{6 \times 2},
\qquad
\mathbf{c} = \begin{bmatrix}
c_1 \\
c_2
\end{bmatrix}_{2 \times 1},
\qquad
\hat{\mathbf{f}} = \mathbf{M}\mathbf{c} = \begin{bmatrix}
c_1 \\
c_1 \\
c_1 \\
c_2 \\
c_2 \\
c_2
\end{bmatrix}_{6 \times 1}
$$

Perhatikan bahwa kolom-kolom matriks $\mathbf{M}$ **saling ortogonal** ($\mathbf{m}_1^\top \mathbf{m}_2 = 0$) karena setiap siswa hanya dapat masuk tepat ke satu daun. Sifat ortogonalitas inilah yang membuat estimasi konstanta $c_m$ pada setiap daun terpisah satu sama lain dan sangat cepat dihitung.

---

### 2. Penurunan Matematis Pemisahan Rekursif Biner (*Recursive Binary Splitting*)

#### 2.1. Bukti Konstanta Optimal Daun $\hat{c}_m$

Pada CART regresi, kriteria kesesuaian model adalah meminimalkan jumlah kuadrat residual (*sum of squared errors*, SSE) (`hastie-2009`, Bab 9 Bagian 9.2.2, hlm. PDF 326):

$$
S(c_1, \dots, c_M) = \sum_{i=1}^{N} \left(y_i - f(\mathbf{x}_i)\right)^2 = \sum_{m=1}^{M} \sum_{\mathbf{x}_i \in R_m} (y_i - c_m)^2
$$

Karena wilayah $R_1, \dots, R_M$ saling lepas, minimisasi terhadap $c_m$ dapat dilakukan secara terpisah untuk setiap wilayah $R_m$ dengan jumlah pengamatan $N_m = \#\{\mathbf{x}_i \in R_m\} \ge 1$. Definisikan fungsi objektif pada wilayah $R_m$:

$$
S_m(c_m) = \sum_{\mathbf{x}_i \in R_m} (y_i - c_m)^2
$$

Ambil turunan pertama terhadap $c_m$ dan samakan dengan nol:

$$
\begin{aligned}
\frac{d S_m(c_m)}{d c_m} &= \sum_{\mathbf{x}_i \in R_m} \frac{d}{d c_m}(y_i - c_m)^2 && \text{(sifat linearitas turunan)} \\
&= \sum_{\mathbf{x}_i \in R_m} 2(y_i - c_m)(-1) && \text{(aturan rantai: } \tfrac{d}{du}u^2 = 2u \text{)} \\
&= -2 \sum_{\mathbf{x}_i \in R_m} y_i + 2 \sum_{\mathbf{x}_i \in R_m} c_m = 0 \\
&\iff 2 N_m c_m = 2 \sum_{\mathbf{x}_i \in R_m} y_i && \text{(karena } \textstyle\sum_{\mathbf{x}_i \in R_m} c_m = N_m c_m \text{)} \\
&\iff \hat{c}_m = \frac{1}{N_m} \sum_{\mathbf{x}_i \in R_m} y_i = \operatorname{ave}(y_i \mid \mathbf{x}_i \in R_m)
\end{aligned}
$$

Ini adalah Persamaan (9.11) pada `hastie-2009` (hlm. PDF 326).

**Asal-usul jaminan minimum global tunggal:** turunan kedua fungsi objektif terhadap $c_m$ adalah:

$$
\frac{d^2 S_m(c_m)}{d c_m^2} = 2 N_m > 0
$$

Karena $N_m \ge 1$, turunan keduanya selalu positif ketat. Artinya $S_m(c_m)$ adalah fungsi kuadratik yang **konveks ketat (*strictly convex*)**, sehingga titik stasioner $\hat{c}_m = \bar{y}_{R_m}$ dijamin merupakan satu-satunya titik minimum global.

#### 2.2. Algoritma Rakus (*Greedy Algorithm*) untuk Memilih $(j, s)$

Mencari partisi biner terbaik secara global atas seluruh kombinasi struktur pohon bersifat tidak layak secara komputasi (*computationally infeasible*). Oleh sebab itu, CART menggunakan **algoritma rakus (*greedy algorithm*) dari atas ke bawah (*top-down*)** (`hastie-2009`, Bab 9 Bagian 9.2.2, hlm. PDF 326).

Pada suatu simpul $m$ (dimulai dari simpul akar yang memuat seluruh $N$ pengamatan), pilih satu variabel pemisah (*splitting variable*) $j \in \{1, \dots, p\}$ dan satu titik pisah (*split point*) $s \in \mathbb{R}$ untuk membentuk pasangan dua setengah ruang (*half-planes*) (`hastie-2009`, Persamaan 9.12, hlm. PDF 326):

$$
R_1(j, s) = \{\mathbf{x} \mid X_j \le s\} \quad \text{dan} \quad R_2(j, s) = \{\mathbf{x} \mid X_j > s\}
$$

Pasangan optimal $(j^*, s^*)$ dicari dengan menyelesaikan optimisasi (`hastie-2009`, Persamaan 9.13, hlm. PDF 326):

$$
\min_{j, s} \left[ \min_{c_1} \sum_{\mathbf{x}_i \in R_1(j, s)} (y_i - c_1)^2 + \min_{c_2} \sum_{\mathbf{x}_i \in R_2(j, s)} (y_i - c_2)^2 \right]
$$

Berdasarkan hasil pada Subbagian 2.1, untuk setiap pasangan kandidat $(j, s)$, minimisasi bagian dalam langsung diselesaikan dalam bentuk tertutup (`hastie-2009`, Persamaan 9.14, hlm. PDF 326):

$$
\hat{c}_1 = \operatorname{ave}\!\left(y_i \mid \mathbf{x}_i \in R_1(j, s)\right) \quad \text{dan} \quad \hat{c}_2 = \operatorname{ave}\!\left(y_i \mid \mathbf{x}_i \in R_2(j, s)\right)
$$

Setelah pasangan terbaik $(j^*, s^*)$ ditemukan, data dipecah menjadi dua simpul anak, lalu proses yang sama diulang secara rekursif pada masing-masing simpul anak hingga aturan berhenti terpenuhi.

#### 2.3. Hubungan SSE, *Node Impurity* MSE ($Q_m(T)$), dan Dekomposisi Penurunan SSE

`hastie-2009` (Bab 9 Bagian 9.2.2, Persamaan 9.15, hlm. PDF 327) mendefinisikan ukuran ketidakmurnian simpul (*node impurity*) untuk regresi sebagai *mean squared error* (MSE) di dalam simpul $m$:

$$
Q_m(T) = \frac{1}{N_m} \sum_{\mathbf{x}_i \in R_m} (y_i - \hat{c}_m)^2
$$

dengan $N_m Q_m(T) = \sum_{\mathbf{x}_i \in R_m} (y_i - \hat{c}_m)^2 = \text{SSE}_m$. Ketika simpul induk $m$ (berukuran $N_m$) dipecah menjadi anak kiri $m_L$ (berukuran $N_{m_L}$) dan anak kanan $m_R$ (berukuran $N_{m_R}$, dengan $N_{m_L} + N_{m_R} = N_m$), maka **penurunan total SSE** (atau penurunan *impurity* berbobot ukuran simpul, sesuai `hastie-2009`, hlm. PDF 328) adalah:

$$
\Delta \text{SSE}(m, j, s) = N_m Q_m(T) - \left[ N_{m_L} Q_{m_L}(T) + N_{m_R} Q_{m_R}(T) \right]
$$

Kita dapat menyederhanakan $\Delta \text{SSE}(m, j, s)$ dengan memecah selisih $(y_i - \hat{c}_m)$ pada setiap anak menggunakan titik tengah $\hat{c}_{m_L}$ dan $\hat{c}_{m_R}$:

$$
\begin{aligned}
N_m Q_m(T) &= \sum_{\mathbf{x}_i \in R_{m_L}} (y_i - \hat{c}_m)^2 + \sum_{\mathbf{x}_i \in R_{m_R}} (y_i - \hat{c}_m)^2 \\
&= \sum_{\mathbf{x}_i \in R_{m_L}} \left[(y_i - \hat{c}_{m_L}) + (\hat{c}_{m_L} - \hat{c}_m)\right]^2 + \sum_{\mathbf{x}_i \in R_{m_R}} \left[(y_i - \hat{c}_{m_R}) + (\hat{c}_{m_R} - \hat{c}_m)\right]^2
\end{aligned}
$$

Jabarkan kuadrat $(a + b)^2 = a^2 + 2ab + b^2$ pada masing-masing anak. Perhatikan bahwa suku silangnya bernilai **nol**:

$$
2(\hat{c}_{m_L} - \hat{c}_m) \underbrace{\sum_{\mathbf{x}_i \in R_{m_L}} (y_i - \hat{c}_{m_L})}_{= \, 0 \text{ (sifat rata-rata)}} = 0,
\qquad
2(\hat{c}_{m_R} - \hat{c}_m) \underbrace{\sum_{\mathbf{x}_i \in R_{m_R}} (y_i - \hat{c}_{m_R})}_{= \, 0 \text{ (sifat rata-rata)}} = 0
$$

Sehingga diperoleh dekomposisi jumlah kuadrat (persis prinsip ANOVA satu arah):

$$
\begin{aligned}
N_m Q_m(T) &= \underbrace{\sum_{\mathbf{x}_i \in R_{m_L}} (y_i - \hat{c}_{m_L})^2}_{N_{m_L} Q_{m_L}(T)} + \underbrace{\sum_{\mathbf{x}_i \in R_{m_R}} (y_i - \hat{c}_{m_R})^2}_{N_{m_R} Q_{m_R}(T)} + N_{m_L}(\hat{c}_{m_L} - \hat{c}_m)^2 + N_{m_R}(\hat{c}_{m_R} - \hat{c}_m)^2 \\
\Delta \text{SSE}(m, j, s) &= N_{m_L}(\hat{c}_{m_L} - \hat{c}_m)^2 + N_{m_R}(\hat{c}_{m_R} - \hat{c}_m)^2
\end{aligned}
$$

Substitusikan hubungan rata-rata gabungan $\hat{c}_m = \frac{N_{m_L}\hat{c}_{m_L} + N_{m_R}\hat{c}_{m_R}}{N_m}$, sehingga $\hat{c}_{m_L} - \hat{c}_m = \frac{N_{m_R}}{N_m}(\hat{c}_{m_L} - \hat{c}_{m_R})$ dan $\hat{c}_{m_R} - \hat{c}_m = -\frac{N_{m_L}}{N_m}(\hat{c}_{m_L} - \hat{c}_{m_R})$:

$$
\begin{aligned}
\Delta \text{SSE}(m, j, s) &= N_{m_L} \frac{N_{m_R}^2}{N_m^2}(\hat{c}_{m_L} - \hat{c}_{m_R})^2 + N_{m_R} \frac{N_{m_L}^2}{N_m^2}(\hat{c}_{m_L} - \hat{c}_{m_R})^2 \\
&= \frac{N_{m_L} N_{m_R} (N_{m_R} + N_{m_L})}{N_m^2} (\hat{c}_{m_L} - \hat{c}_{m_R})^2 \\
&= \frac{N_{m_L} N_{m_R}}{N_m} (\hat{c}_{m_L} - \hat{c}_{m_R})^2 \ge 0
\end{aligned}
$$

Identitas ini menjelaskan dua hal fundamental:
1. Setiap pemisahan biner **tidak pernah menaikkan SSE** ($\Delta \text{SSE} \ge 0$), dan hanya bernilai nol bila rata-rata kedua anak persis sama ($\hat{c}_{m_L} = \hat{c}_{m_R}$).
2. Meminimalkan $\text{SSE}_{m_L} + \text{SSE}_{m_R}$ persis setara dengan **memaksimalkan jarak kuadrat antar rata-rata kedua anak yang diboboti ukuran relatif kedua anak** $\frac{N_{m_L} N_{m_R}}{N_m}$.

#### 2.4. Perbedaan Kriteria Regresi (MSE) vs Klasifikasi (*Gini Index* / *Cross-Entropy*)

Kesalahan konseptual yang sering terjadi adalah menyamakan kriteria pemisahan pohon regresi dengan pohon klasifikasi. `hastie-2009` (Bab 9 Bagian 9.2.3, Persamaan 9.17, hlm. PDF 327 sampai 328) menegaskan bahwa perbedaan antara pohon regresi dan pohon klasifikasi terletak pada **kriteria *node impurity* $Q_m(T)$ dan cara memprediksi di daun**:

| Aspek | CART Regresi (`hastie-2009`, Bagian 9.2.2) | CART Klasifikasi (`hastie-2009`, Bagian 9.2.3) |
| :--- | :--- | :--- |
| Tipe respon $y_i$ | Kontinu ($y_i \in \mathbb{R}$) | Kategorik ($y_i \in \{1, 2, \dots, K\}$) |
| Prediksi di daun $m$ | Rata-rata $\hat{c}_m = \frac{1}{N_m}\sum_{\mathbf{x}_i \in R_m} y_i$ | Kelas mayoritas $k(m) = \arg\max_k \hat{p}_{mk}$ |
| *Node impurity* $Q_m(T)$ | **MSE (*squared-error*):** $\frac{1}{N_m}\sum_{\mathbf{x}_i \in R_m} (y_i - \hat{c}_m)^2$ | ***Gini index*:** $\sum_{k=1}^{K} \hat{p}_{mk}(1 - \hat{p}_{mk})$ atau ***cross-entropy*:** $-\sum_{k=1}^{K} \hat{p}_{mk}\log \hat{p}_{mk}$ |
| Tujuan pemisahan | Meminimalkan $N_{m_L}Q_{m_L} + N_{m_R}Q_{m_R}$ (total SSE) | Meminimalkan $N_{m_L}Q_{m_L} + N_{m_R}Q_{m_R}$ (total *Gini*/*entropy* berbobot) |

> **Perhatian untuk Skripsi PISA 2025:** Variabel respon skor literasi sains PISA bersifat **kontinu**. Oleh karena itu, seluruh pohon di dalam MERF menggunakan kriteria regresi **MSE (*squared error*)**, bukan *Gini index* ataupun *cross-entropy*.

#### 2.5. Ukuran Pohon dan *Cost-Complexity Pruning*

Jika pemisahan terus dilakukan tanpa batas, pohon akan tumbuh terlalu besar hingga tiap daun berisi sedikit pengamatan sehingga mengalami *overfitting*. Menghentikan pemisahan terlalu dini hanya karena penurunan SSE pada satu langkah kecil dinilai terlalu picik (*too short-sighted*), sebab suatu pemisahan yang tampak biasa saja dapat membuka pemisahan yang sangat tajam di level bawahnya (`hastie-2009`, Bab 9 Bagian 9.2.2, hlm. PDF 327).

Strategi baku pada CART tunggal adalah **menumbuhkan pohon besar $T_0$** terlebih dahulu (misalnya berhenti saat ukuran simpul mencapai batas minimum $5$), lalu **memangkas (*pruning*)** pohon tersebut menggunakan kriteria *cost-complexity pruning* (`hastie-2009`, Persamaan 9.16, hlm. PDF 327):

$$
C_\alpha(T) = \sum_{m=1}^{\lvert T \rvert} N_m Q_m(T) + \alpha \lvert T \rvert
$$

dengan:
- $T \subseteq T_0$: subpohon hasil pemangkasan beberapa simpul internal dari $T_0$.
- $\lvert T \rvert$: banyaknya simpul terminal (daun) pada subpohon $T$.
- $\alpha \ge 0$: parameter penalti kompleksitas (jika $\alpha = 0$ diperoleh pohon penuh $T_0$, semakin besar $\alpha$ semakin kecil pohon $T_\alpha$ yang dipilih). Nilai optimal $\hat{\alpha}$ umumnya dipilih melalui validasi silang 5-lipat atau 10-lipat (*cross-validation*).

---

### 3. Contoh Numerik Mini: Pemisahan Akar dan Ketidakstabilan Pohon

Kita gunakan dataset mini $N = 6$ siswa dari Bagian 1:

| Siswa ($i$) | $X_{i1}$ (ESCS) | $X_{i2}$ (Jam Belajar) | $y_i$ (Skor Sains) |
| :---: | :---: | :---: | :---: |
| 1 | $-1{,}0$ | $2$ | $410$ |
| 2 | $-0{,}5$ | $3$ | $430$ |
| 3 | $0{,}0$ | $6$ | $450$ |
| 4 | $0{,}5$ | $4$ | $510$ |
| 5 | $1{,}0$ | $7$ | $530$ |
| 6 | $1{,}5$ | $8$ | $550$ |

#### Langkah 1: Hitung Rata-Rata dan SSE pada Simpul Akar ($m = 0$)

Rumus simbolik:

$$
\hat{c}_0 = \frac{1}{N} \sum_{i=1}^{N} y_i, \qquad \text{SSE}_0 = \sum_{i=1}^{N} (y_i - \hat{c}_0)^2, \qquad Q_0 = \frac{\text{SSE}_0}{N}
$$

Pemetaan simbol: $N = 6$, $(y_1, y_2, y_3, y_4, y_5, y_6) = (410, 430, 450, 510, 530, 550)$.

Substitusi angka:

$$
\hat{c}_0 = \frac{410 + 430 + 450 + 510 + 530 + 550}{6} = \frac{2880}{6} = 480
$$

$$
\begin{aligned}
\text{SSE}_0 &= (410 - 480)^2 + (430 - 480)^2 + (450 - 480)^2 + (510 - 480)^2 + (530 - 480)^2 + (550 - 480)^2 \\
&= (-70)^2 + (-50)^2 + (-30)^2 + 30^2 + 50^2 + 70^2 \\
&= 4900 + 2500 + 900 + 900 + 2500 + 4900 = 16\,600
\end{aligned}
$$

$$
Q_0 = \frac{16\,600}{6} \approx 2766{,}67
$$

#### Langkah 2: Evaluasi Kandidat Pemisahan $(j, s)$

Untuk setiap variabel $X_j$, titik pisah kandidat $s$ diambil pada titik tengah antara dua nilai berurutan yang telah diurutkan. Kita hitung secara eksplisit dua kandidat penting.

**Kandidat A: $X_1 \le 0{,}25$** (titik tengah antara $0{,}0$ dan $0{,}5$)
- Pemetaan simbol: $R_1 = \{\text{siswa } 1, 2, 3\}$ ($N_1 = 3$, respon $410, 430, 450$) dan $R_2 = \{\text{siswa } 4, 5, 6\}$ ($N_2 = 3$, respon $510, 530, 550$).
- Substitusi angka ke rumus $\hat{c}_k = \frac{1}{N_k}\sum_{\mathbf{x}_i \in R_k} y_i$ dan $\text{SSE}_k = \sum_{\mathbf{x}_i \in R_k}(y_i - \hat{c}_k)^2$:

$$
\hat{c}_1 = \frac{410 + 430 + 450}{3} = 430, \qquad \text{SSE}_1 = (410-430)^2 + (430-430)^2 + (450-430)^2 = 400 + 0 + 400 = 800
$$

$$
\hat{c}_2 = \frac{510 + 530 + 550}{3} = 530, \qquad \text{SSE}_2 = (510-530)^2 + (530-530)^2 + (550-530)^2 = 400 + 0 + 400 = 800
$$

$$
\text{SSE}_{\text{total}}(X_1, 0{,}25) = \text{SSE}_1 + \text{SSE}_2 = 800 + 800 = 1\,600
$$

Verifikasi dengan rumus penurunan $\Delta \text{SSE} = \frac{N_1 N_2}{N}(\hat{c}_1 - \hat{c}_2)^2$:

$$
\Delta \text{SSE} = \frac{3 \times 3}{6}(430 - 530)^2 = 1{,}5 \times (-100)^2 = 15\,000 = 16\,600 - 1\,600
$$

**Kandidat B: $X_2 \le 5{,}00$** (titik tengah antara $4$ dan $6$)
- Pemetaan simbol: $R_1 = \{\text{siswa } 1, 2, 4\}$ ($N_1 = 3$, respon $410, 430, 510$) dan $R_2 = \{\text{siswa } 3, 5, 6\}$ ($N_2 = 3$, respon $450, 530, 550$).
- Substitusi angka:

$$
\hat{c}_1 = \frac{410 + 430 + 510}{3} = 450, \qquad \text{SSE}_1 = (-40)^2 + (-20)^2 + 60^2 = 1600 + 400 + 3600 = 5\,600
$$

$$
\hat{c}_2 = \frac{450 + 530 + 550}{3} = 510, \qquad \text{SSE}_2 = (-60)^2 + 20^2 + 40^2 = 3600 + 400 + 1600 = 5\,600
$$

$$
\text{SSE}_{\text{total}}(X_2, 5{,}00) = 5\,600 + 5\,600 = 11\,200, \qquad \Delta \text{SSE} = 16\,600 - 11\,200 = 5\,400
$$

Ringkasan seluruh $10$ kandidat pemisahan pada simpul akar:

| Variabel ($j$) | Titik Pisah ($s$) | $N_1$ | $\hat{c}_1$ | $\text{SSE}_1$ | $N_2$ | $\hat{c}_2$ | $\text{SSE}_2$ | $\text{SSE}_{\text{total}}$ | $\Delta \text{SSE}$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $X_1$ | $-0{,}75$ | $1$ | $410$ | $0$ | $5$ | $494$ | $10\,720$ | $10\,720$ | $5\,880$ |
| $X_1$ | $-0{,}25$ | $2$ | $420$ | $200$ | $4$ | $510$ | $5\,600$ | $5\,800$ | $10\,800$ |
| **$X_1$** | **$0{,}25$** | **$3$** | **$430$** | **$800$** | **$3$** | **$530$** | **$800$** | **$1\,600$** | **$15\,000$** |
| $X_1$ | $0{,}75$ | $4$ | $450$ | $5\,600$ | $2$ | $540$ | $200$ | $5\,800$ | $10\,800$ |
| $X_1$ | $1{,}25$ | $5$ | $466$ | $10\,720$ | $1$ | $550$ | $0$ | $10\,720$ | $5\,880$ |
| $X_2$ | $2{,}50$ | $1$ | $410$ | $0$ | $5$ | $494$ | $10\,720$ | $10\,720$ | $5\,880$ |
| $X_2$ | $3{,}50$ | $2$ | $420$ | $200$ | $4$ | $510$ | $5\,600$ | $5\,800$ | $10\,800$ |
| $X_2$ | $5{,}00$ | $3$ | $450$ | $5\,600$ | $3$ | $510$ | $5\,600$ | $11\,200$ | $5\,400$ |
| $X_2$ | $6{,}50$ | $4$ | $450$ | $5\,600$ | $2$ | $540$ | $200$ | $5\,800$ | $10\,800$ |
| $X_2$ | $7{,}50$ | $5$ | $466$ | $10\,720$ | $1$ | $550$ | $0$ | $10\,720$ | $5\,880$ |

Pemisahan akar terbaik yang dipilih algoritma rakus adalah **$X_1 \le 0{,}25$** karena memberikan $\text{SSE}_{\text{total}}$ paling kecil ($1\,600$) dan $\Delta\text{SSE}$ paling besar ($15\,000$).

#### Langkah 3: Bukti Numerik Ketidakstabilan Pohon Tunggal (*Instability of Trees*)

`hastie-2009` (Bab 9 Bagian 9.2.4, *Instability of Trees*, hlm. PDF 331) menjelaskan bahwa **kelemahan utama pohon tunggal adalah ragamnya yang sangat tinggi (*high variance*)**: perubahan kecil pada data dapat menghasilkan rangkaian pemisahan yang jauh berbeda. Penyebab utamanya bersifat **hierarkis**, yaitu perubahan pada pemisahan paling atas (*top split*) merambat turun (*propagated down*) mengubah seluruh struktur pemisahan di bawahnya. Selain itu, permukaan prediksi pohon tunggal berupa fungsi tangga yang tidak mulus (*lack of smoothness*, hlm. PDF 331).

Uji langsung pada dataset mini di atas: misalkan **hanya satu siswa** (siswa ke-3) mengalami perubahan skor dari $y_3 = 450$ menjadi $y_3 = 490$, sementara kelima siswa lain dan seluruh nilai $X_1, X_2$ tetap sama. Bandingkan dua kandidat utama dengan rumus yang sama:

1. **Kandidat lama ($X_1 \le 0{,}25$):** $R_1 = \{1, 2, 3\}$ ($410, 430, 490$) dan $R_2 = \{4, 5, 6\}$ ($510, 530, 550$).
   $$
   \hat{c}_1 = \frac{410 + 430 + 490}{3} = 443{,}33, \qquad \text{SSE}_1 = (-33{,}33)^2 + (-13{,}33)^2 + (46{,}67)^2 = 3\,466{,}67
   $$
   $$
   \hat{c}_2 = 530, \qquad \text{SSE}_2 = 800, \qquad \text{SSE}_{\text{total}} = 3\,466{,}67 + 800 = 4\,266{,}67
   $$

2. **Kandidat baru ($X_1 \le -0{,}25$ atau $X_2 \le 3{,}50$):** $R_1 = \{1, 2\}$ ($410, 430$) dan $R_2 = \{3, 4, 5, 6\}$ ($490, 510, 530, 550$).
   $$
   \hat{c}_1 = \frac{410 + 430}{2} = 420, \qquad \text{SSE}_1 = (-10)^2 + 10^2 = 200
   $$
   $$
   \hat{c}_2 = \frac{490 + 510 + 530 + 550}{4} = 520, \qquad \text{SSE}_2 = (-30)^2 + (-10)^2 + 10^2 + 30^2 = 2\,000
   $$
   $$
   \text{SSE}_{\text{total}} = 200 + 2\,000 = 2\,200
   $$

Hanya karena pergeseran satu pengamatan ($y_3$), pemisahan akar langsung berpindah dari $X_1 \le 0{,}25$ (partisi $3$ lawan $3$) menjadi $X_1 \le -0{,}25$ atau $X_2 \le 3{,}50$ (partisi $2$ lawan $4$). Seluruh pemisahan lanjutan pada simpul anak di bawahnya otomatis berubah total. Masalah ragam tinggi inilah yang kelak diselesaikan oleh *bagging* dan *random forest* pada Subtopik 3.2 (`hastie-2009`, Bab 9 Bagian 9.2.4, hlm. PDF 331).

---

### 4. Koneksi ke Skripsi (MERT, MERF, dan PISA 2025)

1. **Mengapa MERT belum cukup dan melahirkan MERF:** pada MERT (`hajjem-2011`), suku linear $\mathbf{X}_i \boldsymbol{\beta}$ di dalam LMM diganti oleh **satu pohon CART regresi** yang dipasang pada respon terkoreksi $y_{ij}^* = y_{ij} - \mathbf{z}_{ij}^\top \hat{\mathbf{b}}_i$. Karena pohon tunggal tidak stabil (ragam tinggi) dan menghasilkan prediksi fungsi tangga yang patah-patah, performa prediksi MERT kalah dibandingkan ansambel banyak pohon. Oleh karena itu, `hajjem-2014` mengembangkan **MERF** dengan mengganti pohon tunggal CART menjadi *random forest*.
2. **Kriteria pemisahan di `merf.py`:** pada implementasi `merf.py` yang memanggil `RandomForestRegressor` dari `scikit-learn`, setiap pohon di dalam hutan tetap dibangun dengan mekanisme pemisahan rekursif biner CART menggunakan kriteria default `criterion="squared_error"`, yaitu meminimalkan penurunan MSE berbobot $N_{m_L}Q_{m_L} + N_{m_R}Q_{m_R}$ persis seperti Persamaan (9.13) dan (9.15) di atas.
3. **Alasan *random forest* tidak memerlukan *cost-complexity pruning*:** pada CART tunggal, kita memangkas pohon $T_0$ lewat $C_\alpha(T)$ untuk menekan *overfitting*. Sebaliknya, pada *random forest* (Subtopik 3.2), pohon-pohon dibiarkan tumbuh dalam tanpa pemangkasan (bias kecil, ragam besar), lalu ragamnya ditekan dengan merata-ratakan ratusan pohon yang didekorelasikan.

---

## Latihan Pemahaman (Subtopik 3.1)

1. **Hitung mini (pemisahan lanjutan pada simpul anak):**
   Dari contoh numerik asli di Bagian 3 (sebelum $y_3$ diubah), pemisahan akar $X_1 \le 0{,}25$ menghasilkan simpul anak kiri $R_1 = \{\text{siswa } 1, 2, 3\}$ dengan nilai $X_1 = (-1{,}0, -0{,}5, 0{,}0)$ dan respon $y = (410, 430, 450)$ ($\text{SSE}_1 = 800$).
   - Hitung $\text{SSE}_{\text{total}}$ dan $\Delta\text{SSE}$ jika simpul $R_1$ dipecah pada $X_1 \le -0{,}75$.
   - Bandingkan dengan pemisahan pada $X_1 \le -0{,}25$. Manakah yang menghasilkan $\Delta\text{SSE}$ lebih besar, dan mengapa hasilnya demikian?
2. **Konseptual:**
   Mengapa penggunaan *Gini index* tidak tepat untuk membangun pohon di dalam MERF pada data literasi sains PISA 2025, dan mengapa sifat **hierarkis** CART menyebabkan pohon tunggal memiliki ragam tinggi (*high variance*)?
