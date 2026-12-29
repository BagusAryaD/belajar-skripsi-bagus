# Modul 6.2: Bobot Mentah dan Penskalaan Cluster vs ECluster

## Subtopik 6.2: Mengapa `W_FSTUWT` Mentah Salah, Ukuran Klaster Semu, serta Penskalaan *Cluster* vs *ECluster*

**Sumber primer utama:** `pfeffermann-1998` (Bagian 5 dan Tabel 1 sampai 2, PDF hlm. 7 sampai 8 dan 10 sampai 11), `rabe-hesketh-2006` (Bagian 4.3.1 sampai 4.3.2, PDF hlm. 7 sampai 10), dan `mang-2021` (Bagian *Scaling methods for level one weights* dan Tabel 8 sampai 9, PDF hlm. 9 sampai 11 dan 33).
**Sumber pendamping operasional:** `nguyen-kelley-2018` (PDF hlm. 2) dan `../Analisis/scie/DECISIONS.md` (Bagian 4, 6, dan Revisi).

---

> **Peringatan Padanan Penamaan Metode Penskalaan:** Literatur survei dan dokumentasi perangkat lunak memakai penomoran yang **terbalik** untuk dua metode penskalaan level-1 yang sama. Agar tidak tertukar saat mengutip atau menjawab pertanyaan sidang, gunakan tabel padanan berikut:
>
> | Target Jumlah Bobot per Sekolah | Sumber Hulu (`pfeffermann-1998` hlm. 8, `rabe-hesketh-2006` hlm. 9) | Literatur PISA (`mang-2021` hlm. 10) | `EdSurvey` (`nguyen-kelley-2018` hlm. 2) |
> |---|---|---|---|
> | **Ukuran klaster aktual ($n_i$)** | *Scaling Method 2* | *Scaling Method 1* (*Scaled Weights: Cluster*) | *Method A* |
> | **Ukuran klaster efektif ($n_i^*$)** | *Scaling Method 1* | *Scaling Method 2* (*Scaled Weights: ECluster*) | *Method B* |
>
> Dalam seluruh catatan Modul 6 ini, kita selalu menyebut nama deskriptifnya secara eksplisit: ***Scaled Weights: Cluster*** (jumlah $= n_i$) dan ***Scaled Weights: ECluster*** (jumlah $= n_i^*$).

---

### 1. Dua Kesalahan Memakai Bobot Mentah (`W_FSTUWT`) pada Model Dua Level

Pada berkas data publik PISA, bobot siswa final `W_FSTUWT` ($w_{ij}^{\text{final}} = w_i^{\text{sch}} w_{j|i}^{\text{kond}}$) dirancang untuk analisis **satu level** (populasi siswa keseluruhan). Memasukkan `W_FSTUWT` mentah secara langsung ke model multilevel dua level menimbulkan dua jenis kesalahan yang berbeda (`mang-2021`, PDF hlm. 9 dan 33, `pfeffermann-1998`, PDF hlm. 2 dan 11):

1. **Kesalahan pencampuran level (mengabaikan bobot sekolah terpisah):**
   Jika peneliti hanya memasukkan `W_FSTUWT` di level siswa tanpa memasukkan bobot sekolah `W_NRASCHBWT` secara terpisah di level-2 (pendekatan *Only Student Weights*), maka ketimpangan peluang inklusi sekolah pada desain PPS tidak terkoreksi di level klaster. Pada data empiris PISA 2015 Jerman (`mang-2021`, Tabel 8 dan 9, PDF hlm. 33):
   - Pada Model 1 (model kosong, SAS), *Only Student Weights* menghasilkan $\hat{\beta}_0 = 506,42$ (nyaris sama biasnya dengan *No Weights* $508,28$), padahal pendekatan yang memisahkan bobot sekolah (*Only School Weights*, *Scaled Weights: Cluster*, dan *Scaled Weights: ECluster*) seragam menghasilkan $\hat{\beta}_0 = 483,83$ (selisih lebih dari $22$ poin skor PISA).
   - Pada simulasi PISA (`mang-2021`, Tabel 5A dan 7A, PDF hlm. 18 sampai 19 dan 22 sampai 23), *coverage rate* selang kepercayaan $\beta_0$ untuk *Only Student Weights* jatuh hingga $0\%$.
2. **Kesalahan skala pada bobot level-1 (ukuran klaster semu dan distorsi $\hat{\sigma}^2$):**
   Meskipun bobot sudah dipisahkan menjadi level-2 ($w_i^{\text{sch}}$) dan level-1 kondisional ($w_{j|i}^{\text{kond}} = w_{ij}^{\text{final}} / w_i^{\text{sch}}$), memakai $w_{j|i}^{\text{kond}}$ **tanpa penskalaan** (*unscaled*) tetap menimbulkan bias pada komponen ragam ($\hat{\tau}^2$ dan $\hat{\sigma}^2$) ketika ukuran sampel per sekolah $n_i$ tidak sangat besar (`pfeffermann-1998`, Bagian 5 dan Tabel 2, PDF hlm. 7 sampai 8 dan 11, `rabe-hesketh-2006`, Bagian 4.3.1, PDF hlm. 7 sampai 9).
   - Pada simulasi `pfeffermann-1998` (Tabel 2, PDF hlm. 11) dengan parameter ragam antar-klaster sebenarnya $\omega^2 = 0,20$ dan ukuran klaster kecil ($n_i = 9$ atau $n_i = 0,1 N_i$), penduga *unscaled* membengkak terlalu tinggi menjadi $0,220$ sampai $0,261$.
   - Pada paket berbasis *weighted residual* seperti `lme4::lmer`, bobot amatan masuk sebagai $\sigma^2 / w_{ij}$ sehingga skala `W_FSTUWT` mentah (`6,9` sampai `2.359`) membuat $\hat{\sigma}^2$ melonjak semu dan ICC jatuh mendekati nol (`../Analisis/scie/DECISIONS.md`, Bagian 6).

---

### 2. Penurunan Matematis: Masalah Ukuran Klaster Semu (*Apparent Cluster Size*)

Untuk melihat tepat dari mana bias komponen ragam pada bobot level-1 tanpa skala muncul, kita ikuti penurunan analitik `rabe-hesketh-2006` (Bagian 4.3.1, Persamaan 6 sampai 9, PDF hlm. 7 sampai 9) dengan notasi kita ($i = 1, \dots, m$ untuk sekolah, $j = 1, \dots, n_i$ untuk siswa).

#### 2.1. Model Komponen Ragam Seimbang dan Penduga ML Tak Berbobot

Pertimbangkan model *random intercept* kosong dengan ukuran klaster seimbang $n_i = n^{(1)}$ dan seluruh $m$ sekolah populasi teramati (agar fokus murni pada efek bobot level-1):

$$y_{ij} = \beta_0 + b_i + \epsilon_{ij}, \qquad b_i \sim \mathcal{N}(0, \tau^2), \qquad \epsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$$

Daftar simbol dan dimensi:
- $y_{ij} \in \mathbb{R}$: skor respon siswa ke-$j$ pada sekolah ke-$i$ (skalar).
- $\beta_0 \in \mathbb{R}$: rataan keseluruhan (*fixed intercept*, skalar).
- $b_i \in \mathbb{R}$: *random intercept* sekolah ke-$i$ dengan ragam $\tau^2 > 0$ (skalar).
- $\epsilon_{ij} \in \mathbb{R}$: galat level siswa dengan ragam $\sigma^2 > 0$, saling independen dan independen terhadap $b_i$ (skalar).

Penduga *maximum likelihood* (ML) analitik tak berbobot (selama $\hat{\tau}^2 > 0$) diberikan oleh (`rabe-hesketh-2006`, Persamaan 6 sampai 8, PDF hlm. 8):

$$
\begin{aligned}
\hat{\beta}_0 &= \bar{y}_{\cdot\cdot} \\
\hat{\sigma}^2 &= \frac{\sum_{i=1}^{m} \sum_{j=1}^{n^{(1)}} (y_{ij} - \bar{y}_{i\cdot})^2}{m(n^{(1)} - 1)} \\
\hat{\tau}^2 &= \frac{\sum_{i=1}^{m} (\bar{y}_{i\cdot} - \bar{y}_{\cdot\cdot})^2}{m} - \frac{\hat{\sigma}^2}{n^{(1)}}
\end{aligned}
$$

Perhatikan suku pengurang $-\hat{\sigma}^2 / n^{(1)}$ pada $\hat{\tau}^2$: rata-rata sekolah $\bar{y}_{i\cdot} = \beta_0 + b_i + \bar{\epsilon}_{i\cdot}$ masih mengandung komponen rata-rata galat siswa $\bar{\epsilon}_{i\cdot}$ yang memiliki ragam $\operatorname{Var}(\bar{\epsilon}_{i\cdot}) = \sigma^2 / n^{(1)}$. Suku $-\hat{\sigma}^2 / n^{(1)}$ tepat mengurangkan kontribusi ragam galat level siswa tersebut sehingga $\hat{\tau}^2$ konsisten bagi $\tau^2$.

#### 2.2. Apa yang Terjadi Saat Bobot Level-1 Mentah $w_{j|i}$ Dimasukkan?

Sekarang ganti seluruh penjumlahan terhadap $j$ dengan penjumlahan berbobot memakai $w_{j|i}$ (disingkat dari $w_{j|i}^{\text{kond}}$), dan ganti $n^{(1)}$ dengan jumlah bobot dalam sekolah yang disebut **ukuran klaster semu** (*apparent cluster size*, `rabe-hesketh-2006`, PDF hlm. 8):

$$w_{\cdot|i} = \sum_{j=1}^{n^{(1)}} w_{j|i}$$

Misalkan untuk menyederhanakan aljabar, $w_{\cdot|i}$ bernilai sama di tiap sekolah. Rata-rata berbobot sekolah ke-$i$ adalah $\bar{y}_{i\cdot}^{(w)} = \beta_0 + b_i + \bar{\epsilon}_{i\cdot}^{(w)}$, dengan rata-rata galat berbobot:

$$\bar{\epsilon}_{i\cdot}^{(w)} = \frac{\sum_{j=1}^{n^{(1)}} w_{j|i} \, \epsilon_{ij}}{w_{\cdot|i}}$$

Hitung ragam dari $\bar{\epsilon}_{i\cdot}^{(w)}$ (di bawah sampling level-1 non-informatif):

$$
\begin{aligned}
\operatorname{Var}\!\left(\bar{\epsilon}_{i\cdot}^{(w)}\right) &= \operatorname{Var}\!\left(\frac{1}{w_{\cdot|i}} \sum_{j=1}^{n^{(1)}} w_{j|i} \, \epsilon_{ij}\right) \\
&= \frac{1}{w_{\cdot|i}^2} \sum_{j=1}^{n^{(1)}} w_{j|i}^2 \operatorname{Var}(\epsilon_{ij}) && \text{\footnotesize[Sifat: } \operatorname{Var}\!\left(\sum a_j \epsilon_{ij}\right) = \sum a_j^2 \operatorname{Var}(\epsilon_{ij}) \text{ karena } \epsilon_{ij} \text{ independen]} \\
&= \frac{\sum_{j=1}^{n^{(1)}} w_{j|i}^2}{w_{\cdot|i}^2} \, \sigma^2 \\
&= \left(\frac{\sum_{j=1}^{n^{(1)}} w_{j|i}^2}{w_{\cdot|i}}\right) \frac{\sigma^2}{w_{\cdot|i}} && \text{\footnotesize[Sifat: faktorisasi } \frac{1}{w_{\cdot|i}^2} = \frac{1}{w_{\cdot|i}} \cdot \frac{1}{w_{\cdot|i}}\text{\footnotesize]}
\end{aligned}
$$

Ambil ekspektasi rata-rata kuadrat deviasi galat antar-sekolah (`rabe-hesketh-2006`, Persamaan 9, PDF hlm. 8):

$$\frac{1}{m} \mathbb{E}\!\left[\sum_{i=1}^{m} \left(\bar{\epsilon}_{i\cdot}^{(w)} - \bar{\epsilon}_{\cdot\cdot}^{(w)}\right)^2\right] = \frac{m - 1}{m} \, H \, \frac{\sigma^2}{w_{\cdot|i}} \approx H \, \frac{\sigma^2}{w_{\cdot|i}}$$

dengan konstanta distorsi bobot $H$ didefinisikan sebagai:

$$H = \frac{1}{m} \sum_{i=1}^{m} H_i, \qquad H_i = \frac{\sum_{j=1}^{n^{(1)}} w_{j|i}^2}{w_{\cdot|i}}$$

**Akar masalah bias $\hat{\tau}^2$ kini tampak gamblang:**
- Kontribusi ragam galat level siswa yang masuk ke suku pertama $\hat{\tau}^2$ adalah sebesar **$H \cdot \dfrac{\sigma^2}{w_{\cdot|i}}$**.
- Namun, rumus ML berbobot hanya mengurangkan **$\dfrac{\hat{\sigma}^2}{w_{\cdot|i}}$** (menganggap klaster seolah-olah berukuran raksasa $w_{\cdot|i}$ siswa sungguhan!).
- Pada bobot kondisional mentah PISA (misalnya $w_{j|i} \approx 50$), nilai $H_i \approx 50 \gg 1$ dan $w_{\cdot|i} \approx 225 \gg n_i = 4$. Pengurangan $\hat{\sigma}^2 / 225$ jauh terlalu kecil dibanding kontribusi sebenarnya $50 \, \sigma^2 / 225 \approx 0,22 \, \sigma^2$. Sisa ragam galat siswa yang tidak terkurangkan itu akhirnya **terhitung secara keliru sebagai bagian dari $\hat{\tau}^2$**, membuat $\hat{\tau}^2$ terlalu tinggi (*overestimated*), sementara $\hat{\sigma}^2$ menjadi terlalu rendah karena penyebut $(w_{\cdot|i} - 1)$ terlalu besar (`rabe-hesketh-2006`, Bagian 4.3.1, PDF hlm. 8 sampai 9).

#### 2.3. Mengapa Penskalaan Level-2 Tidak Berpengaruh, Sedangkan Level-1 Berpengaruh?

1. **Level-2 ($a^{(2)} w_i^{(2)}$):** Pada *log-pseudolikelihood* dua level $\ell_{\text{PML}} = \sum_{i=1}^{m} w_i^{(2)} \ell_i^{(2)}$ (`rabe-hesketh-2006`, Persamaan 5, PDF hlm. 7), mengalikan seluruh $w_i^{(2)}$ dengan konstanta skalar $a^{(2)} > 0$ hanya mengalikan seluruh fungsi objektif dengan $a^{(2)}$. Karena turunan pertama $a^{(2)} \frac{\partial \ell_{\text{PML}}}{\partial \boldsymbol{\theta}} = \mathbf{0} \iff \frac{\partial \ell_{\text{PML}}}{\partial \boldsymbol{\theta}} = \mathbf{0}$, titik maksimum $(\hat{\boldsymbol{\beta}}, \hat{\tau}^2, \hat{\sigma}^2)$ **tidak berubah sama sekali** (`pfeffermann-1998`, Bagian 5, PDF hlm. 7, `rabe-hesketh-2006`, Bagian 4.3.1, PDF hlm. 8).
2. **Level-1 ($a_i^{(1)} w_{j|i}$):** Mengalikan bobot level-1 dengan $a_i^{(1)} > 0$ langsung mengubah ukuran klaster semu menjadi $w_{\cdot|i}^{(a)} = a_i^{(1)} w_{\cdot|i}$ dan mengubah $H_i$ menjadi $a_i^{(1)} H_i$. Pada model seimbang (`rabe-hesketh-2006`, PDF hlm. 9):
   $$\hat{\sigma}_a^2 = \frac{w_{\cdot|i} - 1}{w_{\cdot|i} - 1/a^{(1)}} \hat{\sigma}_w^2, \qquad \hat{\tau}_a^2 = \hat{\tau}_w^2 + \frac{\hat{\sigma}_w^2}{w_{\cdot|i}} \left(1 - \frac{w_{\cdot|i} - 1}{a^{(1)} w_{\cdot|i} - 1}\right)$$
   Jadi semakin besar $a^{(1)}$, semakin besar ukuran klaster semu, sehingga $\hat{\sigma}_a^2$ makin turun dan $\hat{\tau}_a^2$ makin naik.

---

### 3. Penurunan Dua Metode Penskalaan Bobot Level-1: *Cluster* vs *ECluster*

Untuk menghilangkan bias ukuran klaster semu, kita kalikan bobot kondisional mentah dengan faktor skala per klaster $\lambda_i > 0$:

$$w_{j|i}^* = \lambda_i \, w_{j|i}^{\text{kond}}$$

#### 3.1. *Scaled Weights: ECluster* (*Effective Cluster Size*)

Menurut `pfeffermann-1998` (Bagian 5, PDF hlm. 8) dan `rabe-hesketh-2006` (Bagian 4.3.2a, PDF hlm. 9), kita ingin konstanta distorsi $H_i^*$ setelah penskalaan bernilai **tepat $1$** agar kontribusi ragam galat siswa $H_i^* \sigma^2 / w_{\cdot|i}^*$ persis sama dengan suku pengurang $\sigma^2 / w_{\cdot|i}^*$. Syarat $H_i^* = 1$ diselesaikan secara langsung:

$$
\begin{aligned}
H_i^* &= \frac{\sum_{j=1}^{n_i} \left(\lambda_i w_{j|i}^{\text{kond}}\right)^2}{\sum_{j=1}^{n_i} \left(\lambda_i w_{j|i}^{\text{kond}}\right)} = 1 \\
\frac{\lambda_i^2 \sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2}{\lambda_i \sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}} &= 1 && \text{\footnotesize[Sifat: konstanta } \lambda_i > 0 \text{ keluar dari tanda jumlah]} \\
\lambda_i \frac{\sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2}{\sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}} &= 1 && \text{\footnotesize[Sifat: pembatalan } \lambda_i^2 / \lambda_i = \lambda_i\text{\footnotesize]} \\
\lambda_i^{\text{eff}} &= \frac{\sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}}{\sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2}
\end{aligned}
$$

Dengan menyubstitusikan $\lambda_i^{\text{eff}}$ ke $w_{j|i}^* = \lambda_i^{\text{eff}} w_{j|i}^{\text{kond}}$, diperoleh rumus ***Scaled Weights: ECluster***:

$$w_{j|i}^{*,\text{ECluster}} = w_{j|i}^{\text{kond}} \cdot \frac{\sum_{k=1}^{n_i} w_{k|i}^{\text{kond}}}{\sum_{k=1}^{n_i} \left(w_{k|i}^{\text{kond}}\right)^2}$$

Jumlah bobot terskala dalam sekolah ke-$i$ menjadi tepat sama dengan **ukuran sampel efektif klaster** (*effective cluster size*) $n_i^*$:

$$\sum_{j=1}^{n_i} w_{j|i}^{*,\text{ECluster}} = \frac{\left(\sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}\right)^2}{\sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2} = n_i^* = \frac{n_i}{\text{DEFF}_{w,i}} \le n_i$$

*(Ketaksamaan $n_i^* \le n_i$ dijamin oleh ketaksamaan Cauchy-Schwarz $\left(\sum_{j=1}^{n_i} 1 \cdot w_{j|i}\right)^2 \le n_i \sum_{j=1}^{n_i} w_{j|i}^2$.)*

#### 3.2. *Scaled Weights: Cluster* (*Actual Cluster Size*)

Alternatif kedua menetapkan agar ukuran klaster semu setelah penskalaan sama persis dengan **ukuran sampel aktual klaster** $n_i$ (`pfeffermann-1998`, Bagian 5, PDF hlm. 8, `rabe-hesketh-2006`, Bagian 4.3.2b, PDF hlm. 9, `mang-2021`, PDF hlm. 10):

$$
\begin{aligned}
\sum_{j=1}^{n_i} \left(\lambda_i w_{j|i}^{\text{kond}}\right) &= n_i \\
\lambda_i \sum_{j=1}^{n_i} w_{j|i}^{\text{kond}} &= n_i && \text{\footnotesize[Sifat: konstanta } \lambda_i > 0 \text{ keluar dari tanda jumlah]} \\
\lambda_i^{\text{act}} &= \frac{n_i}{\sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}}
\end{aligned}
$$

Sehingga rumus ***Scaled Weights: Cluster*** adalah:

$$w_{j|i}^{*,\text{Cluster}} = w_{j|i}^{\text{kond}} \cdot \frac{n_i}{\sum_{k=1}^{n_i} w_{k|i}^{\text{kond}}}$$

dengan sifat $\sum_{j=1}^{n_i} w_{j|i}^{*,\text{Cluster}} = n_i$.

#### 3.3. Sifat Khusus: Kapan *Cluster* dan *ECluster* Identik?

Misalkan di dalam sekolah ke-$i$, seluruh siswa memiliki bobot kondisional yang sama persis: $w_{1|i}^{\text{kond}} = \dots = w_{n_i|i}^{\text{kond}} = c > 0$ (tidak ada variasi faktor *non-response* siswa $f_{2ij}$ di dalam sekolah):

- **Pada *Cluster*:** $\lambda_i^{\text{act}} = \dfrac{n_i}{n_i c} = \dfrac{1}{c} \implies w_{j|i}^{*,\text{Cluster}} = c \cdot \dfrac{1}{c} = 1$.
- **Pada *ECluster*:** $\lambda_i^{\text{eff}} = \dfrac{n_i c}{n_i c^2} = \dfrac{1}{c} \implies w_{j|i}^{*,\text{ECluster}} = c \cdot \dfrac{1}{c} = 1$.

Keduanya menjadi **identik persis dengan $1$** (sama dengan pendekatan *Only School Weights*)! Ini menjelaskan secara matematis mengapa pada Tabel 8 `mang-2021` (PDF hlm. 33) hasil SAS untuk *Only School Weights*, *Scaled Weights: Cluster*, dan *Scaled Weights: ECluster* identik hingga dua desimal ($\hat{\beta}_0 = 483,83$, $\hat{\sigma}^2 = 5.323,60$, $\hat{\tau}^2 = 4.042,81$). Perbedaan antara *Cluster* dan *ECluster* hanya muncul apabila bobot kondisional bervariasi antar-siswa di dalam sekolah yang sama.

#### 3.4. Representasi Matriks Bobot Terskala dan Perbandingan Kinerja

Dalam notasi matriks untuk sekolah ke-$i$ dengan $n_i = 4$ siswa, matriks bobot diagonal terskala adalah:

$$\mathbf{W}_i^{*,\text{Cluster}} = \lambda_i^{\text{act}} \, \mathbf{W}_i^{(1)} \in \mathbb{R}^{4 \times 4}, \qquad \mathbf{W}_i^{*,\text{ECluster}} = \lambda_i^{\text{eff}} \, \mathbf{W}_i^{(1)} \in \mathbb{R}^{4 \times 4}$$

**Asal-usul sifat matriks:** karena $\mathbf{W}_i^{(1)}$ simetris definit positif (dibuktikan pada Subtopik 6.1) dan skalar $\lambda_i^{\text{act}} > 0$ serta $\lambda_i^{\text{eff}} > 0$, maka perkalian skalar positif mempertahankan sifat **simetris** dan **definit positif**, dengan *trace* berturut-turut:

$$\operatorname{tr}\!\left(\mathbf{W}_i^{*,\text{Cluster}}\right) = n_i, \qquad \operatorname{tr}\!\left(\mathbf{W}_i^{*,\text{ECluster}}\right) = n_i^* \le n_i$$

**Kapan memilih *Cluster* vs *ECluster*?**
- Jika sampling level-1 **non-informatif** (hanya level-2 yang informatif, seperti umumnya pada PISA saat siswa dalam sekolah dipilih acak), *ECluster* secara teoretis menolkan suku bias $O(N_i^{-1})$ (`pfeffermann-1998`, Bagian 5, PDF hlm. 8), dan dalam simulasi `pfeffermann-1998` (Tabel 2, PDF hlm. 11) *Cluster* serta *ECluster* memberikan hasil yang nyaris identik.
- Jika sampling level-1 **informatif** dengan ukuran klaster kecil ($n_i = 9$), `pfeffermann-1998` (PDF hlm. 11) dan `rabe-hesketh-2006` (Bagian 4.3.2b, PDF hlm. 10) menemukan bahwa *ECluster* cenderung mengoreksi berlebihan (*overcorrect*, $\hat{\omega}^2 = 0,137$ dibanding nilai sebenarnya $0,200$), sehingga ***Cluster* lebih stabil** ($\hat{\omega}^2 = 0,169$) dan menjadi baku (*default*) pada `EdSurvey` untuk PISA (`nguyen-kelley-2018`, PDF hlm. 2).

---

### 4. Contoh Numerik Mini Terverifikasi

Kita lanjutkan langsung bobot kondisional Sekolah 1 dan Sekolah 4 ($n_1 = n_4 = 4$) dari Subtopik 6.1:
- **Sekolah 1:** $\mathbf{w}_1^{\text{kond}} = (50,00;\; 50,00;\; 62,50;\; 62,50)^\top$.
- **Sekolah 4:** $\mathbf{w}_4^{\text{kond}} = (12,50;\; 12,50;\; 12,50;\; 15,00)^\top$.

#### Langkah 1: Hitung jumlah bobot dan jumlah kuadrat bobot (Sekolah 1)

1. **Rumus simbolik:** $w_{\cdot|i} = \sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}$ dan $S_{2,i} = \sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2$.
2. **Pemetaan dan substitusi (Sekolah 1):**
   $$
   \begin{aligned}
   w_{\cdot|1} &= 50,00 + 50,00 + 62,50 + 62,50 = 225,00 \\
   S_{2,1} &= 50,00^2 + 50,00^2 + 62,50^2 + 62,50^2 = 2.500 + 2.500 + 3.906,25 + 3.906,25 = 12.812,50
   \end{aligned}
   $$

#### Langkah 2: Hitung bobot terskala *Cluster* dan *ECluster* (Sekolah 1)

1. ***Scaled Weights: Cluster*:**
   - Rumus simbolik: $\lambda_i^{\text{act}} = \dfrac{n_i}{w_{\cdot|i}}$ dan $w_{j|i}^{*,\text{Cluster}} = \lambda_i^{\text{act}} \, w_{j|i}^{\text{kond}}$.
   - Substitusi ($n_1 = 4$, $w_{\cdot|1} = 225,00$):
     $$\lambda_1^{\text{act}} = \frac{4}{225,00} \approx 0,017778$$
     - Untuk $j = 1, 2$ ($w_{j|1}^{\text{kond}} = 50,00$): $w_{j|1}^{*,\text{Cluster}} = 0,017778 \times 50,00 = 0,8889$.
     - Untuk $j = 3, 4$ ($w_{j|1}^{\text{kond}} = 62,50$): $w_{j|1}^{*,\text{Cluster}} = 0,017778 \times 62,50 = 1,1111$.
2. ***Scaled Weights: ECluster*:**
   - Rumus simbolik: $\lambda_i^{\text{eff}} = \dfrac{w_{\cdot|i}}{S_{2,i}}$, $n_i^* = \dfrac{w_{\cdot|i}^2}{S_{2,i}}$, dan $w_{j|i}^{*,\text{ECluster}} = \lambda_i^{\text{eff}} \, w_{j|i}^{\text{kond}}$.
   - Substitusi ($w_{\cdot|1} = 225,00$, $S_{2,1} = 12.812,50$):
     $$\lambda_1^{\text{eff}} = \frac{225,00}{12.812,50} \approx 0,017561, \qquad n_1^* = \frac{225,00^2}{12.812,50} = \frac{50.625,00}{12.812,50} \approx 3,9512$$
     - Untuk $j = 1, 2$: $w_{j|1}^{*,\text{ECluster}} = 0,017561 \times 50,00 = 0,8780$.
     - Untuk $j = 3, 4$: $w_{j|1}^{*,\text{ECluster}} = 0,017561 \times 62,50 = 1,0976$.

Bentuk matriks eksplisit kedua bobot terskala pada Sekolah 1 adalah:

$$
\mathbf{W}_1^{*,\text{Cluster}} = \begin{bmatrix} 0,8889 & 0 & 0 & 0 \\ 0 & 0,8889 & 0 & 0 \\ 0 & 0 & 1,1111 & 0 \\ 0 & 0 & 0 & 1,1111 \end{bmatrix}, \qquad
\mathbf{W}_1^{*,\text{ECluster}} = \begin{bmatrix} 0,8780 & 0 & 0 & 0 \\ 0 & 0,8780 & 0 & 0 \\ 0 & 0 & 1,0976 & 0 \\ 0 & 0 & 0 & 1,0976 \end{bmatrix}
$$

#### Langkah 3: Perbandingan Konstanta Distorsi $H_i$ (Sekolah 1 dan Sekolah 4)

Dengan langkah identik untuk Sekolah 4 ($w_{\cdot|4} = 52,50$, $S_{2,4} = 693,75$, $\lambda_4^{\text{act}} = 0,076190$, $\lambda_4^{\text{eff}} = 0,075676$, $n_4^* = 3,9730$), kita bandingkan kontribusi ragam galat siswa $H_i / w_{\cdot|i}$ terhadap suku pengurang ML $1 / w_{\cdot|i}$:

| Metode Bobot Level-1 | Sekolah | Ukuran Klaster Semu ($w_{\cdot\lvert i}$) | Konstanta $H_i$ | Kontribusi Galat Siswa ($H_i / w_{\cdot\lvert i}$) | Pengurang ML ($1 / w_{\cdot\lvert i}$) | Sisa Bias pada $\hat{\tau}^2$ |
|---|---|---:|---:|---:|---:|---:|
| *Unscaled* ($w_{j\lvert i}^{\text{kond}}$) | Sekolah 1 | $225,0000$ | $56,9444$ | $0,2531\,\sigma^2$ | $0,0044\,\hat{\sigma}^2$ | **$+0,2486\,\sigma^2$ (besar)** |
| *Scaled: Cluster* | Sekolah 1 | $4,0000$ | $1,0123$ | $0,2531\,\sigma^2$ | $0,2500\,\hat{\sigma}^2$ | $+0,0031\,\sigma^2$ (sangat kecil) |
| *Scaled: ECluster* | Sekolah 1 | $3,9512$ | **$1,0000$** | $0,2531\,\sigma^2$ | $0,2531\,\hat{\sigma}^2$ | **$0,0000$ (nol eksak)** |
| *Unscaled* ($w_{j\lvert i}^{\text{kond}}$) | Sekolah 4 | $52,5000$ | $13,2143$ | $0,2517\,\sigma^2$ | $0,0190\,\hat{\sigma}^2$ | **$+0,2327\,\sigma^2$ (besar)** |
| *Scaled: Cluster* | Sekolah 4 | $4,0000$ | $1,0068$ | $0,2517\,\sigma^2$ | $0,2500\,\hat{\sigma}^2$ | $+0,0017\,\sigma^2$ (sangat kecil) |
| *Scaled: ECluster* | Sekolah 4 | $3,9730$ | **$1,0000$** | $0,2517\,\sigma^2$ | $0,2517\,\hat{\sigma}^2$ | **$0,0000$ (nol eksak)** |

Tabel ini memperlihatkan inti teorinya dalam satu pandangan: pada *Unscaled*, hampir seluruh kontribusi ragam galat siswa ($0,25\,\sigma^2$) gagal dikurangkan sehingga masuk menjadi bias positif pada $\hat{\tau}^2$ karena $H_i \gg 1$. Penskalaan *Cluster* menekan sisa bias ini hingga nyaris nol, sedangkan *ECluster* menghilangkannya secara eksak ($H_i = 1,0000$).

---

### 5. Koneksi Langsung ke Skripsi PISA 2025

1. **Desain spesifikasi bobot W0 sampai W4 pada skripsi (`../Analisis/scie/DECISIONS.md`, Bagian 6 dan Revisi 28 Des 2026):**
   - Pada Tahap 3 (`03_pv_bobot/run.R`), analisis sensitivitas membandingkan W0 (tanpa bobot), W1 (bobot siswa), W2 (bobot sekolah), dan W3 (bobot dua level terskala *Cluster*).
   - Spesifikasi sensitivitas **W4 (*Scaled Weights: ECluster*)** dijalankan pada Tahap 4 bersama implementasi bobot dua level terpisah pada MERF untuk memeriksa ketahanan hasil terhadap pilihan metode penskalaan level-1.
2. **Alasan normalisasi bobot pada `lmer` (`../Analisis/scie/DECISIONS.md`, Bagian 6):**
   - Karena `lmer` memperlakukan argumen `weights` sebagai presisi relatif ($\sigma^2 / w$), memasukkan `W_FSTUWT` mentah (skala ratusan hingga ribuan) menggelembungkan $\hat{\sigma}^2$ secara semu dan menjatuhkan ICC mendekati nol. Membagi bobot dengan rata-ratanya menormalkan skala $\hat{\sigma}^2$ tanpa mengubah koefisien *fixed effects* maupun $\hat{\tau}^2$.
3. **Beda `WeMix` (`cWeights = FALSE`) vs spesifikasi terskala (*Cluster*):**
   - Seperti dicatat pada `../Analisis/scie/DECISIONS.md` Bagian 4, `WeMix::mix(..., weights = c("W_FSTUWT", "W_NRASCHBWT"), cWeights = FALSE)` memakai bobot kondisional tanpa penskalaan per klaster. Apabila ingin memakai *Scaled Weights: Cluster* atau *ECluster* di `WeMix`, kita harus menghitung bobot terskala $w_{j|i}^*$ terlebih dahulu di luar fungsi lalu memanggil `WeMix::mix()` dengan `cWeights = TRUE`.

---

### Latihan Cek Pemahaman

1. **Konseptual & Aljabar:** Misalkan di sebuah sekolah kecil PISA ($n_i = 15$ siswa), seluruh siswa yang terpilih hadir mengikuti tes sehingga tidak ada variasi faktor *non-response* siswa di dalam sekolah ($f_{2ij} = 1$ untuk semua $j = 1, \dots, 15$) dan bobot kondisional mentah tiap siswa adalah $w_{j|i}^{\text{kond}} = 8,00$.
   - (a) Berapakah bobot terskala *Cluster* ($w_{j|i}^{*,\text{Cluster}}$) dan *ECluster* ($w_{j|i}^{*,\text{ECluster}}$) untuk tiap siswa di sekolah tersebut?
   - (b) Jika seluruh sekolah di dalam sampel memiliki sifat seperti itu, mengapa pendekatan *Only School Weights*, *Scaled Weights: Cluster*, dan *Scaled Weights: ECluster* akan menghasilkan penduga yang identik?
2. **Hitung Mini:** Pada sebuah sekolah terpilih dengan $n_i = 3$ siswa, diketahui bobot kondisional mentah berturut-turut adalah $w_{1|i}^{\text{kond}} = 10$, $w_{2|i}^{\text{kond}} = 10$, dan $w_{3|i}^{\text{kond}} = 20$.
   - (a) Hitung faktor skala $\lambda_i^{\text{act}}$ dan vektor bobot terskala ***Cluster*** $\mathbf{w}_i^{*,\text{Cluster}}$.
   - (b) Hitung ukuran klaster efektif $n_i^*$, faktor skala $\lambda_i^{\text{eff}}$, dan vektor bobot terskala ***ECluster*** $\mathbf{w}_i^{*,\text{ECluster}}$. Verifikasi bahwa $\sum_{j=1}^3 w_{j|i}^{*,\text{ECluster}} = n_i^* < 3$.
