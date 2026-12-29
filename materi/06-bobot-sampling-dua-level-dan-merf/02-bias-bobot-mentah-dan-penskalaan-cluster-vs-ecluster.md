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
> Dalam seluruh catatan Modul 6 ini, kita selalu menyebut nama deskriptifnya secara eksplisit: ***Scaled Weights: Cluster*** (jumlah bobot per sekolah $= n_i$) dan ***Scaled Weights: ECluster*** (jumlah bobot per sekolah $= n_i^*$).

---

### 1. Dua Kesalahan Memakai Bobot Mentah (`W_FSTUWT`) pada Model Dua Level

Pada Subtopik 6.1, kita melihat bahwa bobot siswa final PISA `W_FSTUWT` ($w_{ij}^{\text{final}} = w_i^{\text{sch}} w_{j|i}^{\text{kond}}$) dirancang untuk analisis satu level. Jika `W_FSTUWT` mentah langsung dimasukkan ke model multilevel dua level, timbul dua kesalahan yang berbeda (`mang-2021`, PDF hlm. 9 dan 33, `pfeffermann-1998`, PDF hlm. 2 dan 11):

1. **Kesalahan pencampuran level (mengabaikan bobot sekolah terpisah):**
   Jika peneliti hanya memasukkan `W_FSTUWT` di level siswa tanpa memasukkan bobot sekolah `W_NRASCHBWT` di level-2 (pendekatan *Only Student Weights*), ketimpangan peluang pemilihan sekolah pada tahap PPS tidak dikoreksi di level sekolah. Pada data PISA 2015 Jerman (`mang-2021`, Tabel 8, PDF hlm. 33):
   - Pada Model 1 (SAS), *Only Student Weights* menghasilkan $\hat{\beta}_0 = 506,42$ (hampir sama biasnya dengan *No Weights* $508,28$), padahal pendekatan yang memisahkan bobot sekolah (*Only School Weights*, *Scaled Weights: Cluster*, dan *Scaled Weights: ECluster*) seragam menghasilkan $\hat{\beta}_0 = 483,83$ (selisih lebih dari $22$ poin skor PISA).
   - Pada simulasi PISA (`mang-2021`, Tabel 5A dan 7A, PDF hlm. 18 sampai 19 dan 22 sampai 23), *coverage rate* selang kepercayaan $\beta_0$ untuk *Only Student Weights* jatuh hingga $0\%$.
2. **Kesalahan skala pada bobot level-1 (meski sudah dipisah menjadi $w_{j|i}^{\text{kond}}$):**
   Sekalipun bobot sudah dipisahkan menjadi bobot sekolah $w_i^{\text{sch}}$ dan bobot kondisional siswa $w_{j|i}^{\text{kond}} = w_{ij}^{\text{final}} / w_i^{\text{sch}}$, memasukkan $w_{j|i}^{\text{kond}}$ **tanpa penskalaan** (*unscaled*) tetap membuat komponen ragam ($\hat{\tau}^2$ dan $\hat{\sigma}^2$) bias ketika jumlah siswa sampel per sekolah $n_i$ tidak sangat besar (`pfeffermann-1998`, Tabel 2, PDF hlm. 11, `rabe-hesketh-2006`, Bagian 4.3.1, PDF hlm. 7 sampai 9).
   - Pada simulasi `pfeffermann-1998` (Tabel 2, PDF hlm. 11) dengan parameter ragam antar-klaster sebenarnya $\omega^2 = 0,20$ dan ukuran klaster kecil ($n_i = 9$), penduga *unscaled* membengkak terlalu tinggi menjadi $0,220$ sampai $0,261$.
   - Pada paket berbasis *weighted residual* seperti `lme4::lmer`, bobot masuk sebagai $\sigma^2 / w_{ij}$, sehingga skala `W_FSTUWT` mentah (`6,9` sampai `2.359`) membuat $\hat{\sigma}^2$ membengkak semu dan ICC jatuh mendekati nol (`../Analisis/scie/DECISIONS.md`, Bagian 6).

---

### 2. Dua Konsep Prasyarat Sebelum Penurunan

Agar penurunan di Bagian 3 mengalir tanpa istilah yang muncul mendadak, kita kunci dulu dua istilah berikut:

1. **Sampling level-1 non-informatif vs informatif (`pfeffermann-1998`, Bagian 5, PDF hlm. 7):**
   - **Non-informatif di level-1:** di dalam sebuah sekolah terpilih, peluang siswa ke-$j$ masuk sampel **tidak bergantung pada nilai skor respon atau galat $\epsilon_{ij}$-nya**. Ini sesuai desain PISA tahap 2 (siswa di dalam sekolah dipilih acak dengan peluang sama). Secara matematis, artinya meski kita mengetahui bobot $w_{j|i}^{\text{kond}}$ siswa tersebut, galatnya tetap menyebar normal $\epsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$ dengan $\operatorname{Var}(\epsilon_{ij}) = \sigma^2$.
   - **Informatif di level-1:** di dalam sekolah, peluang siswa terpilih berkaitan dengan skornya (misalnya siswa berskor tinggi sengaja lebih sering dipilih).
2. **Ukuran klaster semu (*apparent cluster size*), dilambangkan $w_{\cdot|i}$ (`rabe-hesketh-2006`, Bagian 4.3.1, PDF hlm. 8):**
   - Definisi: $w_{\cdot|i}$ adalah **jumlah seluruh bobot kondisional level-1 di dalam sekolah ke-$i$**:
     $$w_{\cdot|i} = \sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}$$
   - **Makna konkretnya:** ingat Sekolah 1 pada contoh Subtopik 6.1. Jumlah siswa sampel **aktual** di Sekolah 1 hanya **$n_1 = 4$ siswa**, tetapi bobot kondisional mentah mereka adalah $(50;\; 50;\; 62,5;\; 62,5)$ sehingga jumlahnya **$w_{\cdot|1} = 225$**.
   - Ketika rumus ML berbobot mengganti $n_1$ (ukuran klaster aktual) dengan $w_{\cdot|1}$ (jumlah bobot), rumus tersebut **menganggap seolah-olah Sekolah 1 memiliki $225$ siswa sampel**, padahal data yang benar-benar kita amati di sekolah itu hanya berasal dari **$4$ siswa**. Itulah mengapa $w_{\cdot|i}$ disebut **ukuran klaster semu** (*apparent cluster size*).

---

### 3. Penurunan Baris demi Baris: Mengapa Ukuran Klaster Semu Membuat $\hat{\tau}^2$ Bias

Kita ikuti penurunan analitik `rabe-hesketh-2006` (Bagian 4.3.1, Persamaan 6 sampai 9, PDF hlm. 7 sampai 9) pada kasus paling sederhana agar akar masalahnya terlihat jelas. Pertimbangkan model *random intercept* kosong dengan ukuran klaster seimbang $n_i = n^{(1)}$ dan seluruh $m$ sekolah teramati (fokus murni pada pengaruh bobot level-1):

$$y_{ij} = \beta_0 + b_i + \epsilon_{ij}, \qquad b_i \sim \mathcal{N}(0, \tau^2), \qquad \epsilon_{ij} \sim \mathcal{N}(0, \sigma^2)$$

dengan $y_{ij} \in \mathbb{R}$ skor siswa ke-$j$ di sekolah ke-$i$, $\beta_0 \in \mathbb{R}$ intersep populasi, $b_i \in \mathbb{R}$ *random intercept* sekolah dengan ragam $\tau^2 > 0$, dan $\epsilon_{ij} \in \mathbb{R}$ galat siswa yang saling independen dengan ragam $\sigma^2 > 0$ (independen terhadap $b_i$).

#### 3.1. Kasus Pembanding: Rumus ML Tanpa Bobot (Mengapa Konsisten?)

Pada model seimbang tanpa bobot, penduga *maximum likelihood* (ML) untuk $\beta_0$, $\sigma^2$, dan $\tau^2$ adalah (`rabe-hesketh-2006`, Persamaan 6 sampai 8, PDF hlm. 8):

$$
\begin{aligned}
\hat{\beta}_0 &= \bar{y}_{\cdot\cdot} \\
\hat{\sigma}^2 &= \frac{\sum_{i=1}^{m} \sum_{j=1}^{n^{(1)}} (y_{ij} - \bar{y}_{i\cdot})^2}{m(n^{(1)} - 1)} \\
\hat{\tau}^2 &= \frac{1}{m} \sum_{i=1}^{m} (\bar{y}_{i\cdot} - \bar{y}_{\cdot\cdot})^2 - \frac{\hat{\sigma}^2}{n^{(1)}}
\end{aligned}
$$

**Mengapa rumus $\hat{\tau}^2$ harus dikurangi $\hat{\sigma}^2 / n^{(1)}$?**
Karena rata-rata sekolah $\bar{y}_{i\cdot} = \beta_0 + b_i + \bar{\epsilon}_{i\cdot}$ masih membawa rata-rata galat siswa $\bar{\epsilon}_{i\cdot} = \frac{1}{n^{(1)}} \sum_{j=1}^{n^{(1)}} \epsilon_{ij}$. Hitung ragam dari $\bar{y}_{i\cdot}$:

$$
\begin{aligned}
\operatorname{Var}(\bar{y}_{i\cdot}) &= \operatorname{Var}(\beta_0 + b_i + \bar{\epsilon}_{i\cdot}) \\
&= \operatorname{Var}(b_i) + \operatorname{Var}(\bar{\epsilon}_{i\cdot}) && \text{\footnotesize[Sifat: } \beta_0 \text{ konstanta, serta } b_i \text{ dan } \bar{\epsilon}_{i\cdot} \text{ independen]} \\
&= \tau^2 + \frac{\sigma^2}{n^{(1)}} && \text{\footnotesize[Sifat: } \operatorname{Var}(\bar{\epsilon}_{i\cdot}) = \frac{1}{(n^{(1)})^2} \sum_{j=1}^{n^{(1)}} \sigma^2 = \frac{\sigma^2}{n^{(1)}}\text{\footnotesize]}
\end{aligned}
$$

Jadi suku pertama $\frac{1}{m}\sum_{i=1}^m (\bar{y}_{i\cdot} - \bar{y}_{\cdot\cdot})^2$ rata-rata bernilai $\tau^2 + \frac{\sigma^2}{n^{(1)}}$ (untuk $m$ besar). Ketika kita mengurangkan suku kedua $-\frac{\hat{\sigma}^2}{n^{(1)}}$, komponen $\frac{\sigma^2}{n^{(1)}}$ tepat saling meniadakan sehingga yang tersisa murni $\tau^2$.

#### 3.2. Rumus ML Berbobot Level-1 (Saat $n^{(1)}$ Diganti $w_{\cdot|i}$)

Sekarang kita masukkan bobot kondisional $w_{j|i}$ (singkatan dari $w_{j|i}^{\text{kond}}$). Dalam rumus ML berbobot, setiap penjumlahan terhadap siswa $\sum_{j=1}^{n^{(1)}} (\cdot)$ diganti dengan $\sum_{j=1}^{n^{(1)}} w_{j|i}(\cdot)$, dan setiap kemunculan ukuran klaster $n^{(1)}$ diganti dengan jumlah bobotnya, yaitu ukuran klaster semu $w_{\cdot|i} = \sum_{j=1}^{n^{(1)}} w_{j|i}$. (Untuk menyederhanakan aljabar, misalkan $w_{\cdot|i}$ sama di tiap sekolah.)

Rata-rata sekolah berbobot serta penduga komponen ragam berbobotnya adalah:

$$
\begin{aligned}
\bar{y}_{i\cdot}^{(w)} &= \frac{\sum_{j=1}^{n^{(1)}} w_{j|i} \, y_{ij}}{w_{\cdot|i}} = \beta_0 + b_i + \bar{\epsilon}_{i\cdot}^{(w)}, \qquad \text{dengan } \bar{\epsilon}_{i\cdot}^{(w)} = \frac{\sum_{j=1}^{n^{(1)}} w_{j|i} \, \epsilon_{ij}}{w_{\cdot|i}} \\
\hat{\sigma}_w^2 &= \frac{\sum_{i=1}^{m} \sum_{j=1}^{n^{(1)}} w_{j|i} \left(y_{ij} - \bar{y}_{i\cdot}^{(w)}\right)^2}{m\left(w_{\cdot|i} - 1\right)} \\
\hat{\tau}_w^2 &= \underbrace{\frac{1}{m} \sum_{i=1}^{m} \left(\bar{y}_{i\cdot}^{(w)} - \bar{y}_{\cdot\cdot}^{(w)}\right)^2}_{\text{Suku pertama}} \;-\; \underbrace{\frac{\hat{\sigma}_w^2}{w_{\cdot|i}}}_{\text{Suku pengurang}}
\end{aligned}
$$

#### 3.3. Cek Keseimbangan Suku Pertama dan Suku Pengurang pada $\hat{\tau}_w^2$

Di bawah sampling level-1 non-informatif ($\operatorname{Var}(\epsilon_{ij}) = \sigma^2$), hitung ragam dari rata-rata sekolah berbobot $\bar{y}_{i\cdot}^{(w)} = \beta_0 + b_i + \bar{\epsilon}_{i\cdot}^{(w)}$:

$$
\begin{aligned}
\operatorname{Var}\!\left(\bar{y}_{i\cdot}^{(w)}\right) &= \operatorname{Var}(b_i) + \operatorname{Var}\!\left(\frac{1}{w_{\cdot|i}} \sum_{j=1}^{n^{(1)}} w_{j|i} \, \epsilon_{ij}\right) && \text{\footnotesize[Sifat: } b_i \text{ dan } \epsilon_{ij} \text{ independen]} \\
&= \tau^2 + \frac{1}{w_{\cdot|i}^2} \sum_{j=1}^{n^{(1)}} w_{j|i}^2 \operatorname{Var}(\epsilon_{ij}) && \text{\footnotesize[Sifat: } \operatorname{Var}\!\left(\sum a_j \epsilon_{ij}\right) = \sum a_j^2 \operatorname{Var}(\epsilon_{ij})\text{\footnotesize]} \\
&= \tau^2 + \frac{\sum_{j=1}^{n^{(1)}} w_{j|i}^2}{w_{\cdot|i}^2} \, \sigma^2 \\
&= \tau^2 + \left(\frac{\sum_{j=1}^{n^{(1)}} w_{j|i}^2}{w_{\cdot|i}}\right) \frac{\sigma^2}{w_{\cdot|i}} && \text{\footnotesize[Sifat: pecah } \frac{1}{w_{\cdot|i}^2} = \frac{1}{w_{\cdot|i}} \cdot \frac{1}{w_{\cdot|i}}\text{\footnotesize]}
\end{aligned}
$$

Supaya mudah dibandingkan dengan suku pengurang $\dfrac{\hat{\sigma}_w^2}{w_{\cdot|i}}$, kita beri nama faktor dalam kurung tersebut sebagai **$H_i$** (`rabe-hesketh-2006`, Bagian 4.3.1, Persamaan 9, PDF hlm. 8):

$$H_i \equiv \frac{\sum_{j=1}^{n^{(1)}} w_{j|i}^2}{w_{\cdot|i}}, \qquad H = \frac{1}{m} \sum_{i=1}^{m} H_i$$

Maka untuk $m$ besar, nilai harapan dari $\hat{\tau}_w^2$ adalah:

$$\mathbb{E}\!\left[\hat{\tau}_w^2\right] \approx \underbrace{\left(\tau^2 + H \cdot \frac{\sigma^2}{w_{\cdot|i}}\right)}_{\text{Nilai harapan suku pertama}} \;-\; \underbrace{\left(1 \cdot \frac{\mathbb{E}[\hat{\sigma}_w^2]}{w_{\cdot|i}}\right)}_{\text{Suku pengurang}}$$

**Sekarang akar masalahnya terlihat gamblang dalam satu baris:**
- **Kondisi ideal:** agar kontribusi galat siswa habis dikurangkan dan menyisakan $\tau^2$ murni, kita membutuhkan **$H = 1$** (sehingga $+1 \cdot \frac{\sigma^2}{w_{\cdot|i}}$ dikurangi $1 \cdot \frac{\hat{\sigma}_w^2}{w_{\cdot|i}}$ menjadi nol).
- **Apa yang terjadi saat bobot level-1 TIDAK diskalakan?** Jika bobot mentah tiap siswa sekitar $w_{j|i} = 50$, maka $H_i \approx \frac{4 \times 50^2}{4 \times 50} = 50$! Akibatnya:
  - Suku pertama membawa tambahan ragam galat siswa sebesar **$+50 \cdot \dfrac{\sigma^2}{w_{\cdot|i}}$**.
  - Namun suku pengurang hanya membuang **$-1 \cdot \dfrac{\hat{\sigma}_w^2}{w_{\cdot|i}}$** (karena rumus mengira ada $w_{\cdot|i} = 200$ siswa, bukan $4$ siswa).
  - Sisa **$+49 \cdot \dfrac{\sigma^2}{w_{\cdot|i}}$** tidak terkurangkan dan langsung **menambah $\hat{\tau}_w^2$ menjadi terlalu tinggi**, sementara pada $\hat{\sigma}_w^2$ penyebut $(w_{\cdot|i} - 1)$ yang terlalu besar membuat $\hat{\sigma}_w^2$ menjadi terlalu rendah (`rabe-hesketh-2006`, PDF hlm. 8 sampai 9).

#### 3.4. Mengapa Penskalaan Bobot Level-2 Tidak Mengubah Hasil, Sedangkan Level-1 Mengubah?

- **Bobot level-2 (sekolah, $w_i^{\text{sch}}$):** Pada penjumlahan berbobot antar-sekolah, jika seluruh bobot sekolah dikalikan satu konstanta $c > 0$ (menjadi $c w_i^{\text{sch}}$), konstanta $c$ muncul seragam di pembilang dan penyebut seluruh persamaan estimasi (sama seperti pada rata-rata berbobot $\frac{\sum (c w_i) x_i}{\sum (c w_i)} = \frac{\sum w_i x_i}{\sum w_i}$) sehingga langsung habis dibagi. Oleh karena itu, menskalakan bobot sekolah **tidak mengubah** penduga $(\hat{\boldsymbol{\beta}}, \hat{\tau}^2, \hat{\sigma}^2)$ sama sekali (`pfeffermann-1998`, Bagian 5, PDF hlm. 7, `rabe-hesketh-2006`, Bagian 4.3.1, PDF hlm. 8). *(Bukti formalnya melalui turunan log-pseudolikelihood akan dibahas di Subtopik 6.3.)*
- **Bobot level-1 (siswa, $w_{j|i}^{\text{kond}}$):** Sebaliknya, jika bobot siswa di sekolah ke-$i$ dikalikan konstanta $\lambda_i > 0$ (menjadi $w_{j|i}^* = \lambda_i w_{j|i}^{\text{kond}}$), maka ukuran klaster semu berubah menjadi $\lambda_i w_{\cdot|i}$ dan konstanta $H_i$ berubah menjadi $\lambda_i H_i$. Perubahan $H_i$ ini langsung mengubah besar pengurang pada $\hat{\tau}_w^2$ dan penyebut pada $\hat{\sigma}_w^2$.

---

### 4. Dua Metode Penskalaan Bobot Level-1: *ECluster* vs *Cluster*

Karena mengalikan bobot kondisional siswa dengan faktor skala per sekolah $\lambda_i > 0$ ($w_{j|i}^* = \lambda_i w_{j|i}^{\text{kond}}$) langsung mengatur nilai $H_i^*$ dan $w_{\cdot|i}^*$, terdapat dua pilihan $\lambda_i$ yang diusulkan oleh `pfeffermann-1998` (Bagian 5, PDF hlm. 8) dan `rabe-hesketh-2006` (Bagian 4.3.2, PDF hlm. 9 sampai 10):

#### 4.1. *Scaled Weights: ECluster* (*Effective Cluster Size*)

**Idenya:** pilih $\lambda_i$ sedemikian rupa sehingga syarat ideal **$H_i^* = 1$** terpenuhi secara eksak!

$$
\begin{aligned}
H_i^* &= \frac{\sum_{j=1}^{n_i} \left(\lambda_i w_{j|i}^{\text{kond}}\right)^2}{\sum_{j=1}^{n_i} \left(\lambda_i w_{j|i}^{\text{kond}}\right)} = 1 \\
\frac{\lambda_i^2 \sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2}{\lambda_i \sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}} &= 1 && \text{\footnotesize[Sifat: konstanta } \lambda_i > 0 \text{ keluar dari tanda jumlah]} \\
\lambda_i \frac{\sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2}{\sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}} &= 1 && \text{\footnotesize[Sifat: pembatalan } \lambda_i^2 / \lambda_i = \lambda_i\text{\footnotesize]} \\
\lambda_i^{\text{eff}} &= \frac{\sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}}{\sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2}
\end{aligned}
$$

Substitusikan $\lambda_i^{\text{eff}}$ ke $w_{j|i}^* = \lambda_i^{\text{eff}} w_{j|i}^{\text{kond}}$ untuk memperoleh rumus ***Scaled Weights: ECluster***:

$$w_{j|i}^{*,\text{ECluster}} = w_{j|i}^{\text{kond}} \cdot \frac{\sum_{k=1}^{n_i} w_{k|i}^{\text{kond}}}{\sum_{k=1}^{n_i} \left(w_{k|i}^{\text{kond}}\right)^2}$$

Cek jumlah bobot terskala di dalam sekolah ke-$i$:

$$\sum_{j=1}^{n_i} w_{j|i}^{*,\text{ECluster}} = \frac{\left(\sum_{j=1}^{n_i} w_{j|i}^{\text{kond}}\right)^2}{\sum_{j=1}^{n_i} \left(w_{j|i}^{\text{kond}}\right)^2} = n_i^* = \frac{n_i}{\text{DEFF}_{w,i}} \le n_i$$

Jumlahnya tepat sama dengan **ukuran sampel efektif klaster** (*effective cluster size*) $n_i^*$ (ketaksamaan $n_i^* \le n_i$ dijamin oleh ketaksamaan Cauchy-Schwarz).

#### 4.2. *Scaled Weights: Cluster* (*Actual Cluster Size*)

**Idenya:** pilih $\lambda_i$ agar jumlah bobot terskala di sekolah ke-$i$ tepat kembali sama dengan **jumlah siswa sampel aktual** $n_i$ (`pfeffermann-1998`, Bagian 5, PDF hlm. 8, `rabe-hesketh-2006`, Bagian 4.3.2b, PDF hlm. 9, `mang-2021`, PDF hlm. 10):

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

#### 4.3. Kapan *Cluster* dan *ECluster* Identik, dan Kapan Salah Satunya Lebih Baik?

1. **Kapan keduanya identik?** Jika seluruh siswa di dalam sekolah ke-$i$ memiliki bobot kondisional yang sama persis ($w_{1|i}^{\text{kond}} = \dots = w_{n_i|i}^{\text{kond}} = c > 0$, artinya tidak ada variasi $f_{2ij}$ di dalam sekolah):
   - *Cluster*: $\lambda_i^{\text{act}} = \dfrac{n_i}{n_i c} = \dfrac{1}{c} \implies w_{j|i}^{*,\text{Cluster}} = c \cdot \dfrac{1}{c} = 1$.
   - *ECluster*: $\lambda_i^{\text{eff}} = \dfrac{n_i c}{n_i c^2} = \dfrac{1}{c} \implies w_{j|i}^{*,\text{ECluster}} = c \cdot \dfrac{1}{c} = 1$.

   Keduanya mereduksi seluruh bobot level-1 menjadi tepat **$1$** (sama dengan pendekatan *Only School Weights*). Ini menjelaskan mengapa pada Tabel 8 `mang-2021` (PDF hlm. 33) hasil SAS untuk *Only School Weights*, *Cluster*, dan *ECluster* identik hingga dua desimal ($\hat{\beta}_0 = 483,83$, $\hat{\sigma}^2 = 5.323,60$, $\hat{\tau}^2 = 4.042,81$).
2. **Representasi matriks dan sifatnya:** Untuk sekolah ke-$i$ dengan $n_i = 4$ siswa, $\mathbf{W}_i^{*,\text{Cluster}} = \lambda_i^{\text{act}} \mathbf{W}_i^{(1)}$ dan $\mathbf{W}_i^{*,\text{ECluster}} = \lambda_i^{\text{eff}} \mathbf{W}_i^{(1)}$. Karena $\mathbf{W}_i^{(1)}$ simetris definit positif (Subtopik 6.1) dan faktor skalanya positif, keduanya tetap **simetris definit positif** dengan $\operatorname{tr}(\mathbf{W}_i^{*,\text{Cluster}}) = n_i$ dan $\operatorname{tr}(\mathbf{W}_i^{*,\text{ECluster}}) = n_i^* \le n_i$.
3. **Kapan memilih *Cluster* vs *ECluster*?**
   - Saat sampling level-1 **non-informatif** (sesuai desain PISA), *ECluster* secara eksak membuat $H_i^* = 1$, dan dalam simulasi `pfeffermann-1998` (Tabel 2, PDF hlm. 11) *Cluster* maupun *ECluster* memberi hasil yang hampir identik.
   - Saat sampling level-1 **informatif** dengan klaster kecil ($n_i = 9$), `pfeffermann-1998` (PDF hlm. 11) dan `rabe-hesketh-2006` (Bagian 4.3.2b, PDF hlm. 10) menunjukkan *ECluster* cenderung mengoreksi berlebihan ($\hat{\omega}^2 = 0,137$ dibanding nilai sebenarnya $0,200$), sehingga ***Cluster* lebih stabil** ($\hat{\omega}^2 = 0,169$) dan menjadi baku pada `EdSurvey` untuk PISA (`nguyen-kelley-2018`, PDF hlm. 2).

---

### 5. Contoh Numerik Mini Terverifikasi

Kita lanjutkan bobot kondisional Sekolah 1 dan Sekolah 4 ($n_1 = n_4 = 4$) dari Subtopik 6.1:
- **Sekolah 1:** $\mathbf{w}_1^{\text{kond}} = (50,00;\; 50,00;\; 62,50;\; 62,50)^\top$.
- **Sekolah 4:** $\mathbf{w}_4^{\text{kond}} = (12,50;\; 12,50;\; 12,50;\; 15,00)^\top$.

#### Langkah 1: Hitung jumlah bobot ($w_{\cdot|1}$) dan jumlah kuadrat bobot ($S_{2,1}$) Sekolah 1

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

#### Langkah 3: Cek Keseimbangan $H_i / w_{\cdot|i}$ vs $1 / w_{\cdot|i}$ (Sekolah 1 dan Sekolah 4)

Dengan langkah identik untuk Sekolah 4 ($w_{\cdot|4} = 52,50$, $S_{2,4} = 693,75$, $\lambda_4^{\text{act}} = 0,076190$, $\lambda_4^{\text{eff}} = 0,075676$, $n_4^* = 3,9730$), kita bandingkan tambahan ragam galat siswa di suku pertama $\hat{\tau}_w^2$ ($H_i / w_{\cdot|i}$) terhadap suku pengurang ML ($1 / w_{\cdot|i}$):

| Metode Bobot Level-1 | Sekolah | Ukuran Klaster Semu ($w_{\cdot\lvert i}$) | Konstanta $H_i$ | Tambahan Galat Siswa ($H_i / w_{\cdot\lvert i}$) | Pengurang ML ($1 / w_{\cdot\lvert i}$) | Sisa Bias pada $\hat{\tau}_w^2$ |
|---|---|---:|---:|---:|---:|---:|
| *Unscaled* ($w_{j\lvert i}^{\text{kond}}$) | Sekolah 1 | $225,0000$ | $56,9444$ | $0,2531\,\sigma^2$ | $0,0044\,\hat{\sigma}_w^2$ | **$+0,2486\,\sigma^2$ (besar)** |
| *Scaled: Cluster* | Sekolah 1 | $4,0000$ | $1,0123$ | $0,2531\,\sigma^2$ | $0,2500\,\hat{\sigma}_w^2$ | $+0,0031\,\sigma^2$ (sangat kecil) |
| *Scaled: ECluster* | Sekolah 1 | $3,9512$ | **$1,0000$** | $0,2531\,\sigma^2$ | $0,2531\,\hat{\sigma}_w^2$ | **$0,0000$ (nol eksak)** |
| *Unscaled* ($w_{j\lvert i}^{\text{kond}}$) | Sekolah 4 | $52,5000$ | $13,2143$ | $0,2517\,\sigma^2$ | $0,0190\,\hat{\sigma}_w^2$ | **$+0,2327\,\sigma^2$ (besar)** |
| *Scaled: Cluster* | Sekolah 4 | $4,0000$ | $1,0068$ | $0,2517\,\sigma^2$ | $0,2500\,\hat{\sigma}_w^2$ | $+0,0017\,\sigma^2$ (sangat kecil) |
| *Scaled: ECluster* | Sekolah 4 | $3,9730$ | **$1,0000$** | $0,2517\,\sigma^2$ | $0,2517\,\hat{\sigma}_w^2$ | **$0,0000$ (nol eksak)** |

Pada *Unscaled*, hampir seluruh $0,25\,\sigma^2$ tidak terkurangkan dan menjadi bias positif pada $\hat{\tau}_w^2$ karena $H_i \gg 1$. Penskalaan *Cluster* menekan sisa bias hingga nyaris nol, sedangkan *ECluster* menghilangkannya secara eksak ($H_i = 1,0000$).

---

### 6. Koneksi Langsung ke Skripsi PISA 2025

1. **Desain spesifikasi bobot W0 sampai W4 (`../Analisis/scie/DECISIONS.md`, Bagian 6 dan Revisi 28 Des 2026):**
   - Tahap 3 (`03_pv_bobot/run.R`) membandingkan W0 (tanpa bobot), W1 (bobot siswa), W2 (bobot sekolah), dan W3 (bobot dua level terskala *Cluster*).
   - Spesifikasi sensitivitas **W4 (*Scaled Weights: ECluster*)** dijalankan pada Tahap 4 bersama implementasi bobot dua level pada MERF untuk memeriksa ketahanan hasil terhadap pilihan penskalaan level-1.
2. **Normalisasi bobot pada `lmer` (`../Analisis/scie/DECISIONS.md`, Bagian 6):**
   - Karena `lmer` memperlakukan `weights` sebagai presisi relatif ($\sigma^2 / w$), skala `W_FSTUWT` mentah menggelembungkan $\hat{\sigma}^2$ dan menjatuhkan ICC mendekati nol. Membagi bobot dengan rata-ratanya menormalkan skala $\hat{\sigma}^2$ tanpa mengubah koefisien *fixed effects* maupun $\hat{\tau}^2$.
3. **Beda `WeMix` (`cWeights = FALSE`) vs spesifikasi terskala (*Cluster*):**
   - `WeMix::mix(..., weights = c("W_FSTUWT", "W_NRASCHBWT"), cWeights = FALSE)` memakai bobot kondisional tanpa penskalaan per klaster (`../Analisis/scie/DECISIONS.md`, Bagian 4). Untuk memakai *Cluster* atau *ECluster* di `WeMix`, bobot terskala $w_{j|i}^*$ harus dihitung terlebih dahulu di luar fungsi lalu dipanggil dengan `cWeights = TRUE`.

---

### Latihan Cek Pemahaman

1. **Konseptual & Aljabar:** Misalkan di sebuah sekolah kecil PISA ($n_i = 15$ siswa), seluruh siswa yang terpilih hadir mengikuti tes sehingga tidak ada variasi faktor *non-response* siswa di dalam sekolah ($f_{2ij} = 1$ untuk semua $j = 1, \dots, 15$) dan bobot kondisional mentah tiap siswa adalah $w_{j|i}^{\text{kond}} = 8,00$.
   - (a) Berapakah bobot terskala *Cluster* ($w_{j|i}^{*,\text{Cluster}}$) dan *ECluster* ($w_{j|i}^{*,\text{ECluster}}$) untuk tiap siswa di sekolah tersebut?
   - (b) Jika seluruh sekolah di dalam sampel memiliki sifat seperti itu, mengapa pendekatan *Only School Weights*, *Scaled Weights: Cluster*, dan *Scaled Weights: ECluster* akan menghasilkan penduga yang identik?
2. **Hitung Mini:** Pada sebuah sekolah terpilih dengan $n_i = 3$ siswa, diketahui bobot kondisional mentah berturut-turut adalah $w_{1|i}^{\text{kond}} = 10$, $w_{2|i}^{\text{kond}} = 10$, dan $w_{3|i}^{\text{kond}} = 20$.
   - (a) Hitung faktor skala $\lambda_i^{\text{act}}$ dan vektor bobot terskala ***Cluster*** $\mathbf{w}_i^{*,\text{Cluster}}$.
   - (b) Hitung ukuran klaster efektif $n_i^*$, faktor skala $\lambda_i^{\text{eff}}$, dan vektor bobot terskala ***ECluster*** $\mathbf{w}_i^{*,\text{ECluster}}$. Verifikasi bahwa $\sum_{j=1}^3 w_{j|i}^{*,\text{ECluster}} = n_i^* < 3$.
