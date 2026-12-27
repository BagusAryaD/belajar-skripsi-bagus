# Modul 3.2: Bagging dan Random Forest Regresi

## Reduksi Ragam, Pemilihan Acak Prediktor, dan Batas Galat Generalisasi

**Sumber utama:** `breiman-2001` (*Random Forests*, Machine Learning 45(1), 5–32), Bagian 11 sampai 12, hlm. PDF 21 sampai 23 (hlm. artikel 25 sampai 27), didampingi `hastie-2009` (*The Elements of Statistical Learning*, ed. ke-2), Bab 15 Bagian 15.1 sampai 15.3, hlm. PDF 606 sampai 608 dan 611 (hlm. buku 587 sampai 589 dan 592).

---

### 1. Definisi Formal *Bagging* dan *Random Forest* Regresi

Pada Subtopik 3.1, kita melihat bahwa satu pohon CART regresi yang tumbuh dalam memiliki bias relatif kecil (mampu menangkap hubungan non-linear dan interaksi antar variabel), tetapi memiliki **ragam yang sangat tinggi (*high variance*)** akibat sifat hierarkisnya.

Gagasan dasar ***bagging*** (*bootstrap aggregation*) adalah memasang model yang sama pada $B$ sampel *bootstrap* (masing-masing berukuran $N$, ditarik secara acak dengan pengembalian dari data latih), lalu merata-ratakan seluruh prediksinya (`hastie-2009`, Bab 15 Bagian 15.1 dan 15.2, hlm. PDF 606 sampai 607). ***Random forest*** (`breiman-2001`, Bagian 11, hlm. PDF 21 sampai 22, serta `hastie-2009`, Bagian 15.2, hlm. PDF 607 sampai 608) memodifikasi *bagging* secara substansial dengan menambahkan **pemilihan acak subhimpunan variabel prediktor** pada setiap *split* agar pohon-pohon yang terbentuk saling didekorelasikan (*de-correlated trees*).

Secara formal, untuk sebuah titik prediktor $\mathbf{x} \in \mathbb{R}^{p \times 1}$, misalkan kita menumbuhkan $B$ pohon regresi $\{T(\mathbf{x}; \Theta_b)\}_{b=1}^{B}$ (atau dalam notasi `breiman-2001`, $\{h(\mathbf{x}, \Theta_k)\}_{k=1}^{B}$). Prediktor ***random forest* regresi** didefinisikan sebagai rata-rata prediksi seluruh $B$ pohon (`hastie-2009`, Bab 15 Bagian 15.2, Persamaan 15.2, hlm. PDF 608, dan `breiman-2001`, Bagian 11, hlm. PDF 22):

$$
\hat{f}_{\text{rf}}^{B}(\mathbf{x}) = \frac{1}{B} \sum_{b=1}^{B} T(\mathbf{x}; \Theta_b)
$$

dengan arti simbol dan dimensi:
- $\mathbf{x} \in \mathbb{R}^{p \times 1}$: vektor nilai variabel penjelas untuk satu amatan yang akan diprediksi.
- $B \in \mathbb{N}$: banyaknya pohon di dalam hutan (*ensemble size*).
- $\Theta_b$: vektor acak ke-$b$ yang mengkarakterisasi pohon ke-$b$ (meliputi sampel *bootstrap* yang terpilih, subhimpunan acak variabel kandidat di setiap *node*, *split point*, dan konstanta di setiap *leaf node*). Vektor $\Theta_1, \dots, \Theta_B$ berdistribusi identik dan saling independen (i.i.d.) bersyarat pada data latih (`breiman-2001`, hlm. PDF 21, dan `hastie-2009`, hlm. PDF 608).
- $T(\mathbf{x}; \Theta_b) \in \mathbb{R}$: prediksi skalar dari pohon regresi ke-$b$ pada titik $\mathbf{x}$.
- $\hat{f}_{\text{rf}}^{B}(\mathbf{x}) \in \mathbb{R}$: prediksi skalar ansambel *random forest* dari $B$ pohon.

#### Ilustrasi Eksplisit Vektor Prediksi dan Matriks Kovarians Antar Pohon

Pada satu titik tetap $\mathbf{x}$, kumpulkan prediksi dari $B = 3$ pohon ke dalam vektor kolom $\mathbf{t}(\mathbf{x}) \in \mathbb{R}^{3 \times 1}$ dan vektor bobot rata-rata $\mathbf{w} \in \mathbb{R}^{3 \times 1}$:

$$
\mathbf{t}(\mathbf{x}) = \begin{bmatrix}
T_1(\mathbf{x}) \\
T_2(\mathbf{x}) \\
T_3(\mathbf{x})
\end{bmatrix}_{3 \times 1},
\qquad
\mathbf{w} = \begin{bmatrix}
1/3 \\
1/3 \\
1/3
\end{bmatrix}_{3 \times 1},
\qquad
\hat{f}_{\text{rf}}^{3}(\mathbf{x}) = \mathbf{w}^\top \mathbf{t}(\mathbf{x}) = \frac{1}{3}\left(T_1(\mathbf{x}) + T_2(\mathbf{x}) + T_3(\mathbf{x})\right)
$$

Karena setiap pohon dibangkitkan oleh mekanisme acak yang identik namun berbagi data latih yang sama, setiap pohon memiliki ragam yang sama $\operatorname{Var}(T_b(\mathbf{x})) = \sigma^2 > 0$ dan korelasi berpasangan yang sama $\operatorname{Corr}(T_b(\mathbf{x}), T_{b'}(\mathbf{x})) = \rho$ untuk $b \neq b'$, sehingga $\operatorname{Cov}(T_b(\mathbf{x}), T_{b'}(\mathbf{x})) = \rho \sigma^2$. Untuk $B = 3$, matriks kovarians $\boldsymbol{\Sigma}_T = \operatorname{Cov}(\mathbf{t}(\mathbf{x})) \in \mathbb{R}^{3 \times 3}$ berbentuk:

$$
\boldsymbol{\Sigma}_T = \begin{bmatrix}
\sigma^2 & \rho\sigma^2 & \rho\sigma^2 \\
\rho\sigma^2 & \sigma^2 & \rho\sigma^2 \\
\rho\sigma^2 & \rho\sigma^2 & \sigma^2
\end{bmatrix}_{3 \times 3}
= \sigma^2 \left[(1 - \rho)\mathbf{I}_3 + \rho \mathbf{1}_3 \mathbf{1}_3^\top\right]
$$

**Asal-usul sifat matriks $\boldsymbol{\Sigma}_T$:** sebagai matriks kovarians dari vektor acak $\mathbf{t}(\mathbf{x})$, $\boldsymbol{\Sigma}_T$ selalu **simetris** ($\boldsymbol{\Sigma}_T^\top = \boldsymbol{\Sigma}_T$) dan **positif semidefinit** ($\mathbf{a}^\top \boldsymbol{\Sigma}_T \mathbf{a} = \operatorname{Var}(\mathbf{a}^\top \mathbf{t}(\mathbf{x})) \ge 0$ untuk semua $\mathbf{a} \in \mathbb{R}^{B}$). Pada *bagging* dan *random forest*, karena pohon-pohon dilatih pada data latih yang sama, korelasi berpasangannya bernilai tak negatif ($0 \le \rho \le 1$).

---

### 2. Penurunan Matematis Reduksi Ragam dan Batas Galat Generalisasi

#### 2.1. Mengapa Bias Rata-Rata Pohon Sama dengan Bias Satu Pohon

Karena $T_1(\mathbf{x}), \dots, T_B(\mathbf{x})$ berdistribusi identik (*identically distributed*, i.d.), maka $\mathbb{E}[T_b(\mathbf{x})] = \mu_T(\mathbf{x})$ untuk seluruh $b = 1, \dots, B$. Ambil nilai ekspektasi dari rata-rata ansambel:

$$
\begin{aligned}
\mathbb{E}\!\left[\hat{f}_{\text{rf}}^{B}(\mathbf{x})\right]
&= \mathbb{E}\!\left[\frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})\right] \\
&= \frac{1}{B} \sum_{b=1}^{B} \mathbb{E}\!\left[T_b(\mathbf{x})\right] && \text{(sifat linearitas ekspektasi: } \mathbb{E}[\textstyle\sum a_b U_b] = \sum a_b \mathbb{E}[U_b] \text{)} \\
&= \frac{1}{B} \cdot B \, \mu_T(\mathbf{x}) = \mu_T(\mathbf{x}) = \mathbb{E}\!\left[T_1(\mathbf{x})\right] && \text{(karena } T_b(\mathbf{x}) \text{ berdistribusi identik)}
\end{aligned}
$$

Artinya, merata-ratakan $B$ pohon **tidak mengurangi bias** dibandingkan satu pohon tunggal (`hastie-2009`, Bab 15 Bagian 15.2, hlm. PDF 607). Itulah sebabnya pohon di dalam *bagging* dan *random forest* dibiarkan tumbuh dalam tanpa *pruning* (bias sudah kecil sejak awal), lalu perbaikan akurasi dicapai melalui **reduksi ragam**.

#### 2.2. Penurunan Rumus Ragam $B$ Pohon Berkorelasi (`hastie-2009`, Persamaan 15.1)

Kita hitung $\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})\right)$ langkah demi langkah menggunakan sifat ragam kombinasi linear variabel acak:

$$
\begin{aligned}
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})\right)
&= \frac{1}{B^2} \operatorname{Var}\!\left(\sum_{b=1}^{B} T_b(\mathbf{x})\right) && \text{(sifat skala ragam: } \operatorname{Var}(a U) = a^2 \operatorname{Var}(U) \text{)} \\
&= \frac{1}{B^2} \left[ \sum_{b=1}^{B} \operatorname{Var}\!\left(T_b(\mathbf{x})\right) + \sum_{b=1}^{B} \sum_{\substack{b'=1 \\ b' \neq b}}^{B} \operatorname{Cov}\!\left(T_b(\mathbf{x}), T_{b'}(\mathbf{x})\right) \right] && \text{(sifat ragam jumlah variabel acak)} \\
&= \frac{1}{B^2} \left[ \sum_{b=1}^{B} \sigma^2 + \sum_{b=1}^{B} \sum_{\substack{b'=1 \\ b' \neq b}}^{B} \rho \sigma^2 \right] && \text{(substitusi } \operatorname{Var} = \sigma^2 \text{ dan } \operatorname{Cov} = \rho\sigma^2 \text{)}
\end{aligned}
$$

Perhatikan banyaknya suku di dalam kurung siku:
- Jumlah suku diagonal ($b = b'$) adalah $B$.
- Jumlah pasangan luar diagonal ($b \neq b'$) adalah $B(B - 1)$.

Substitusikan kedua jumlah tersebut:

$$
\begin{aligned}
\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})\right)
&= \frac{1}{B^2} \left[ B\sigma^2 + B(B - 1)\rho\sigma^2 \right] \\
&= \frac{\sigma^2}{B} + \frac{B - 1}{B}\rho\sigma^2 \\
&= \frac{\sigma^2}{B} + \left(1 - \frac{1}{B}\right)\rho\sigma^2 \\
&= \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2
\end{aligned}
$$

Ini adalah **Persamaan (15.1)** pada `hastie-2009` (Bab 15 Bagian 15.2, hlm. PDF 607). Rumus yang sama dapat diperoleh langsung dari bentuk matriks $\mathbf{w}^\top \boldsymbol{\Sigma}_T \mathbf{w}$ dengan $\mathbf{w} = \frac{1}{B}\mathbf{1}_B$ dan $\boldsymbol{\Sigma}_T = \sigma^2[(1-\rho)\mathbf{I}_B + \rho\mathbf{1}_B\mathbf{1}_B^\top]$:

$$
\mathbf{w}^\top \boldsymbol{\Sigma}_T \mathbf{w}
= \frac{\sigma^2}{B^2}\left[(1 - \rho)\underbrace{\mathbf{1}_B^\top \mathbf{I}_B \mathbf{1}_B}_{= \, B} + \rho \underbrace{(\mathbf{1}_B^\top \mathbf{1}_B)^2}_{= \, B^2}\right]
= \frac{1 - \rho}{B}\sigma^2 + \rho\sigma^2
$$

**Implikasi matematis kunci dari Persamaan (15.1):**
1. Jika pohon-pohon saling independen ($\rho = 0$), ragam turun menjadi $\frac{\sigma^2}{B} \to 0$ saat $B \to \infty$.
2. Pada *bagging* ($\rho > 0$), saat $B \to \infty$ suku kedua $\frac{1 - \rho}{B}\sigma^2 \to 0$, tetapi **suku pertama $\rho\sigma^2$ tetap bertahan** sebagai batas bawah ragam. Mengapa $\rho$ tinggi pada *bagging*? Karena jika ada satu atau dua prediktor yang sangat kuat, hampir seluruh pohon *bootstrap* akan memilih prediktor yang sama di *top split*, sehingga struktur pohon-pohon tersebut sangat mirip.
3. **Peran $m_{\text{try}}$ pada *random forest*:** dengan membatasi kandidat di setiap *split* hanya pada $m \le p$ variabel acak, variabel terkuat tidak selalu hadir pada setiap *node*, sehingga variabel lain berkesempatan menjadi *top split*. Hasilnya, korelasi berpasangan $\rho$ turun drastis dan batas bawah $\rho\sigma^2$ mengecil jauh di bawah *bagging*.

#### 2.3. Konvergensi dan Batas Galat Generalisasi (`breiman-2001`, Bagian 11)

`breiman-2001` (Bagian 11, hlm. PDF 21 sampai 22) membuktikan dua hasil teoretis utama untuk *random forest* regresi. Definisikan *mean-squared generalization error* dari sembarang prediktor numerik $h(\mathbf{x})$ sebagai $\mathbb{E}_{\mathbf{X}, Y}(Y - h(\mathbf{X}))^2$ (Persamaan 11, hlm. PDF 21).

1. **Teorema 11.1 (`breiman-2001`, Persamaan 12, hlm. PDF 22):** saat jumlah pohon $B \to \infty$, berlaku konvergensi *almost surely*:
   $$
   \mathbb{E}_{\mathbf{X}, Y}\!\left(Y - \frac{1}{B}\sum_{k=1}^{B} h(\mathbf{X}, \Theta_k)\right)^2 \longrightarrow \mathbb{E}_{\mathbf{X}, Y}\!\left(Y - \mathbb{E}_{\Theta} h(\mathbf{X}, \Theta)\right)^2 \equiv PE^*(\text{forest})
   $$
   Artinya, memperbesar jumlah pohon $B$ membuat galat generalisasi hutan konvergen ke suatu batas stabil $PE^*(\text{forest})$ dan **tidak memicu *overfitting*** akibat bertambahnya $B$.

2. **Teorema 11.2 (`breiman-2001`, Persamaan 13 dan 14, hlm. PDF 22):** definisikan rata-rata galat generalisasi pohon individu $PE^*(\text{tree}) = \mathbb{E}_{\Theta}\,\mathbb{E}_{\mathbf{X}, Y}(Y - h(\mathbf{X}, \Theta))^2$ dan simpangan baku residual pohon $\operatorname{sd}(\Theta) = \sqrt{\mathbb{E}_{\mathbf{X}, Y}(Y - h(\mathbf{X}, \Theta))^2}$. Dengan asumsi $\mathbb{E}[Y] = \mathbb{E}_{\mathbf{X}}[h(\mathbf{X}, \Theta)]$ untuk semua $\Theta$, kita turunkan batas atas $PE^*(\text{forest})$ langkah demi langkah:
   $$
   \begin{aligned}
   PE^*(\text{forest})
   &= \mathbb{E}_{\mathbf{X}, Y}\!\left[\left(\mathbb{E}_{\Theta}\!\left(Y - h(\mathbf{X}, \Theta)\right)\right)^2\right] && \text{(karena } Y \text{ tidak bergantung pada } \Theta \text{)} \\
   &= \mathbb{E}_{\mathbf{X}, Y}\!\left[\mathbb{E}_{\Theta}\!\left(Y - h(\mathbf{X}, \Theta)\right) \, \mathbb{E}_{\Theta'}\!\left(Y - h(\mathbf{X}, \Theta')\right)\right] && \text{(salinan independen } \Theta' \stackrel{d}{=} \Theta \text{)} \\
   &= \mathbb{E}_{\Theta, \Theta'} \, \mathbb{E}_{\mathbf{X}, Y}\!\left[\left(Y - h(\mathbf{X}, \Theta)\right)\left(Y - h(\mathbf{X}, \Theta')\right)\right] && \text{(sifat Fubini dan independensi } \Theta, \Theta' \text{)}
   \end{aligned}
   $$
   Karena $\mathbb{E}_{\mathbf{X}, Y}[Y - h(\mathbf{X}, \Theta)] = 0$, suku dalam $\mathbb{E}_{\mathbf{X}, Y}[\cdot]$ adalah kovarians antar residual pohon $\Theta$ dan pohon $\Theta'$, yaitu $\rho(\Theta, \Theta')\,\operatorname{sd}(\Theta)\,\operatorname{sd}(\Theta')$. Definisikan **korelasi berbobot antar residual** (`breiman-2001`, Persamaan 14, hlm. PDF 22):
   $$
   \bar{\rho} = \frac{\mathbb{E}_{\Theta, \Theta'}\!\left(\rho(\Theta, \Theta')\,\operatorname{sd}(\Theta)\,\operatorname{sd}(\Theta')\right)}{\left(\mathbb{E}_{\Theta}\operatorname{sd}(\Theta)\right)^2}
   $$
   Maka:
   $$
   PE^*(\text{forest}) = \bar{\rho}\left(\mathbb{E}_{\Theta}\operatorname{sd}(\Theta)\right)^2
   $$
   Sekarang gunakan sifat ragam tak negatif untuk variabel acak $U = \operatorname{sd}(\Theta)$ (bentuk khusus ketaksamaan Jensen):
   $$
   \operatorname{Var}(U) = \mathbb{E}[U^2] - \left(\mathbb{E}[U]\right)^2 \ge 0 \implies \left(\mathbb{E}_{\Theta}\operatorname{sd}(\Theta)\right)^2 \le \mathbb{E}_{\Theta}\!\left[\operatorname{sd}(\Theta)^2\right] = PE^*(\text{tree})
   $$
   Dengan demikian terbukti **Teorema 11.2**:
   $$
   PE^*(\text{forest}) \le \bar{\rho} \, PE^*(\text{tree})
   $$

> **Makna *Trade-Off* $m_{\text{try}}$ (`breiman-2001`, Bagian 12, hlm. PDF 23):** Untuk memperoleh *random forest* regresi yang akurat, kita membutuhkan dua hal sekaligus: **korelasi antar residual $\bar{\rho}$ yang rendah** dan **galat pohon individu $PE^*(\text{tree})$ yang rendah**. Memperkecil $m_{\text{try}}$ menurunkan $\bar{\rho}$, tetapi jika terlalu kecil dapat menaikkan $PE^*(\text{tree})$ karena banyak *split* terpaksa memakai variabel lemah. Oleh karena itu, $m_{\text{try}}$ perlu dipilih secara seimbang.

---

### 3. Prosedur Algoritmik Pembentukan *Random Forest* Regresi

Mengikuti urutan *Algorithm 15.1* (`hastie-2009`, Bab 15 Bagian 15.2, hlm. PDF 607), pembentukan *random forest* regresi terdiri atas langkah-langkah berikut:

1. Untuk $b = 1, 2, \dots, B$:
   - **(a) Penarikan *bootstrap*:** tarik sampel *bootstrap* $\mathbf{Z}^*_b$ berukuran $N$ secara acak **dengan pengembalian** dari data latih $\mathcal{D}$.
   - **(b) Penumbuhan pohon acak $T_b$:** bangun pohon regresi CART pada $\mathbf{Z}^*_b$ dengan mengulangi langkah berikut secara rekursif pada setiap *node* aktif hingga ukuran *node* mencapai batas minimum $n_{\min}$ (tanpa *pruning*):
     1. Pilih secara acak $m \le p$ variabel penjelas (parameter $m_{\text{try}}$) dari total $p$ variabel.
     2. Cari pasangan *(splitting variable, split point)* terbaik $(j^*, s^*)$ **hanya di antara $m$ variabel terpilih tersebut** menggunakan kriteria penurunan SSE (Subtopik 3.1).
     3. Pecah *node* menjadi dua *child node* (*left child* dan *right child*).
2. Keluarkan ansambel pohon $\{T_b\}_{b=1}^{B}$.
3. Untuk memprediksi amatan baru $\mathbf{x}$, hitung rata-rata prediksi seluruh pohon:
   $$
   \hat{f}_{\text{rf}}^{B}(\mathbf{x}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})
   $$

**Rekomendasi parameter awal (`hastie-2009`, Bagian 15.3, hlm. PDF 611):**
- Untuk **regresi**, nilai default rekomendasi adalah $m = \lfloor p/3 \rfloor$ dan ukuran *node* minimum $n_{\min} = 5$.
- Untuk **klasifikasi**, nilai default rekomendasi adalah $m = \lfloor \sqrt{p} \rfloor$ dan $n_{\min} = 1$.
- Meskipun ada nilai rekomendasi awal, keduanya tetap merupakan *tuning parameter* yang nilai optimalnya bergantung pada struktur data.

---

### 4. Contoh Numerik Mini

#### 4.1. Perbandingan Ragam Pohon Tunggal, *Bagging*, dan *Random Forest*

Misalkan pada suatu titik prediktor $\mathbf{x}$, satu pohon regresi tunggal memiliki ragam $\sigma^2 = 900$ (simpangan baku $30$ poin skor sains). Kita bandingkan dua skema ansambel menggunakan rumus simbolik Persamaan (15.1):

$$
\operatorname{Var}\!\left(\hat{f}^{B}(\mathbf{x})\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2, \qquad \operatorname{SD}\!\left(\hat{f}^{B}(\mathbf{x})\right) = \sqrt{\operatorname{Var}\!\left(\hat{f}^{B}(\mathbf{x})\right)}
$$

1. ***Bagging* ($m = p$):** pemetaan simbol $\sigma^2 = 900$, korelasi antar pohon tinggi $\rho = 0{,}60$.
   - Untuk $B = 10$:
     $$
     \operatorname{Var} = (0{,}60)(900) + \frac{1 - 0{,}60}{10}(900) = 540 + 36 = 576 \implies \operatorname{SD} = \sqrt{576} = 24{,}00
     $$
   - Untuk $B = 100$:
     $$
     \operatorname{Var} = 540 + \frac{0{,}40}{100}(900) = 540 + 3{,}6 = 543{,}6 \implies \operatorname{SD} \approx 23{,}32
     $$
   - Batas saat $B \to \infty$: $\operatorname{Var}_{\infty} = \rho\sigma^2 = 540$ ($\operatorname{SD}_{\infty} \approx 23{,}24$).

2. ***Random forest* ($m = \lfloor p/3 \rfloor$):** karena *split* dibatasi hanya pada $m$ kandidat acak, anggap ragam satu pohon individu sedikit naik menjadi $\sigma^2 = 1.000$, tetapi korelasi antar pohon turun jauh menjadi $\rho = 0{,}15$.
   - Untuk $B = 10$:
     $$
     \operatorname{Var} = (0{,}15)(1.000) + \frac{1 - 0{,}15}{10}(1.000) = 150 + 85 = 235 \implies \operatorname{SD} \approx 15{,}33
     $$
   - Untuk $B = 100$:
     $$
     \operatorname{Var} = 150 + \frac{0{,}85}{100}(1.000) = 150 + 8{,}5 = 158{,}5 \implies \operatorname{SD} \approx 12{,}59
     $$
   - Batas saat $B \to \infty$: $\operatorname{Var}_{\infty} = \rho\sigma^2 = 150$ ($\operatorname{SD}_{\infty} \approx 12{,}25$).

Meskipun ragam tiap pohon individu pada *random forest* lebih tinggi ($1.000$ vs $900$), penurunan korelasi $\rho$ dari $0{,}60$ ke $0{,}15$ menurunkan ragam ansambel pada $B = 100$ dari $543{,}6$ menjadi $158{,}5$ (turun lebih dari $70\%$).

#### 4.2. Ilustrasi Pembentukan $B = 3$ Pohon dengan *Bootstrap* dan $m_{\text{try}} = 1$

Gunakan kembali dataset $N = 6$ siswa dari Subtopik 3.1 ($X_1 = \text{ESCS}$, $X_2 = \text{Jam Belajar}$, $y = \text{Skor Sains}$). Kita bangun $B = 3$ pohon kedalaman $1$ dengan $m_{\text{try}} = 1$ (di setiap *root node*, hanya $1$ variabel dari $\{X_1, X_2\}$ yang dipilih acak sebagai kandidat *split*) untuk memprediksi seorang siswa baru $\mathbf{x}_{\text{baru}} = (0{,}1;\, 7)^\top$:

| Pohon ($b$) | Sampel *Bootstrap* (Indeks Siswa) | Siswa Tidak Terambil (OOB) | Variabel Acak ($m=1$) | *Root Split* Terbaik | $\hat{c}_L$ | $\hat{c}_R$ | Prediksi $T_b(\mathbf{x}_{\text{baru}})$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| $1$ | $\{1, 1, 2, 4, 5, 6\}$ | $\{3\}$ | $X_1$ | $X_1 \le 0{,}00$ | $416{,}67$ | $530{,}00$ | $530{,}00$ (karena $0{,}1 > 0{,}00$) |
| $2$ | $\{1, 2, 3, 3, 5, 6\}$ | $\{4\}$ | $X_2$ | $X_2 \le 6{,}50$ | $435{,}00$ | $540{,}00$ | $540{,}00$ (karena $7 > 6{,}50$) |
| $3$ | $\{2, 3, 4, 4, 5, 6\}$ | $\{1\}$ | $X_1$ | $X_1 \le 0{,}25$ | $440{,}00$ | $525{,}00$ | $440{,}00$ (karena $0{,}1 \le 0{,}25$) |

Substitusi ke rumus simbolik $\hat{f}_{\text{rf}}^{B}(\mathbf{x}_{\text{baru}}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x}_{\text{baru}})$ dengan $B = 3$:

$$
\hat{f}_{\text{rf}}^{3}(\mathbf{x}_{\text{baru}}) = \frac{530{,}00 + 540{,}00 + 440{,}00}{3} = \frac{1.510{,}00}{3} \approx 503{,}33
$$

Perhatikan dua hal penting dari tabel di atas:
1. Berkat *bootstrap* dan $m_{\text{try}} = 1$, ketiga pohon menghasilkan aturan *split* yang beragam ($X_1 \le 0{,}00$, $X_2 \le 6{,}50$, dan $X_1 \le 0{,}25$) sehingga tidak seragam seperti pohon tunggal.
2. Pada setiap pohon, selalu ada amatan yang **tidak ikut terambil** ke dalam sampel *bootstrap* (kolom OOB: siswa $3$ pada Pohon $1$, siswa $4$ pada Pohon $2$, siswa $1$ pada Pohon $3$). Fakta inilah yang menjadi fondasi mekanisme **prediksi *out-of-bag* (OOB)** pada Subtopik 3.3.

---

### 5. Koneksi ke Skripsi (MERF dan `scikit-learn`)

1. **Komponen *fixed effects* di dalam MERF (`hajjem-2014`):** pada setiap iterasi EM di dalam MERF, fungsi non-linear $\hat{f}(\mathbf{X}_i)$ terhadap respon terkoreksi $y_{ij}^* = y_{ij} - \mathbf{z}_{ij}^\top \hat{\mathbf{b}}_i$ diestimasi oleh *random forest* regresi persis seperti *Algorithm 15.1*.
2. **Pemetaan parameter ke `RandomForestRegressor` (`scikit-learn`):**
   - $B$ (*ensemble size*) $\leftrightarrow$ `n_estimators` (misalnya $100$ atau $300$).
   - $m_{\text{try}}$ (jumlah prediktor acak per *split*) $\leftrightarrow$ `max_features` (perlu diperhatikan bahwa default `scikit-learn` adalah `1.0` yaitu memakai seluruh $p$ variabel alias *bagging*, sedangkan rekomendasi klasik `hastie-2009` hlm. PDF 611 untuk regresi adalah `1/3` atau `sqrt`).
   - $n_{\min}$ (ukuran *leaf node* minimum) $\leftrightarrow$ `min_samples_leaf` (rekomendasi `hastie-2009` untuk regresi adalah $5$, sedangkan default `scikit-learn` adalah $1$).
   - Karena pohon-pohon di dalam *random forest* bersifat acak ($\Theta_b$), dalam MERF hasil $\hat{f}(\mathbf{X}_i)$ mengandung fluktuasi *Monte Carlo* kecil antar iterasi (seperti yang sudah kita bahas pada kriteria konvergensi GLL di Modul 2 Subtopik 2.4).

---

## Latihan Pemahaman (Subtopik 3.2)

1. **Hitung mini (Persamaan 15.1):**
   Misalkan satu pohon regresi memiliki ragam $\sigma^2 = 400$. Seorang peneliti membandingkan dua model dengan $B = 50$ pohon:
   - Model A (*bagging*): korelasi berpasangan antar pohon $\rho_A = 0{,}50$ (ragam individu tetap $\sigma_A^2 = 400$).
   - Model B (*random forest*): korelasi turun menjadi $\rho_B = 0{,}10$, tetapi ragam tiap pohon individu naik menjadi $\sigma_B^2 = 500$.
   Hitung $\operatorname{Var}\!\left(\hat{f}^{50}(\mathbf{x})\right)$ untuk Model A dan Model B. Manakah yang memiliki ragam lebih kecil, dan apakah menaikkan $B$ dari $50$ menjadi $5.000$ pada Model A dapat mengalahkan Model B? Jelaskan secara matematis.
2. **Konseptual:**
   Berdasarkan Teorema 11.1 dan Teorema 11.2 (`breiman-2001`), mengapa menambah jumlah pohon $B$ menjadi sangat besar (misalnya dari $100$ menjadi $1.000$) **tidak menyebabkan *overfitting*** pada *random forest*, tetapi memperkecil $m_{\text{try}}$ secara ekstrem (misalnya $m_{\text{try}} = 1$ ketika ada banyak variabel tidak relevan) justru dapat memperburuk galat prediksi?

<div style="page-break-before: always;"></div>

#### Pembahasan Latihan (Subtopik 3.2)

1. **Hitung mini (Persamaan 15.1):**
   Rumus simbolik ragam rata-rata $B$ pohon berkorelasi (`hastie-2009`, Persamaan 15.1, hlm. PDF 607):
   $$
   \operatorname{Var}\!\left(\hat{f}^{B}(\mathbf{x})\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2
   $$
   - **Model A (*bagging*, $B = 50$):** pemetaan simbol $\rho_A = 0{,}50$, $\sigma_A^2 = 400$, $B = 50$.
     $$
     \operatorname{Var}\!\left(\hat{f}_{A}^{50}(\mathbf{x})\right) = (0{,}50)(400) + \frac{1 - 0{,}50}{50}(400) = 200 + 4 = 204
     $$
   - **Model B (*random forest*, $B = 50$):** pemetaan simbol $\rho_B = 0{,}10$, $\sigma_B^2 = 500$, $B = 50$.
     $$
     \operatorname{Var}\!\left(\hat{f}_{B}^{50}(\mathbf{x})\right) = (0{,}10)(500) + \frac{1 - 0{,}10}{50}(500) = 50 + 9 = 59
     $$
   - **Perbandingan dan efek menaikkan $B$ menjadi $5.000$ pada Model A:**
     Model B memiliki ragam jauh lebih kecil ($59$ berbanding $204$). Jika $B$ pada Model A dinaikkan dari $50$ menjadi $5.000$, ragamnya hanya turun menjadi:
     $$
     \operatorname{Var}\!\left(\hat{f}_{A}^{5.000}(\mathbf{x})\right) = (0{,}50)(400) + \frac{0{,}50}{5.000}(400) = 200 + 0{,}04 = 200{,}04
     $$
     Secara matematis, karena $\frac{1 - \rho_A}{B}\sigma_A^2 > 0$ untuk setiap $B$ berhingga, ragam Model A **tidak pernah bisa turun di bawah batas bawah asimtotiknya** $\rho_A \sigma_A^2 = 200$. Oleh karena itu, berapa pun besarnya $B$, Model A **tidak akan pernah dapat mengalahkan** Model B ($59$).

2. **Konseptual (Teorema 11.1 dan Teorema 11.2 `breiman-2001`):**
   - **Mengapa memperbesar $B$ tidak memicu *overfitting*:** menurut Teorema 11.1 (`breiman-2001`, Persamaan 12, hlm. PDF 22), saat $B \to \infty$, *mean-squared generalization error* konvergen *almost surely* ke nilai batas $PE^*(\text{forest}) = \mathbb{E}_{\mathbf{X}, Y}(Y - \mathbb{E}_{\Theta} h(\mathbf{X}, \Theta))^2$. Menambah pohon hanya menekan komponen galat *Monte Carlo* $\frac{1-\rho}{B}\sigma^2$ menuju nol tanpa menambah kompleksitas fungsional rata-rata ansambel, sehingga tidak menyebabkan *overfitting*.
   - **Mengapa $m_{\text{try}}$ terlalu kecil memperburuk galat prediksi:** menurut Teorema 11.2 (`breiman-2001`, hlm. PDF 22), $PE^*(\text{forest}) \le \bar{\rho}\,PE^*(\text{tree})$. Memperkecil $m_{\text{try}}$ secara ekstrem (misalnya $m_{\text{try}} = 1$ saat banyak prediktor tidak relevan) memang menurunkan korelasi antar residual $\bar{\rho}$, tetapi di saat yang sama membuat sebagian besar *node* terpaksa melakukan *split* pada prediktor yang lemah sehingga galat pohon individu $PE^*(\text{tree})$ melonjak tajam. Jika lonjakan $PE^*(\text{tree})$ lebih besar daripada penurunan $\bar{\rho}$, hasil kali $\bar{\rho}\,PE^*(\text{tree})$ justru membesar dan galat prediksi memburuk.
