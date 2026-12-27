# Modul 3.4: Variable Importance dan sample_weight

## MDI, Permutation Importance OOB, dan Mekanisme Bobot pada scikit-learn

**Sumber utama:** `breiman-2001` (*Random Forests*, Machine Learning 45(1), 5–32), Bagian 10, hlm. PDF 19 (hlm. artikel 23), dan `hastie-2009` (*The Elements of Statistical Learning*, ed. ke-2), Bab 10 Bagian 10.13.1, hlm. PDF 386 sampai 387 (hlm. buku 367 sampai 368), serta Bab 15 Bagian 15.3.2, hlm. PDF 612 sampai 613 (hlm. buku 593 sampai 594). Mekanisme `sample_weight` mengacu pada implementasi baku `RandomForestRegressor` pada pustaka `scikit-learn` (`sklearn.ensemble._forest`).

---

### 1. Definisi Formal Dua Ukuran *Variable Importance*

Berbeda dengan satu pohon keputusan tunggal yang dapat dibaca langsung dari atas ke bawah, sebuah *random forest* terdiri atas ratusan pohon sehingga tidak dapat diinterpretasikan secara visual. Untuk mengukur kontribusi relatif tiap variabel penjelas $X_\ell$ ($\ell = 1, \dots, p$), terdapat dua ukuran utama (`hastie-2009`, Bab 15 Bagian 15.3.2, hlm. PDF 612, dan `breiman-2001`, Bagian 10, hlm. PDF 19).

#### 1.1. *Impurity-Based Importance* (MDI / *Mean Decrease in Impurity*)

Untuk satu pohon regresi $T$ yang memiliki $J$ *leaf node* (sehingga memiliki $J - 1$ *internal node*), relevansi kuadrat variabel $X_\ell$ didefinisikan sebagai akumulasi penurunan SSE (*squared-error risk*) di seluruh *internal node* yang memilih $X_\ell$ sebagai *splitting variable* (`hastie-2009`, Bab 10 Bagian 10.13.1, Persamaan 10.42, hlm. PDF 387):

$$
\mathcal{I}_\ell^2(T) = \sum_{t=1}^{J-1} \hat{\imath}_t^2 \, I\!\left(v(t) = \ell\right)
$$

Untuk ansambel *random forest* berisi $B$ pohon $\{T_b\}_{b=1}^{B}$, nilai tersebut dirata-ratakan atas seluruh pohon (`hastie-2009`, Persamaan 10.43, hlm. PDF 387):

$$
\mathcal{I}_\ell^2 = \frac{1}{B} \sum_{b=1}^{B} \mathcal{I}_\ell^2(T_b)
$$

dengan arti simbol dan dimensi:
- $t \in \{1, \dots, J - 1\}$: indeks *internal node* pada pohon $T$.
- $v(t) \in \{1, \dots, p\}$: indeks variabel penjelas yang dipilih untuk melakukan *split* pada *internal node* $t$.
- $\hat{\imath}_t^2 = \Delta\text{SSE}_t = N_t Q_t - (N_{t_L} Q_{t_L} + N_{t_R} Q_{t_R}) \ge 0$: penurunan *node impurity* berbobot (total SSE) pada *node* $t$.
- $I(v(t) = \ell) \in \{0, 1\}$: fungsi indikator yang bernilai $1$ bila *node* $t$ memecah berdasarkan variabel $X_\ell$ dan $0$ bila tidak.

Pada implementasi `scikit-learn` (`feature_importances_`), skor MDI seluruh prediktor dinormalisasi sehingga berjumlah $1$:

$$
\widetilde{\mathcal{I}}_\ell = \frac{\mathcal{I}_\ell^2}{\sum_{k=1}^{p} \mathcal{I}_k^2}, \qquad \sum_{\ell=1}^{p} \widetilde{\mathcal{I}}_\ell = 1
$$

#### 1.2. *OOB Permutation Importance*

`breiman-2001` (Bagian 10, hlm. PDF 19) dan `hastie-2009` (Bab 15 Bagian 15.3.2, hlm. PDF 612) mendefinisikan ukuran kedua berbasis amatan *out-of-bag* (OOB). Untuk setiap pohon ke-$b$, misalkan $\mathcal{O}^{(b)} = \{i \in \{1, \dots, N\} \mid A_{ib} = 0\}$ adalah himpunan amatan OOB dengan ukuran $N_b^{\text{OOB}} = \lvert \mathcal{O}^{(b)} \rvert$:

1. Lewatkan amatan OOB asli ke pohon $T_b$ dan hitung MSE OOB:
   $$
   \text{MSE}_b^{\text{OOB}} = \frac{1}{N_b^{\text{OOB}}} \sum_{i \in \mathcal{O}^{(b)}} \left(y_i - T_b(\mathbf{x}_i)\right)^2
   $$
2. Acak (permutasikan secara acak) nilai pada kolom variabel ke-$\ell$ **hanya di dalam himpunan OOB** $\mathcal{O}^{(b)}$ sambil membiarkan kolom lain tetap, menghasilkan vektor fitur terpermutasi $\mathbf{x}_i^{(\pi_\ell)}$. Lewatkan kembali ke pohon $T_b$ dan hitung MSE OOB terpermutasi:
   $$
   \text{MSE}_b^{\text{OOB}, (\pi_\ell)} = \frac{1}{N_b^{\text{OOB}}} \sum_{i \in \mathcal{O}^{(b)}} \left(y_i - T_b\!\left(\mathbf{x}_i^{(\pi_\ell)}\right)\right)^2
   $$
3. **Skor *permutation importance* variabel $X_\ell$** adalah rata-rata kenaikan MSE OOB atas seluruh $B$ pohon:
   $$
   \text{VI}_{\text{perm}}(\ell) = \frac{1}{B} \sum_{b=1}^{B} \left(\text{MSE}_b^{\text{OOB}, (\pi_\ell)} - \text{MSE}_b^{\text{OOB}}\right)
   $$

Jika $X_\ell$ benar-benar penting bagi prediksi, mengacak nilainya akan merusak akurasi pohon sehingga $\text{MSE}_b^{\text{OOB}, (\pi_\ell)} \gg \text{MSE}_b^{\text{OOB}}$ dan $\text{VI}_{\text{perm}}(\ell)$ bernilai besar positif. Sebaliknya, jika $X_\ell$ tidak relevan, $\text{VI}_{\text{perm}}(\ell)$ bernilai mendekati nol atau sedikit negatif akibat fluktuasi acak.

> **Peringatan Interpretasi (`hastie-2009`, Bagian 15.3.2, hlm. PDF 612):** Mengacak kolom $X_\ell$ secara efektif menghilangkan kontribusinya tanpa melatih ulang model (serupa mengeset koefisien $\beta_\ell = 0$ pada model linear). Nilai ini **tidak sama** dengan penurunan akurasi apabila model dilatih ulang dari awal tanpa $X_\ell$, karena jika ada variabel lain yang berkorelasi kuat dengan $X_\ell$, model yang dilatih ulang dapat memakai variabel pengganti (*surrogate variables*) tersebut.

---

### 2. Mekanisme `sample_weight` pada `RandomForestRegressor` (`scikit-learn`)

Pada data survei kompleks seperti PISA 2025, setiap siswa memiliki bobot sampling $w_i > 0$. Ketika kita memanggil `rf.fit(X, y, sample_weight=w)` pada `RandomForestRegressor` di `scikit-learn` (`sklearn/ensemble/_forest.py`, fungsi `_parallel_build_trees`), ada **dua mekanisme internal berurutan** yang wajib dibedakan secara tegas:

#### 2.1. Mekanisme 1: Penarikan *Bootstrap* Tetap *Uniform* (Tidak Terboboti)

Di dalam `_generate_sample_indices`, indeks sampel *bootstrap* $\mathcal{T}_b$ tetap ditarik secara acak seragam dengan pengembalian (`randint(0, N, N)`), sehingga setiap baris data latih tetap memiliki peluang $\frac{1}{N}$ per tarikan (dan peluang OOB tetap $(1 - 1/N)^N \to e^{-1}$). Selanjutnya, `scikit-learn` menghitung frekuensi kemunculan tiap amatan $k_{ib} \in \{0, 1, 2, \dots\}$ menggunakan `np.bincount` ($\sum_{i=1}^{N} k_{ib} = N$), lalu membentuk **vektor bobot efektif** (`curr_sample_weight *= sample_counts`) sebagai hasil kali elemen demi elemen (*Hadamard product*):

$$
\tilde{\mathbf{w}}_b = \mathbf{k}_b \odot \mathbf{w} \in \mathbb{R}_{\ge 0}^{N \times 1}, \qquad \tilde{w}_{ib} = k_{ib} \cdot w_i
$$

**Ilustrasi eksplisit pembentukan $\tilde{\mathbf{w}}_b$:** untuk $N = 4$ siswa dengan vektor bobot survei $\mathbf{w} = (6, 2, 1, 1)^\top$ dan satu tarikan *bootstrap* $\mathcal{T}_b = \{1, 1, 3, 4\}$ (siswa $1$ terambil $2$ kali, siswa $2$ menjadi OOB, siswa $3$ dan $4$ terambil $1$ kali):

$$
\mathbf{k}_b = \begin{bmatrix}
2 \\
0 \\
1 \\
1
\end{bmatrix}_{4 \times 1},
\qquad
\mathbf{w} = \begin{bmatrix}
6 \\
2 \\
1 \\
1
\end{bmatrix}_{4 \times 1},
\qquad
\tilde{\mathbf{w}}_b = \mathbf{k}_b \odot \mathbf{w} = \begin{bmatrix}
2 \times 6 \\
0 \times 2 \\
1 \times 1 \\
1 \times 1
\end{bmatrix} = \begin{bmatrix}
12 \\
0 \\
1 \\
1
\end{bmatrix}_{4 \times 1}
$$

#### 2.2. Mekanisme 2: Pembobotan pada *Split*, *Node Impurity*, dan *Leaf Node*

Vektor bobot efektif $\tilde{\mathbf{w}}_b$ tersebut kemudian diteruskan langsung ke `tree.fit(..., sample_weight=curr_sample_weight)`. Untuk setiap *node* $m$ pada pohon $T_b$ dengan jumlah bobot $W_m = \sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib} > 0$, fungsi objektif *weighted SSE* yang diminimalkan adalah:

$$
S_m^{(w)}(c_m) = \sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib} (y_i - c_m)^2
$$

**Penurunan konstanta optimal *leaf node* terbobot dan $\Delta\text{SSE}^{(w)}$:** ambil turunan pertama $S_m^{(w)}(c_m)$ terhadap $c_m$ dan samakan dengan nol:

$$
\begin{aligned}
\frac{d S_m^{(w)}(c_m)}{d c_m}
&= \sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib} \cdot 2(y_i - c_m)(-1) = 0 && \text{(sifat linearitas turunan dan aturan rantai)} \\
&\iff 2 c_m \sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib} = 2 \sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib} y_i \\
&\iff \hat{c}_m^{(w)} = \frac{\sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib} y_i}{\sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib}} = \frac{1}{W_m} \sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib} y_i
\end{aligned}
$$

Turunan keduanya adalah $\frac{d^2 S_m^{(w)}}{d c_m^2} = 2 W_m > 0$ (karena $\tilde{w}_{ib} \ge 0$ dan $W_m > 0$), sehingga $S_m^{(w)}(c_m)$ bersifat *strictly convex* dan $\hat{c}_m^{(w)}$ adalah minimum global tunggal berupa **rata-rata terbobot**.

Dengan cara yang identik seperti Subtopik 3.1 Bagian 2.3 (mengganti bobot satuan $1$ dengan $\tilde{w}_{ib}$ dan ukuran $N_m$ dengan jumlah bobot $W_m$), *node impurity* MSE terbobot dan penurunan *weighted SSE* menjadi:

$$
Q_m^{(w)}(T_b) = \frac{1}{W_m} \sum_{\mathbf{x}_i \in R_m} \tilde{w}_{ib} \left(y_i - \hat{c}_m^{(w)}\right)^2
$$

$$
\Delta\text{SSE}^{(w)}(m, j, s) = W_m Q_m^{(w)} - \left[ W_{m_L} Q_{m_L}^{(w)} + W_{m_R} Q_{m_R}^{(w)} \right] = \frac{W_{m_L} W_{m_R}}{W_m} \left(\hat{c}_{m_L}^{(w)} - \hat{c}_{m_R}^{(w)}\right)^2 \ge 0
$$

**Sifat invariansi skala konstan:** apabila seluruh bobot dikalikan konstanta positif $c > 0$ ($\mathbf{w}' = c\mathbf{w}$), maka konstanta $c$ muncul di pembilang dan penyebut $\hat{c}_m^{(w)}$ sehingga saling meniadakan, sedangkan $\Delta\text{SSE}^{(w)}$ seluruh kandidat *split* hanya terskala oleh faktor $c$ yang sama. Artinya, **pilihan *split* optimal $(j^*, s^*)$ dan prediksi $\hat{c}_m^{(w)}$ invarian terhadap penskalaan bobot global oleh satu konstanta positif**.

---

### 3. Contoh Numerik Mini

#### 3.1. Perhitungan MDI dan *OOB Permutation Importance*

1. **MDI untuk $B = 2$ pohon dan $p = 2$ variabel ($X_1, X_2$):**
   Misalkan pada Pohon 1, *split* terjadi di *root node* pada $X_1$ ($\Delta\text{SSE} = 15.000$), *left child* pada $X_1$ ($\Delta\text{SSE} = 600$), dan *right child* pada $X_2$ ($\Delta\text{SSE} = 400$). Pada Pohon 2, *split* terjadi di *root node* pada $X_2$ ($\Delta\text{SSE} = 12.000$) dan *left child* pada $X_1$ ($\Delta\text{SSE} = 1.000$).
   Substitusi ke rumus simbolik $\mathcal{I}_\ell^2(T_b) = \sum_t \hat{\imath}_t^2 I(v(t) = \ell)$ dan $\mathcal{I}_\ell^2 = \frac{1}{B}\sum_{b=1}^{B}\mathcal{I}_\ell^2(T_b)$:
   $$
   \mathcal{I}_1^2(T_1) = 15.000 + 600 = 15.600, \qquad \mathcal{I}_1^2(T_2) = 1.000 \implies \mathcal{I}_1^2 = \frac{15.600 + 1.000}{2} = 8.300
   $$
   $$
   \mathcal{I}_2^2(T_1) = 400, \qquad \mathcal{I}_2^2(T_2) = 12.000 \implies \mathcal{I}_2^2 = \frac{400 + 12.000}{2} = 6.200
   $$
   Normalisasi `scikit-learn` ($\widetilde{\mathcal{I}}_\ell = \mathcal{I}_\ell^2 / (\mathcal{I}_1^2 + \mathcal{I}_2^2)$):
   $$
   \widetilde{\mathcal{I}}_1 = \frac{8.300}{8.300 + 6.200} = \frac{8.300}{14.500} \approx 0{,}5724, \qquad \widetilde{\mathcal{I}}_2 = \frac{6.200}{14.500} \approx 0{,}4276
   $$

2. ***OOB Permutation Importance* pada satu pohon ($N_b^{\text{OOB}} = 3$ siswa):**
   Misalkan respon OOB adalah $\mathbf{y}_{\text{OOB}} = (420, 480, 540)^\top$, prediksi OOB asli $(430, 470, 530)^\top$, dan setelah $X_1$ dipermutasi (siswa 1 dan 3 bertukar nilai $X_1$) prediksinya berubah menjadi $(530, 470, 430)^\top$.
   Substitusi ke rumus $\text{MSE}_b^{\text{OOB}} = \frac{1}{3}\sum (y_i - T_b(\mathbf{x}_i))^2$:
   $$
   \text{MSE}_b^{\text{OOB}} = \frac{(420 - 430)^2 + (480 - 470)^2 + (540 - 530)^2}{3} = \frac{100 + 100 + 100}{3} = 100
   $$
   $$
   \text{MSE}_b^{\text{OOB}, (\pi_1)} = \frac{(420 - 530)^2 + (480 - 470)^2 + (540 - 430)^2}{3} = \frac{12.100 + 100 + 12.100}{3} = 8.100
   $$
   $$
   \Delta\text{MSE}_b(\pi_1) = 8.100 - 100 = +8.000
   $$
   Lonjakan MSE sebesar $+8.000$ menunjukkan $X_1$ memiliki daya prediksi yang sangat kuat.

#### 3.2. Pengaruh `sample_weight` pada Rata-Rata *Leaf Node* dan $\Delta\text{SSE}^{(w)}$

Ambil $N = 4$ siswa dengan $X_1 = (1, 2, 3, 4)^\top$ dan $y = (400, 440, 500, 540)^\top$. Bandingkan *split* pada $X_1 \le 2{,}5$ ($R_L = \{1, 2\}$, $R_R = \{3, 4\}$) tanpa bobot $\mathbf{w} = (1, 1, 1, 1)^\top$ dan dengan bobot survei $\mathbf{w} = (6, 2, 1, 1)^\top$ (dengan $k_{ib} = 1$):

1. **Tanpa bobot $\mathbf{w} = (1, 1, 1, 1)^\top$ ($W = 4$, $W_L = 2$, $W_R = 2$):**
   $$
   \hat{c}_L = \frac{400 + 440}{2} = 420, \qquad \hat{c}_R = \frac{500 + 540}{2} = 520
   $$
   $$
   \Delta\text{SSE} = \frac{2 \times 2}{4}(420 - 520)^2 = 1 \times 10.000 = 10.000
   $$
2. **Dengan bobot $\mathbf{w} = (6, 2, 1, 1)^\top$ ($W = 10$, $W_L = 6 + 2 = 8$, $W_R = 1 + 1 = 2$):**
   Substitusi ke rumus simbolik $\hat{c}_m^{(w)} = \frac{1}{W_m}\sum_{\mathbf{x}_i \in R_m} w_i y_i$ dan $\Delta\text{SSE}^{(w)} = \frac{W_L W_R}{W}(\hat{c}_L^{(w)} - \hat{c}_R^{(w)})^2$:
   $$
   \hat{c}_L^{(w)} = \frac{6(400) + 2(440)}{6 + 2} = \frac{2.400 + 880}{8} = \frac{3.280}{8} = 410,
   \qquad
   \hat{c}_R^{(w)} = \frac{1(500) + 1(540)}{1 + 1} = 520
   $$
   $$
   \Delta\text{SSE}^{(w)} = \frac{8 \times 2}{10}(410 - 520)^2 = 1{,}6 \times 12.100 = 19.360
   $$

Bobot siswa ke-$1$ yang $3$ kali lebih besar dari siswa ke-$2$ menarik rata-rata *leaf node* kiri dari $420$ turun menjadi $410$ (lebih mewakili siswa berbobot besar), sekaligus mengubah nilai $\Delta\text{SSE}^{(w)}$ yang memandu pemilihan *split*.

---

### 4. Koneksi ke Skripsi (PISA 2025, `sample_weight`, dan Modul 6)

1. **Identifikasi faktor penentu literasi sains PISA 2025:** setelah model MERF terpasang pada 10 *plausible values*, *variable importance* (baik MDI maupun *permutation importance* yang digabungkan lintas 10 PV) dipakai untuk memeringkat prediktor tingkat siswa dan sekolah yang paling berkontribusi terhadap skor literasi sains. Perlu dicatat bahwa MDI cenderung memihak variabel kontinu berkardinalitas tinggi, sehingga *permutation importance* penting sebagai pembanding.
2. **Integrasi bobot sampling ke langkah RF pada MERF (jembatan langsung ke Modul 6):** karena `RandomForestRegressor.fit(..., sample_weight=w)` hanya memboboti *node impurity* dan rata-rata *leaf node* sementara penarikan *bootstrap*-nya tetap *uniform*, pada Modul 6 kita akan mengevaluasi secara eksplisit bobot mana yang paling tepat diteruskan ke `sample_weight` pada langkah RF (apakah bobot final siswa `W_FSTUWT`, bobot kondisional terskala klaster, atau tanpa bobot di RF sementara bobot dua level masuk ke *pseudo-ML* bagian LMM).

---

## Latihan Pemahaman (Subtopik 3.4)

1. **Hitung mini (`sample_weight` dan invariansi skala):**
   Pada Contoh 3.2 di atas ($X_1 = (1, 2, 3, 4)^\top$, $y = (400, 440, 500, 540)^\top$), misalkan seluruh bobot $\mathbf{w} = (6, 2, 1, 1)^\top$ dikalikan $10$ menjadi $\mathbf{w}' = (60, 20, 10, 10)^\top$.
   - Hitung $\hat{c}_L^{(w')}$, $\hat{c}_R^{(w')}$, dan $\Delta\text{SSE}^{(w')}$ untuk *split* $X_1 \le 2{,}5$.
   - Apa kesimpulan yang dapat diambil tentang dampak penskalaan seluruh bobot oleh satu konstanta positif terhadap hasil pohon regresi?
2. **Konseptual:**
   - Apa perbedaan mendasar cara kerja *impurity-based importance* (MDI) dan *OOB permutation importance*, serta mengapa MDI bisa bias pada variabel kontinu yang memiliki banyak nilai unik?
   - Pada `RandomForestRegressor.fit(X, y, sample_weight=w)` di `scikit-learn`, apakah siswa dengan `sample_weight` $10$ kali lebih besar memiliki peluang $10$ kali lebih besar untuk terpilih masuk ke sampel *bootstrap* suatu pohon? Jelaskan.

#### Pembahasan Latihan (Subtopik 3.4)

1. **Hitung mini (`sample_weight` dan invariansi skala):**
   Rumus simbolik untuk *split* $X_1 \le 2{,}5$ ($R_L = \{1, 2\}$, $R_R = \{3, 4\}$):
   $$
   \hat{c}_L^{(w')} = \frac{1}{W_L'}\sum_{\mathbf{x}_i \in R_L} w_i' y_i, \qquad
   \hat{c}_R^{(w')} = \frac{1}{W_R'}\sum_{\mathbf{x}_i \in R_R} w_i' y_i, \qquad
   \Delta\text{SSE}^{(w')} = \frac{W_L' W_R'}{W'}\left(\hat{c}_L^{(w')} - \hat{c}_R^{(w')}\right)^2
   $$
   Pemetaan simbol: $\mathbf{w}' = (60, 20, 10, 10)^\top$, $W' = 100$, $W_L' = 60 + 20 = 80$, $W_R' = 10 + 10 = 20$, $\mathbf{y} = (400, 440, 500, 540)^\top$.
   Substitusi angka:
   $$
   \hat{c}_L^{(w')} = \frac{60(400) + 20(440)}{80} = \frac{24.000 + 8.800}{80} = \frac{32.800}{80} = 410
   $$
   $$
   \hat{c}_R^{(w')} = \frac{10(500) + 10(540)}{20} = \frac{5.000 + 5.400}{20} = \frac{10.400}{20} = 520
   $$
   $$
   \Delta\text{SSE}^{(w')} = \frac{80 \times 20}{100}(410 - 520)^2 = 16 \times 12.100 = 193.600 = 10 \times 19.360
   $$
   **Kesimpulan:** rata-rata *leaf node* $\hat{c}_L^{(w')} = 410$ dan $\hat{c}_R^{(w')} = 520$ **persis sama** dengan $\mathbf{w} = (6, 2, 1, 1)^\top$, sedangkan $\Delta\text{SSE}^{(w')}$ seluruh kandidat *split* hanya terskala tepat $10$ kali lipat. Dengan demikian, mengalikan seluruh vektor bobot oleh satu konstanta positif $c > 0$ **tidak mengubah pilihan *split* optimal maupun nilai prediksi pohon** (sifat invariansi skala konstan).

2. **Konseptual:**
   - **Perbedaan MDI vs *OOB permutation importance* dan bias kardinalitas:** MDI (`hastie-2009`, Persamaan 10.42–10.43, hlm. PDF 387) mengakumulasi penurunan SSE ($\Delta\text{SSE}_t$) pada setiap *internal node* dari data *in-bag*, sedangkan *OOB permutation importance* (`breiman-2001`, hlm. PDF 19; `hastie-2009`, hlm. PDF 612) mengacak kolom $X_\ell$ hanya pada amatan OOB tiap pohon (tanpa melatih ulang) lalu merata-ratakan kenaikan MSE OOB. MDI rawan bias memihak variabel kontinu berkardinalitas tinggi karena variabel dengan banyak nilai unik menyediakan jauh lebih banyak kandidat *split point* $s$, sehingga peluangnya memenangkan *split* secara kebetulan dan mengumpulkan $\Delta\text{SSE}_t$ menjadi lebih besar dibandingkan variabel biner atau kategorik dengan sedikit kategori.
   - **Apakah `sample_weight` memengaruhi peluang terpilih pada *bootstrap* `scikit-learn`?** **Tidak.** Pada `sklearn/ensemble/_forest.py` (`_parallel_build_trees` dan `_generate_sample_indices`), penarikan sampel *bootstrap* tetap dilakukan secara **seragam (*uniform*)** dengan peluang $\frac{1}{N}$ per tarikan. Siswa dengan `sample_weight` $10$ kali lebih besar tetap memiliki peluang yang sama untuk masuk sampel *bootstrap*, lalu bobotnya masuk melalui bobot efektif $\tilde{w}_{ib} = k_{ib} \cdot w_i$ (`curr_sample_weight *= sample_counts`) saat menghitung kriteria *split* terbobot $\Delta\text{SSE}^{(w)}$, *node impurity* $Q_m^{(w)}$, dan rata-rata *leaf node* terbobot $\hat{c}_m^{(w)}$.
