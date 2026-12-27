# Modul 3: Rangkuman Key Takeaways

## CART Regresi, Random Forest, Prediksi OOB, Variable Importance, dan sample_weight

---

### 1. Benang Merah Modul

Modul 3 membangun fondasi komponen non-parametrik *fixed effects* $\hat{f}(\mathbf{X}_i)$ yang dipakai di dalam MERT dan MERF. **CART regresi** mempartisi *feature space* secara rekursif biner untuk meminimalkan jumlah kuadrat residual (SSE), namun satu pohon tunggal memiliki ragam sangat tinggi akibat sifat hierarkisnya. ***Bagging*** mereduksi ragam lewat perata-rataan $B$ pohon *bootstrap*, tetapi mentok di batas bawah korelasi $\rho\sigma^2$. ***Random forest*** menambahkan pemilihan acak $m_{\text{try}}$ prediktor di setiap *split* untuk menekan korelasi antar pohon ($\rho$) sehingga batas ragam turun drastis. Karena setiap pohon *bootstrap* menyisakan sekitar $36{,}8\%$ amatan di luar sampel, kita memperoleh **prediksi *out-of-bag* (OOB)** yang bebas *overfitting* *in-sample* (kunci wajib di dalam loop EM MERF) serta dua ukuran ***variable importance*** (MDI dan *OOB permutation*). Di sisi implementasi, argumen **`sample_weight`** pada `RandomForestRegressor` di `scikit-learn` hanya memboboti *split*, *node impurity*, dan rata-rata *leaf node*, sementara penarikan *bootstrap*-nya tetap *uniform*.

---

### 2. Tabel Rumus Inti Siap Kutip

| Tahap / Konsep | Persamaan Final | Dimensi / Keterangan | Sumber Terverifikasi |
|---|---|---|---|
| Model partisi CART regresi | $f(\mathbf{x}) = \sum_{m=1}^{M} c_m I(\mathbf{x} \in R_m)$, $\quad \hat{c}_m = \frac{1}{N_m}\sum_{\mathbf{x}_i \in R_m} y_i$ | $\mathbf{x} \in \mathbb{R}^{p \times 1}$, $M = \lvert T \rvert$ *leaf node* saling lepas | `hastie-2009`, Bab 9 Pers. 9.10–9.11, hlm. PDF 326 |
| *Node impurity* (MSE) dan $\Delta\text{SSE}$ | $Q_m(T) = \frac{1}{N_m}\sum_{\mathbf{x}_i \in R_m}(y_i - \hat{c}_m)^2$, $\quad \Delta\text{SSE} = \frac{N_{m_L}N_{m_R}}{N_m}(\hat{c}_{m_L} - \hat{c}_{m_R})^2$ | Meminimalkan $N_{m_L}Q_{m_L} + N_{m_R}Q_{m_R}$ setara memaksimalkan $\Delta\text{SSE} \ge 0$ | `hastie-2009`, Bab 9 Pers. 9.13 & 9.15, hlm. PDF 326–328 |
| *Cost-complexity pruning* | $C_\alpha(T) = \sum_{m=1}^{\lvert T \rvert} N_m Q_m(T) + \alpha\lvert T \rvert$ | Untuk CART tunggal ($\alpha \ge 0$ dipilih via *cross-validation*); tidak dipakai di RF | `hastie-2009`, Bab 9 Pers. 9.16, hlm. PDF 327 |
| Ragam $B$ pohon berkorelasi | $\operatorname{Var}\!\left(\frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x})\right) = \rho\sigma^2 + \frac{1 - \rho}{B}\sigma^2$ | Saat $B \to \infty$ mentok di $\rho\sigma^2$; $m_{\text{try}}$ menekan $\rho$ | `hastie-2009`, Bab 15 Pers. 15.1–15.2, hlm. PDF 607–608 |
| Batas galat generalisasi RF regresi | $PE^*(\text{forest}) = \bar{\rho}\left(\mathbb{E}_{\Theta}\operatorname{sd}(\Theta)\right)^2 \le \bar{\rho}\,PE^*(\text{tree})$ | Teorema 11.1 (konvergensi saat $B \to \infty$) dan Teorema 11.2 (*trade-off* $\bar{\rho}$ vs $PE^*(\text{tree})$) | `breiman-2001`, Bagian 11 Pers. 12–14, hlm. PDF 22 |
| Peluang dan prediksi OOB | $P(A_{ib} = 0) = \left(1 - \frac{1}{N}\right)^N \to e^{-1} \approx 0{,}3679$, $\quad \hat{f}_{\text{OOB}}(\mathbf{x}_i) = \frac{1}{\lvert \mathcal{O}_i \rvert}\sum_{b \in \mathcal{O}_i} T_b(\mathbf{x}_i)$ | $\mathcal{O}_i = \{b \mid A_{ib} = 0\}$; sekitar $B/3$ pohon OOB per amatan | `breiman-2001`, Bagian 3.1, hlm. PDF 7, dan `hastie-2009`, Bagian 15.3.1, hlm. PDF 611–612 |
| Dekomposisi residual *in-sample* | $e_i^{\text{in}} = \frac{B_i^{\text{in}}}{B}e_i^{\text{in-bag}} + \frac{B_i^{\text{OOB}}}{B}e_i^{\text{OOB}}$ | Bila pohon menghafal *in-bag* ($e_i^{\text{in-bag}} \approx 0$), $(e_i^{\text{in}})^2 \approx e^{-2}(e_i^{\text{OOB}})^2 \approx 0{,}135\,(e_i^{\text{OOB}})^2$ | Turunan dari definisi OOB (`hastie-2009`, hlm. PDF 612) |
| MDI dan *OOB Permutation Importance* | $\mathcal{I}_\ell^2 = \frac{1}{B}\sum_{b=1}^{B}\sum_{t} \hat{\imath}_t^2 I(v(t)=\ell)$, $\quad \text{VI}_{\text{perm}}(\ell) = \frac{1}{B}\sum_{b=1}^{B}\left(\text{MSE}_b^{\text{OOB},(\pi_\ell)} - \text{MSE}_b^{\text{OOB}}\right)$ | MDI memakai *in-bag* (rawan bias kardinalitas); permutasi memakai OOB tanpa melatih ulang | `hastie-2009`, Pers. 10.42–10.43 & Bagian 15.3.2, hlm. PDF 387, 612, dan `breiman-2001`, hlm. PDF 19 |
| Bobot efektif dan *split* terbobot (`scikit-learn`) | $\tilde{w}_{ib} = k_{ib}\cdot w_i$, $\quad \hat{c}_m^{(w)} = \frac{1}{W_m}\sum_{\mathbf{x}_i \in R_m}\tilde{w}_{ib} y_i$, $\quad \Delta\text{SSE}^{(w)} = \frac{W_{m_L}W_{m_R}}{W_m}(\hat{c}_{m_L}^{(w)} - \hat{c}_{m_R}^{(w)})^2$ | $k_{ib}$ frekuensi *bootstrap* *uniform* (`sample_counts`); invarian terhadap skala konstan $c > 0$ | `sklearn/ensemble/_forest.py` (`_parallel_build_trees`) |

---

### 3. Poin Kritis dan Jebakan Umum (*Watch-Outs*)

1. **Jangan tertukar kriteria regresi vs klasifikasi:** Skor literasi sains PISA 2025 bersifat kontinu, sehingga seluruh pohon di dalam MERF menggunakan kriteria **MSE (*squared error*)**, bukan *Gini index* atau *cross-entropy*.
2. **Default `scikit-learn` berbeda dari rekomendasi `hastie-2009`:** `hastie-2009` (hlm. PDF 611) merekomendasikan $m_{\text{try}} = \lfloor p/3 \rfloor$ dan $n_{\min} = 5$ untuk regresi, sedangkan default `RandomForestRegressor` di `scikit-learn` adalah `max_features=1.0` (artinya *bagging* penuh, bukan *random forest*!) dan `min_samples_leaf=1`. Wajib atur `max_features` secara sadar.
3. **OOB tetap vital walau sudah ada *train-test split*:** Pada *test set* / data baru, prediksi selalu memakai rata-rata seluruh $B$ pohon. Namun di dalam fase *training* MERF, prediksi OOB wajib dipakai agar residual $\mathbf{y}_i - \hat{f}(\mathbf{X}_i)$ tidak menyusut semu hingga $>86\%$ (`hajjem-2014`, hlm. PDF 4).
4. **Jangan salah menafsirkan MDI:** MDI ternormalisasi (`feature_importances_`) bukan arah pengaruh ($+/-$) dan bukan $R^2$ parsial, serta rawan bias memihak variabel kontinu dengan banyak nilai unik. Selalu dampingi dengan *OOB permutation importance*.
5. **Miskonsepsi `sample_weight` di `scikit-learn`:** Mengirimkan `sample_weight` **tidak** mengubah penarikan *bootstrap* menjadi proporsional terhadap bobot. *Bootstrap* tetap *uniform* (`randint(0, N, N)`), dan bobot masuk lewat perkalian $\tilde{w}_{ib} = k_{ib} \cdot w_i$ pada *weighted SSE* dan rata-rata *leaf node*.

---

### 4. Pemetaan Langsung ke Skripsi

- **Bab 2 & Bab 3 (Motivasi MERF atas MERT):** Ketidakstabilan pohon CART tunggal (Subtopik 3.1) dan reduksi ragam *random forest* (Subtopik 3.2) menjadi dasar metodologis mengapa skripsi memakai MERF (`hajjem-2014`) alih-alih MERT (`hajjem-2011`).
- **Jembatan ke Modul 4 (Audit `hajjem-2014` vs `manifoldai/merf`):** Dekomposisi residual OOB vs *in-sample* (Subtopik 3.3) langsung menjelaskan mengapa mengganti prediksi OOB dengan *in-sample* mendistorsi $\hat{\sigma}^2$, $\hat{\mathbf{b}}_i$, dan $\hat{\mathbf{D}}$.
- **Jembatan ke Modul 6 (Integrasi Bobot Sampling Dua Level PISA 2025):** Pemahaman mekanisme `sample_weight` di `scikit-learn` (Subtopik 3.4) menjadi dasar perancangan kandidat pembobotan langkah RF pada *patch* MERF dua level.
- **Interpretasi faktor penentu literasi sains:** Pemeringkatan variabel tingkat siswa dan sekolah memanfaatkan MDI dan *permutation importance* yang digabungkan lintas 10 *plausible values*.

---

### 5. Pertanyaan Sidang Khas dan Kerangka Jawaban

1. **Penguji:** *"Mengapa tidak memakai pohon keputusan tunggal (MERT) saja yang lebih mudah diinterpretasikan, mengapa harus memakai ratusan pohon pada random forest (MERF)?"*  
   **Kerangka jawaban:** Satu pohon CART regresi bersifat hierarkis (*top-down*), sehingga perubahan kecil pada data di *top split* merambat mengubah seluruh cabang di bawahnya dan menghasilkan ragam prediksi yang tinggi (*high variance*, `hastie-2009`, hlm. PDF 331). *Random forest* merata-ratakan $B$ pohon yang didekorelasikan lewat *bootstrap* dan pemilihan acak $m_{\text{try}}$ variabel per *split*, sehingga menurunkan ragam menjadi $\rho\sigma^2 + \frac{1-\rho}{B}\sigma^2$ (`hastie-2009`, Persamaan 15.1) dan menekan galat generalisasi dengan faktor $\bar{\rho}$ (`breiman-2001`, Teorema 11.2) tanpa memicu *overfitting* saat $B$ diperbesar (Teorema 11.1).

2. **Penguji:** *"Kalau data penelitian sudah dibagi menjadi data latih dan data uji, untuk apa lagi mekanisme out-of-bag (OOB) dipakai di dalam algoritma MERF?"*  
   **Kerangka jawaban:** Untuk memprediksi data uji, seluruh $B$ pohon memang dipakai penuh tanpa OOB. Namun selama **proses pelatihan (loop EM MERF)** pada data latih, kita harus menghitung residual $\mathbf{y}_i - \hat{f}(\mathbf{X}_i)$ untuk mengestimasi BLUP $\hat{\mathbf{b}}_i$ dan komponen ragam $(\hat{\sigma}^2, \hat{\mathbf{D}})$ tanpa menyentuh data uji (*data leakage*). Jika prediksi *in-sample* dipakai, sekitar $63{,}2\%$ pohon *in-bag* yang tumbuh dalam akan menghafal data latih sehingga kuadrat residual menyusut secara semu hingga faktor $e^{-2} \approx 0{,}135$. Prediksi OOB mencegah *overfitting* tersebut (`hajjem-2014`, hlm. PDF 4).

3. **Penguji:** *"Pada implementasi Python dengan `sample_weight`, apakah siswa yang bobot PISA-nya lebih besar lebih sering terpilih ke dalam sampel bootstrap random forest?"*  
   **Kerangka jawaban:** Tidak. Pada `RandomForestRegressor` di `scikit-learn` (`sklearn/ensemble/_forest.py`), indeks sampel *bootstrap* tetap ditarik secara *uniform* dengan peluang $1/N$ per tarikan. Bobot survei $w_i$ baru dikalikan dengan frekuensi *bootstrap* $k_{ib}$ menjadi bobot efektif $\tilde{w}_{ib} = k_{ib} \cdot w_i$, lalu digunakan untuk menghitung rata-rata *leaf node* terbobot $\hat{c}_m^{(w)}$ dan kriteria *split* $\Delta\text{SSE}^{(w)}$.
