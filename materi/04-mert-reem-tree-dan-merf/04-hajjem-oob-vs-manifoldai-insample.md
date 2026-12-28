# Modul 4.4: Hajjem (2014) OOB vs manifoldai/merf

## Dampak Prediksi *In-Sample* di dalam Loop EM terhadap BLUP, Komponen Ragam, dan Implementasi `merf.py`

**Sumber utama:** `hajjem-2014` (*Mixed-effects random forest for clustered data*, Journal of Statistical Computation and Simulation 84(6), 1313–1328), Bagian 2 sampai Bagian 3, hlm. PDF 3 sampai 5 (hlm. artikel 1314 sampai 1316), didampingi `breiman-2001` (Bagian 3.1, hlm. PDF 7), `hastie-2009` (Bab 15 Bagian 15.3.1, hlm. PDF 611 sampai 612), serta audit spesifikasi implementasi pustaka Python `manifoldai/merf` (`merf/merf.py`, dirujuk pada `lewis-2023`, hlm. PDF 6).

---

### 1. Perbedaan Inti: Spesifikasi Teoretis `hajjem-2014` vs Pustaka `manifoldai/merf`

Pada Subtopik 4.2 telah dibedah bahwa algoritma asli *Mixed-Effects Random Forest* (MERF) pada `hajjem-2014` (Bagian 2, Step 1(iii), hlm. PDF 3 sampai 4) **mewajibkan penggunaan prediksi *Out-of-Bag* (OOB)** ketika menghitung vektor dugaan *fixed effects* $\hat{f}(\mathbf{X}_i)_{(r)}$ di dalam loop *Expectation-Maximization* (EM):

$$
\hat{f}_{\text{OOB}}(\mathbf{x}_{ij})_{(r)} = \frac{1}{\lvert \mathcal{O}_{ij} \rvert} \sum_{b \in \mathcal{O}_{ij}} T_{b(r)}(\mathbf{x}_{ij}), \qquad \mathcal{O}_{ij} = \left\{b \in \{1, \dots, B\} \mid A_{(i,j),b} = 0\right\}
$$

Alasan eksplisit `hajjem-2014` (Bagian 2, hlm. PDF 4) adalah mencegah *overfitting* karena pohon-pohon regresi di dalam *Random Forest* (RF) ditumbuhkan tanpa pemangkasan (*unpruned*).

Sebaliknya, pustaka Python sumber terbuka yang paling sering dirujuk di praktik, **`manifoldai/merf`** (`merf/merf.py`), dirancang secara generik agar atribut `self.fe_model` dapat diisi dengan estimator *scikit-learn* apa pun (seperti `RandomForestRegressor`, LightGBM, atau XGBoost). Karena tidak semua estimator memiliki atribut `oob_prediction_`, implementasi `manifoldai/merf` memanggil prediksi ***in-sample*** di dalam loop EM:

$$
\hat{f}_{\text{in}}(\mathbf{x}_{ij})_{(r)} = \frac{1}{B} \sum_{b=1}^{B} T_{b(r)}(\mathbf{x}_{ij}) \qquad \text{(dipanggil via \texttt{f\_hat = self.fe\_model.predict(X)})}
$$

Perbedaan satu baris kode antara `self.fe_model.oob_prediction_` dan `self.fe_model.predict(X)` ini bukan sekadar detail teknis kecil. Di bawah ini dibuktikan secara matematis bagaimana prediksi *in-sample* menekan dugaan *Best Linear Unbiased Predictor* (BLUP) $\hat{\mathbf{b}}_i$ dan komponen ragam $(\hat{\sigma}^2, \hat{\mathbf{D}})$ secara drastis.

#### Ilustrasi Eksplisit Perbedaan Vektor Prediksi $\hat{f}_{\text{OOB}}$ dan $\hat{f}_{\text{in}}$

Gunakan kembali matriks keanggotaan *bootstrap* $\mathbf{A} \in \{0, 1\}^{4 \times 4}$ dan matriks prediksi pohon $\mathbf{T} \in \mathbb{R}^{4 \times 4}$ dari Subtopik 4.2 (entri tebal adalah pohon OOB dengan $A_{(i,j),b} = 0$):

$$
\mathbf{A} = \begin{bmatrix}
1 & \mathbf{0} & 1 & \mathbf{0} \\
\mathbf{0} & 1 & \mathbf{0} & 1 \\
1 & \mathbf{0} & \mathbf{0} & 1 \\
\mathbf{0} & 1 & 1 & \mathbf{0}
\end{bmatrix}_{4 \times 4}, \qquad
\mathbf{T} = \begin{bmatrix}
440 & \mathbf{420} & 442 & \mathbf{426} \\
\mathbf{484} & 500 & \mathbf{488} & 498 \\
396 & \mathbf{412} & \mathbf{416} & 398 \\
\mathbf{418} & 404 & 406 & \mathbf{414}
\end{bmatrix}_{4 \times 4}
$$

Untuk vektor respon $\mathbf{y} = [445, 500, 395, 405]^\top$:
- $\hat{f}_{\text{OOB}}(\mathbf{X})$ hanya merata-ratakan entri tebal tiap baris: $[423,\; 486,\; 414,\; 416]^\top$.
- $\hat{f}_{\text{in}}(\mathbf{X})$ merata-ratakan seluruh empat kolom tiap baris (termasuk pohon *in-bag* yang hampir menghafal $y_{ij}$): $[432,\; 492{,}5,\; 405{,}5,\; 410{,}5]^\top$.

Terlihat bahwa setiap elemen $\hat{f}_{\text{in}}(\mathbf{X})$ tertarik mendekati $\mathbf{y}$ dibandingkan $\hat{f}_{\text{OOB}}(\mathbf{X})$.

---

### 2. Penurunan Matematis Penyusutan BLUP dan Komponen Ragam akibat Prediksi *In-Sample*

Dari Modul 3 Subtopik 3.3 (`breiman-2001`, hlm. PDF 7, dan `hastie-2009`, hlm. PDF 611 sampai 612), untuk ukuran sampel besar ($N \to \infty$) dan jumlah pohon $B$ cukup besar, peluang satu amatan tidak masuk sampel *bootstrap* adalah $P(A_{(i,j),b} = 0) = (1 - \frac{1}{N})^N \to e^{-1} \approx 0{,}3679$, sedangkan peluang *in-bag* adalah $1 - e^{-1} \approx 0{,}6321$. Dekomposisi eksak prediksi *in-sample* memenuhi:

$$
\hat{f}_{\text{in}}(\mathbf{x}_{ij}) = \frac{B_{ij}^{\text{in}}}{B} \hat{f}_{\text{in-bag}}(\mathbf{x}_{ij}) + \frac{B_{ij}^{\text{OOB}}}{B} \hat{f}_{\text{OOB}}(\mathbf{x}_{ij}) \approx (1 - e^{-1})\hat{f}_{\text{in-bag}}(\mathbf{x}_{ij}) + e^{-1}\hat{f}_{\text{OOB}}(\mathbf{x}_{ij})
$$

Tinjau kondisi batas pada iterasi pertama ($r = 1$, sehingga $\mathbf{y}_i^* = \mathbf{y}_i$) ketika pohon RF ditumbuhkan penuh (*unpruned*) sehingga setiap pohon *in-bag* menghafal amatan latihnya ($\hat{f}_{\text{in-bag}}(\mathbf{x}_{ij}) \approx y_{ij}$).

1. **Penyusutan vektor residual marginal $\mathbf{r}_i = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)$:**
   Gunakan identitas $(1 - e^{-1}) + e^{-1} = 1$:
   $$
   \begin{aligned}
   \mathbf{r}_i^{\text{in}} &= \mathbf{y}_i - \hat{f}_{\text{in}}(\mathbf{X}_i) \\
   &\approx \left[(1 - e^{-1}) + e^{-1}\right]\mathbf{y}_i - (1 - e^{-1})\mathbf{y}_i - e^{-1}\hat{f}_{\text{OOB}}(\mathbf{X}_i) \\
   &= e^{-1}\left(\mathbf{y}_i - \hat{f}_{\text{OOB}}(\mathbf{X}_i)\right) = e^{-1}\,\mathbf{r}_i^{\text{OOB}} \approx 0{,}3679\,\mathbf{r}_i^{\text{OOB}}
   \end{aligned}
   $$

2. **Penyusutan BLUP $\hat{\mathbf{b}}_{i(1)}$ pada Step 1(iv):**
   Substitusikan $\mathbf{r}_i^{\text{in}} \approx e^{-1}\mathbf{r}_i^{\text{OOB}}$ ke rumus BLUP dan gunakan sifat perkalian skalar pada matriks ($\mathbf{A}(c\mathbf{v}) = c(\mathbf{A}\mathbf{v})$):
   $$
   \begin{aligned}
   \hat{\mathbf{b}}_{i(1)}^{\text{in}} &= \hat{\mathbf{D}}_{(0)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} \mathbf{r}_i^{\text{in}} \\
   &\approx \hat{\mathbf{D}}_{(0)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} \left(e^{-1}\mathbf{r}_i^{\text{OOB}}\right) \\
   &= e^{-1}\,\hat{\mathbf{b}}_{i(1)}^{\text{OOB}} \approx 0{,}3679\,\hat{\mathbf{b}}_{i(1)}^{\text{OOB}}
   \end{aligned}
   $$
   Dugaan *random effects* menyusut menjadi hanya sekitar **$36{,}8\%$** dari nilai OOB-nya.

3. **Penyusutan kuadrat residual bersyarat dan suku kuadrat $\hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top$ pada Step 2:**
   Pertama, vektor residual bersyarat juga ikut menyusut oleh faktor skalar $e^{-1}$:
   $$
   \hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{in}} = \mathbf{r}_i^{\text{in}} - \mathbf{Z}_i \hat{\mathbf{b}}_{i(1)}^{\text{in}} \approx e^{-1}\left(\mathbf{r}_i^{\text{OOB}} - \mathbf{Z}_i \hat{\mathbf{b}}_{i(1)}^{\text{OOB}}\right) = e^{-1}\,\hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{OOB}}
   $$
   Selanjutnya, gunakan sifat transposisi perkalian skalar $(c\mathbf{v})^\top (c\mathbf{v}) = c^2 \mathbf{v}^\top \mathbf{v}$ dan $(c\mathbf{u})(c\mathbf{u})^\top = c^2 \mathbf{u}\mathbf{u}^\top$:
   $$
   \left(\hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{in}}\right)^\top \hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{in}} \approx e^{-2} \left(\hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{OOB}}\right)^\top \hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{OOB}} \approx 0{,}1353 \left(\hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{OOB}}\right)^\top \hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{OOB}}
   $$
   $$
   \hat{\mathbf{b}}_{i(1)}^{\text{in}} \left(\hat{\mathbf{b}}_{i(1)}^{\text{in}}\right)^\top \approx e^{-2}\,\hat{\mathbf{b}}_{i(1)}^{\text{OOB}} \left(\hat{\mathbf{b}}_{i(1)}^{\text{OOB}}\right)^\top \approx 0{,}1353\,\hat{\mathbf{b}}_{i(1)}^{\text{OOB}} \left(\hat{\mathbf{b}}_{i(1)}^{\text{OOB}}\right)^\top
   $$
   Karena $e^{-2} \approx 0{,}1353$, kedua suku dominan pada pembaruan $\hat{\sigma}^2_{(1)}$ dan $\hat{\mathbf{D}}_{(1)}$ **anjlok hingga sekitar $86{,}5\%$** ketika pohon tumbuh penuh! Efek berantainya meluas lintas iterasi: karena $\hat{\mathbf{b}}_{i(1)}^{\text{in}}$ terlalu kecil, respon terkoreksi $\mathbf{y}_{i(2)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(1)}^{\text{in}}$ tidak bersih dari efek klaster, sehingga pohon RF pada iterasi berikutnya kembali menyerap variasi klaster ke dalam $\hat{f}_{\text{in}}$.

---

### 3. Perbandingan Spesifikasi Algoritmik dan Operasional

| Aspek Perbandingan | `hajjem-2014` (Algoritma Asli) | `manifoldai/merf` (`merf/merf.py`) |
|---|---|---|
| Prediksi $\hat{f}(\mathbf{X}_i)_{(r)}$ di Step 1(iii) | **OOB** (`oob_prediction_`), wajib untuk mencegah *overfitting* (`hajjem-2014`, hlm. PDF 3 sampai 4) | ***In-sample*** (`self.fe_model.predict(X)`), agar kompatibel dengan semua estimator `scikit-learn` |
| Prediksi *out-of-sample* (`predict(X_new)`) | Rata-rata seluruh $B$ pohon + $\mathbf{Z}_i \hat{\mathbf{b}}_i$ (klaster teramati) atau tanpa $\hat{\mathbf{b}}_i$ (klaster baru) | Sama (`self.fe_model.predict(X_new)` + $\mathbf{Z}_i \hat{\mathbf{b}}_i$ untuk klaster teramati) |
| Kedalaman pohon RF | *Unpruned* (bawaan `randomForest`, `ntree = 300`, hlm. PDF 4) | Bawaan `RandomForestRegressor` (tak dibatasi kedalaman) sehingga sangat rentan kolaps residual jika tidak diatur `max_depth` atau `min_samples_leaf` |
| Batas iterasi dan konvergensi GLL | Minimum $100$ iterasi, maksimum $200$ iterasi, ambang absolut GLL $< 10^{-4}$ (hlm. PDF 5), sedangkan pada data *box office* dipakai $300$ iterasi (hlm. PDF 15) | Bawaan `max_iterations = 20` dan `gll_early_stop_threshold = None` (berhenti tepat pada iterasi ke-$20$ kecuali diubah pengguna) |
| Risiko distorsi $(\hat{\sigma}^2, \hat{\mathbf{D}}, \hat{\mathbf{b}}_i)$ | Rendah (residual OOB realistis) | Tinggi pada pohon dalam (dugaan $\hat{\sigma}^2$ dan $\hat{\mathbf{D}}$ terlalu rendah, variasi klaster terserap ke $\hat{f}_{\text{in}}$) |

#### Perbedaan Kode Kritis pada Step 1(iii) di dalam `fit()`

```python
# Versi manifoldai/merf (bawaan: in-sample, rentan overfitting pada pohon dalam)
self.fe_model.fit(X, y_star)
f_hat = self.fe_model.predict(X)

# Versi setia hajjem-2014 (wajib OOB: memerlukan RandomForestRegressor(oob_score=True))
self.fe_model.fit(X, y_star)
f_hat = self.fe_model.oob_prediction_
```

Catatan penting untuk kasus khusus $B$ sangat kecil: pada `scikit-learn`, jika suatu amatan kebetulan selalu masuk *in-bag* di semua $B$ pohon ($\lvert \mathcal{O}_{ij} \rvert = 0$), entri `oob_prediction_` bernilai `NaN`. Dengan $B \ge 100$ (pada `hajjem-2014` dipakai $B = 300$), peluang satu amatan tidak pernah menjadi OOB adalah $(1 - e^{-1})^{100} \approx 10^{-20}$ (praktis nol).

---

### 4. Contoh Numerik Mini: OOB vs *In-Sample* pada Data yang Sama

Gunakan data dan matriks $\mathbf{A}, \mathbf{T}$ yang persis sama dengan Subtopik 4.2 ($n = 2$ sekolah, $n_1 = n_2 = 2$, $B = 4$ pohon, $\mathbf{y}_1 = [445, 500]^\top$, $\mathbf{y}_2 = [395, 405]^\top$, $\hat{D}_{(0)} = 1$, $\hat{\sigma}^2_{(0)} = 1$, $\hat{D}_{(0)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1} = [\frac{1}{3}, \frac{1}{3}]$, suku koreksi $\hat{\sigma}^2$ sebesar $\frac{2}{3}$, dan suku koreksi $\hat{D}$ sebesar $\frac{1}{3}$).

**Langkah 1: Hitung $\hat{f}_{\text{in}}(\mathbf{X})$ dari seluruh $4$ kolom matriks $\mathbf{T}$.**
Rumus umum: $\hat{f}_{\text{in}}(\mathbf{x}_{ij}) = \frac{1}{B} \sum_{b=1}^{B} T_{(i,j),b}$.
Substitusi tiap siswa:
- Siswa $(1,1)$: $\frac{440 + 420 + 442 + 426}{4} = \frac{1.728}{4} = 432{,}0$.
- Siswa $(1,2)$: $\frac{484 + 500 + 488 + 498}{4} = \frac{1.970}{4} = 492{,}5$.
- Siswa $(2,1)$: $\frac{396 + 412 + 416 + 398}{4} = \frac{1.622}{4} = 405{,}5$.
- Siswa $(2,2)$: $\frac{418 + 404 + 406 + 414}{4} = \frac{1.642}{4} = 410{,}5$.

**Langkah 2: Hitung residual marginal $\mathbf{r}_i^{\text{in}} = \mathbf{y}_i - \hat{f}_{\text{in}}(\mathbf{X}_i)$ dan BLUP $\hat{b}_{i(1)}^{\text{in}}$.**
$$
\mathbf{r}_1^{\text{in}} = \begin{bmatrix} 445 - 432{,}0 \\ 500 - 492{,}5 \end{bmatrix} = \begin{bmatrix} 13{,}0 \\ 7{,}5 \end{bmatrix}, \qquad
\mathbf{r}_2^{\text{in}} = \begin{bmatrix} 395 - 405{,}5 \\ 405 - 410{,}5 \end{bmatrix} = \begin{bmatrix} -10{,}5 \\ -5{,}5 \end{bmatrix}
$$
$$
\hat{b}_{1(1)}^{\text{in}} = \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix} \begin{bmatrix} 13{,}0 \\ 7{,}5 \end{bmatrix} = \frac{20{,}5}{3} = 6{,}8333, \qquad
\hat{b}_{2(1)}^{\text{in}} = \begin{bmatrix} \frac{1}{3} & \frac{1}{3} \end{bmatrix} \begin{bmatrix} -10{,}5 \\ -5{,}5 \end{bmatrix} = \frac{-16{,}0}{3} = -5{,}3333
$$

**Langkah 3: Hitung residual bersyarat $\hat{\boldsymbol{\epsilon}}_{i(1)}^{\text{in}}$ serta pembaruan $\hat{\sigma}^2_{(1)}$ dan $\hat{D}_{(1)}$.**
$$
\hat{\boldsymbol{\epsilon}}_{1(1)}^{\text{in}} = \begin{bmatrix} 13{,}0 - 6{,}8333 \\ 7{,}5 - 6{,}8333 \end{bmatrix} = \begin{bmatrix} 6{,}1667 \\ 0{,}6667 \end{bmatrix}, \qquad
\hat{\boldsymbol{\epsilon}}_{2(1)}^{\text{in}} = \begin{bmatrix} -10{,}5 - (-5{,}3333) \\ -5{,}5 - (-5{,}3333) \end{bmatrix} = \begin{bmatrix} -5{,}1667 \\ -0{,}1667 \end{bmatrix}
$$
Diperoleh $(\hat{\boldsymbol{\epsilon}}_{1(1)}^{\text{in}})^\top \hat{\boldsymbol{\epsilon}}_{1(1)}^{\text{in}} = 38{,}4722$ dan $(\hat{\boldsymbol{\epsilon}}_{2(1)}^{\text{in}})^\top \hat{\boldsymbol{\epsilon}}_{2(1)}^{\text{in}} = 26{,}7222$. Substitusi ke M-step ($N = 4, n = 2$):
$$
\hat{\sigma}^2_{(1),\text{in}} = \frac{1}{4}\left[\left(38{,}4722 + \frac{2}{3}\right) + \left(26{,}7222 + \frac{2}{3}\right)\right] = 16{,}6319
$$
$$
\hat{D}_{(1),\text{in}} = \frac{1}{2}\left[\left(6{,}8333^2 + \frac{1}{3}\right) + \left((-5{,}3333)^2 + \frac{1}{3}\right)\right] = 37{,}9028
$$

**Perbandingan langsung terhadap hasil OOB Subtopik 4.2:**

| Besaran (Iterasi $r = 1$) | OOB (`hajjem-2014`) | *In-Sample* (`manifoldai/merf`) | Penyusutan Relatif |
|---|---:|---:|---:|
| $\hat{b}_{1(1)}$ | $+12{,}00$ | $+6{,}83$ | $-43{,}1\%$ |
| $\hat{b}_{2(1)}$ | $-10{,}00$ | $-5{,}33$ | $-46{,}7\%$ |
| $\hat{\sigma}^2_{(1)}$ | $46{,}83$ | $16{,}63$ | $-64{,}5\%$ |
| $\hat{D}_{(1)}$ | $122{,}33$ | $37{,}90$ | $-69{,}0\%$ |

Bahkan pada contoh mini dengan proporsi *in-bag* hanya $50\%$ ($2$ dari $4$ pohon), $\hat{\sigma}^2_{(1)}$ dan $\hat{D}_{(1)}$ sudah anjlok hampir $65\%$ sampai $69\%$. Pada hutan penuh dengan proporsi *in-bag* $63{,}2\%$, distorsi ini menjadi jauh lebih ekstrem.

---

### 5. Koneksi ke Skripsi (Audit dan *Patch* Implementasi `merf.py` untuk PISA 2025)

1. **Keputusan wajib saat membangun kode MERF skripsi:** ketika menggunakan atau memodifikasi `merf.py` pada tahap pemodelan MERF PISA 2025, kita **tidak boleh** membiarkan `f_hat = self.fe_model.predict(X)` di dalam Step 1(iii) apabila memakai `RandomForestRegressor` dengan pohon dalam. Wajib aktifkan `oob_score=True` dan gunakan `f_hat = self.fe_model.oob_prediction_` di dalam loop EM (sambil tetap memakai `self.fe_model.predict(X_new)` untuk data uji *out-of-sample*).
2. **Keputusan jumlah iterasi dan GLL:** jangan bergantung pada bawaan `max_iterations = 20` milik `manifoldai/merf`. Pantau kurva GLL secara eksplisit (seperti Gambar 7 pada `hajjem-2014`, hlm. PDF 14 sampai 15) hingga stabil, lalu gunakan batas iterasi dan toleransi perubahan GLL yang memadai.
3. **Nilai tambah di sidang skripsi:** kemampuan menjelaskan secara matematis perbedaan `hajjem-2014` (OOB) vs `manifoldai/merf` (*in-sample*) membuktikan bahwa implementasi kode skripsi tidak sekadar memanggil pustaka secara *black-box*, melainkan telah diaudit kesesuaiannya terhadap persamaan artikel penemu metode.

---

## Latihan Cek Pemahaman

1. **Diagnosa kasus *in-sample* pada `manifoldai/merf`:** Anda menjalankan MERF bawaan `manifoldai/merf` pada data PISA 2025 dengan `RandomForestRegressor(n_estimators=300)` tanpa membatasi `max_depth`, lalu mendapati dugaan ragam galat $\hat{\sigma}^2$ dan ragam sekolah $\hat{D}$ jauh lebih kecil daripada hasil `lme4::lmer`. Jelaskan mekanisme matematis penyebabnya (menggunakan faktor $e^{-1}$ dan $e^{-2}$) serta satu perubahan baris kode untuk memperbaikinya.
2. **Kapan `predict(X)` vs `oob_prediction_` dipakai:** Pada implementasi MERF yang benar sesuai `hajjem-2014`, jelaskan secara tegas di bagian mana `oob_prediction_` harus digunakan dan di bagian mana `predict()` (seluruh $B$ pohon) tetap harus digunakan.

---

#### Pembahasan Latihan (Subtopik 4.4)

1. **Diagnosa penyebab $\hat{\sigma}^2$ dan $\hat{D}$ terlalu kecil pada `manifoldai/merf` dan perbaikannya:**
   - **Penyebab matematis:** bawaan `manifoldai/merf` memanggil prediksi *in-sample* `self.fe_model.predict(X)` pada Step 1(iii). Karena `RandomForestRegressor` menumbuhkan pohon penuh (*unpruned*) tanpa batas `max_depth`, sekitar $63{,}2\%$ ($1 - e^{-1}$) pohon *in-bag* hampir menghafal respon latihnya ($\hat{f}_{\text{in-bag}}(\mathbf{x}_{ij}) \approx y_{ij}^*$). Akibatnya, residual marginal $\mathbf{r}_i^{\text{in}} = \mathbf{y}_i - \hat{f}_{\text{in}}(\mathbf{X}_i)$ dan dugaan BLUP $\hat{\mathbf{b}}_{i(1)}^{\text{in}}$ menyusut ke sekitar $e^{-1} \approx 36{,}8\%$ dari nilai OOB-nya. Ketika masuk ke pembaruan komponen ragam Step 2, suku kuadrat $\hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i$ dan $\hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top$ menyusut kuadratis menjadi $e^{-2} \approx 13{,}5\%$ (hilang $\approx 86{,}5\%$), sehingga $\hat{\sigma}^2$ dan $\hat{D}$ anjlok jauh di bawah hasil `lme4::lmer`.
   - **Perbaikan satu baris kode:** aktifkan `oob_score=True` pada `RandomForestRegressor(n_estimators=300, oob_score=True)` lalu ganti `f_hat = self.fe_model.predict(X)` di dalam loop EM (`fit()`) menjadi `f_hat = self.fe_model.oob_prediction_`.

2. **Pemisahan tegas penggunaan `oob_prediction_` vs `predict()`:**
   - **`oob_prediction_` wajib digunakan di dalam loop EM (`fit()`, Step 1(iii)):** saat mengestimasi $\hat{f}(\mathbf{X}_i)_{(r)}$ bagi amatan latih yang baru saja dipakai melatih hutan RF, agar residual $\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}$ tidak terdistorsi oleh *overfitting* *in-sample* (`hajjem-2014`, Bagian 2, hlm. PDF 3 sampai 4).
   - **`predict(X_new)` (rata-rata seluruh $B$ pohon) wajib digunakan pada tahap inferensi *out-of-sample* (`predict()`):** saat memprediksi amatan uji baru (baik pada klaster teramati maupun klaster baru). Amatan uji tersebut tidak pernah masuk sampel *bootstrap* pohon mana pun sehingga seluruh $B$ pohon aman dan optimal untuk dirata-ratakan (ragam prediksi $1/B$ lebih kecil daripada memakai sekitar $B/3$ pohon).

