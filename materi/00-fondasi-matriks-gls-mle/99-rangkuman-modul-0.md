# Modul 0: Rangkuman Key Takeaways

## Fondasi Aljabar Matriks OLS/GLS, Normal Multivariat, dan MLE

---

### 1. Benang Merah Modul

Modul 0 membangun tiga fondasi matematis yang menjadi prasyarat mutlak sebelum membedah *linear mixed models* (LMM) dan algoritma EM. Pertama, ketika pengamatan di dalam klaster saling berkorelasi ($\operatorname{Cov}(\boldsymbol{\epsilon}) = \mathbf{V} \neq \sigma^2\mathbf{I}_N$), estimator OLS tetap tak bias tetapi tidak lagi efisien dan galat baku klasiknya salah, sehingga dibutuhkan *generalized least squares* (GLS). Kedua, distribusi normal multivariat menyediakan bentuk kuadratik $(\mathbf{y}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{y}-\boldsymbol{\mu})$ dan determinan $\ln|\boldsymbol{\Sigma}|$ yang menjadi inti *maximum likelihood estimation* (MLE). Ketiga, teorema distribusi bersyarat dua vektor normal menjadi jembatan aljabar langsung menuju *best linear unbiased predictor* (BLUP) di Modul 1 dan E-step di Modul 2.

---

### 2. Tabel Rumus Inti Siap Kutip

| Konsep | Persamaan Final | Dimensi / Keterangan | Sumber Terverifikasi |
|---|---|---|---|
| Estimator OLS dan ragam sebenarnya saat galat berkorelasi | $\hat{\boldsymbol{\beta}}_{\text{OLS}} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, $\operatorname{Cov}(\hat{\boldsymbol{\beta}}_{\text{OLS}}) = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{V}\mathbf{X}(\mathbf{X}^\top\mathbf{X})^{-1}$ | $\mathbf{X} \in \mathbb{R}^{N \times p}$, $\mathbf{V} \in \mathbb{R}^{N \times N}$ simetris definit positif | `demidenko-2013`, Bab 3 Bagian 3.6.1, hlm. PDF 168 |
| Estimator GLS dan ragamnya | $\hat{\boldsymbol{\beta}}_{\text{GLS}} = (\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{y}$, $\operatorname{Cov}(\hat{\boldsymbol{\beta}}_{\text{GLS}}) = (\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{X})^{-1}$ | Setara OLS pada data tertransformasi $\mathbf{V}^{-1/2}\mathbf{y}$ (*whitening*) | `demidenko-2013`, Bab 2 Bagian 2.4.2, hlm. PDF 101 |
| *Log-likelihood* normal multivariat | $\ell(\boldsymbol{\theta}) = -\frac{N}{2}\ln(2\pi) - \frac{1}{2}\ln\lvert\mathbf{V}\rvert - \frac{1}{2}(\mathbf{y}-\mathbf{X}\boldsymbol{\beta})^\top\mathbf{V}^{-1}(\mathbf{y}-\mathbf{X}\boldsymbol{\beta})$ | Basis MLE untuk LMM dan komponen ragam | `demidenko-2013`, Bab 2 Bagian 2.2.2, Pers. 2.15 & 2.19, hlm. PDF 78–79 |
| Distribusi bersyarat normal multivariat | $\mathbf{u}\mid\mathbf{v} \sim \mathcal{N}\!\left(\boldsymbol{\mu}_u + \boldsymbol{\Sigma}_{uv}\boldsymbol{\Sigma}_{vv}^{-1}(\mathbf{v}-\boldsymbol{\mu}_v),\; \boldsymbol{\Sigma}_{uu} - \boldsymbol{\Sigma}_{uv}\boldsymbol{\Sigma}_{vv}^{-1}\boldsymbol{\Sigma}_{vu}\right)$ | Menurunkan langsung $\mathbb{E}[\mathbf{b}_i\mid\mathbf{y}_i]$ dan $\operatorname{Cov}(\mathbf{b}_i\mid\mathbf{y}_i)$ | `demidenko-2013`, Bab 3 Bagian 3.7, hlm. PDF 175–178 |

---

### 3. Poin Kritis dan Jebakan Umum (*Watch-Outs*)

1. **OLS pada data terklaster bukan bias pada titik dugaan, melainkan salah pada inferensi:** Banyak tulisan keliru menyebut OLS "bias" ketika galat berkorelasi. Faktanya, $\mathbb{E}[\hat{\boldsymbol{\beta}}_{\text{OLS}}] = \boldsymbol{\beta}$ selama $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$. Masalah utamanya adalah ragam $\hat{\boldsymbol{\beta}}_{\text{OLS}}$ bukan $\sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}$, sehingga *standard error* klasik terlalu kecil, uji-$t$ meleset, dan interval kepercayaan terlalu sempit.
2. **Ketakbiasan EGLS/FGLS pada sampel kecil:** Ketika $\mathbf{V}$ tidak diketahui dan diganti dugaan $\hat{\mathbf{V}}$ (seperti pada ML/REML), $\hat{\boldsymbol{\beta}}_{\text{EGLS}}$ **tetap tak bias** pada distribusi galat simetris (Lemma 16 dan Theorem 17, `demidenko-2013`, Bab 3 Bagian 3.6.1, hlm. PDF 168–169), meskipun ragam sejatinya sedikit lebih besar daripada $(\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{X})^{-1}$ karena ketidakpastian estimasi $\hat{\mathbf{V}}$.
3. **Alasan $\mathbf{V}^{-1/2}$ selalu ada:** Karena matriks kovarians $\mathbf{V}$ simetris definit positif, seluruh nilai eigennya bernilai positif ($\lambda_k > 0$), sehingga dekomposisi spektral menjamin keberadaan invers $\mathbf{V}^{-1}$ dan akar invers $\mathbf{V}^{-1/2}$.

---

### 4. Pemetaan Langsung ke Skripsi

- **Bab 1 dan Bab 2 (Justifikasi metode):** Alasan formal mengapa regresi linear biasa (OLS) dan *random forest* standar yang mengasumsikan pengamatan independen tidak memadai untuk data PISA 2025 (siswa tersarang dalam sekolah).
- **Bab 2 (Landasan teori):** Fungsi *log-likelihood* normal multivariat dan distribusi bersyarat normal multivariat menjadi batu loncatan langsung ke estimasi LMM (HLM/`WeMix`) dan algoritma EM pada MERF.
- **Implementasi kode:** Operasi perkalian $\mathbf{V}_i^{-1}$ dan evaluasi $\ln|\mathbf{V}_i|$ adalah inti komputasi setiap iterasi estimasi parameter pada LMM dan MERF.

---

### 5. Pertanyaan Sidang Khas dan Kerangka Jawaban

1. **Penguji:** *"Kalau OLS tetap tak bias pada data siswa dalam sekolah, mengapa tidak pakai OLS saja?"*
   **Kerangka jawaban:** Meskipun dugaan koefisien $\hat{\boldsymbol{\beta}}_{\text{OLS}}$ tetap tak bias, korelasi antar siswa dalam sekolah membuat estimator OLS tidak lagi efisien (ragam lebih besar daripada GLS) dan rumus *standard error* klasiknya $\sigma^2(\mathbf{X}^\top\mathbf{X})^{-1}$ tidak valid. Akibatnya, uji signifikansi berisiko tinggi menghasilkan kesimpulan positif palsu (*inflated Type I error*).
2. **Penguji:** *"Di mana peran distribusi normal multivariat pada MERF padahal random forest bersifat nonparametrik?"*
   **Kerangka jawaban:** Pada MERF, hanya komponen *fixed effects* $f(\mathbf{X}_i)$ yang didekati secara nonparametrik oleh *random forest*, sedangkan *random effects* $\mathbf{b}_i$ dan galat $\boldsymbol{\epsilon}_i$ tetap mengikuti asumsi normal multivariat. Teorema distribusi bersyarat normal multivariat itulah yang menurunkan rumus prediksi BLUP $\hat{\mathbf{b}}_i$ dan ragam bersyarat $\boldsymbol{\Omega}_i$ pada setiap iterasi EM.
