# SILABUS.md — Peta Belajar Metodologi MERF, PV, dan Bobot Dua Level

Prinsip: **1 sumber primer utama per modul**, dibedah secara detil dari definisi
formal, penurunan matematis (LaTeX), contoh numerik mini, hingga koneksi ke
skripsi. Artikel terapan hanya disinggung singkat sebagai konteks.

---

## Modul 0 — Penyegaran Fondasi: OLS/GLS, Normal Multivariat, dan MLE

- **Tujuan:** Menutup celah fondasi aljabar matriks, distribusi normal multivariat, dan *maximum likelihood estimation* (MLE) sebelum masuk ke penurunan LMM dan algoritma EM.
- **Sumber pendamping di `ref/`:** `demidenko-2013` (notasi matriks dan GLS/MLE pada bab awal serta lampiran matriks).
- **Subtopik:**
  1. Aljabar matriks OLS saat galat berkorelasi ($\operatorname{Cov}(\boldsymbol{\epsilon}) = \mathbf{V} \neq \sigma^2 \mathbf{I}$): bukti $\hat{\boldsymbol{\beta}}_{\text{OLS}}$ tetap tak bias namun ragamnya berubah, serta pengantar *generalized least squares* (GLS).
  2. Distribusi normal multivariat (bentuk kuadratik, determinan, dan distribusi bersyarat dua vektor normal) serta prinsip *maximum likelihood estimation* (MLE) yang dipakai langsung pada LMM dan EM.

---

## Modul 1 — *Linear Mixed Models* (LMM), Komponen Ragam, dan BLUP

- **Sumber utama di `ref/`:** `demidenko-2013` (*Mixed Models: Theory and
  Applications with R*) — buku teks matematis utuh.
- **Catatan sumber hulu:** artikel klasik LME adalah Laird & Ware (1982) (belum
  ada di `ref/`; status: *diputuskan nanti*). Penurunan lengkap ML, REML, dan
  BLUP sudah tercakup di `demidenko-2013`.
- **Subtopik:**
  1. Model umum $\mathbf{y}_i = \mathbf{X}_i \boldsymbol{\beta} + \mathbf{Z}_i \mathbf{b}_i + \boldsymbol{\epsilon}_i$, asumsi distribusi, dan struktur kovarians $\mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \mathbf{R}_i$.
  2. Komponen ragam ($\sigma^2, \tau^2, \mathbf{D}$), *intraclass correlation coefficient* (ICC), dan *design effect* klaster.
  3. Estimasi *fixed effects* (GLS) serta penurunan *best linear unbiased predictor* (BLUP) $\hat{\mathbf{b}}_i$ dan efek *shrinkage*.
  4. Perbedaan *maximum likelihood* (ML) dan *restricted maximum likelihood* (REML).

---

## Modul 2 — Algoritma EM pada *Linear Mixed Models*

- **Sumber utama di `ref/`:** `demidenko-2013` (Bab 2 Bagian 2.12, hlm. PDF
  118–120) untuk penurunan matematis EM pada LMM, didampingi `hajjem-2011`
  (Bagian 2.1, hlm. PDF 2) untuk notasi EM tak terskala yang langsung diwarisi
  oleh MERT dan MERF, serta `wu-2010` (Bab 3 Bagian 3.4.1, hlm. PDF 121–123)
  untuk pengantar konsep *incomplete data*.
- **Catatan sumber hulu:** `hajjem-2011` dan `hajjem-2014` merujuk ke Wu & Zhang
  (2006, Sec. 2.2.5) serta Dempster, Laird, & Rubin (1977) (belum ada di `ref/`;
  keputusan pengguna: **lanjut dengan sumber tersedia di `ref/`**, `demidenko-2013`
  sebagai sumber utama).
- **Subtopik:**
  1. Mengapa $\mathbf{b}_i$ diperlakukan sebagai data tak teramati (*incomplete data*).
  2. Penurunan E-step: ekspektasi bersyarat $\mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]$ dan kovarians bersyarat $\operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i)$.
  3. Penurunan M-step: rumus pembaruan $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ beserta arti suku koreksi *trace*.
  4. Kriteria konvergensi *log-likelihood* dan *generalized log-likelihood* (GLL).

---

## Modul 3 — CART, *Random Forest*, OOB, dan `sample_weight`

- **Sumber utama di `ref/`:** `breiman-2001` (*Random Forests*, artikel asli
  penemu RF), dengan `hastie-2009` (*The Elements of Statistical Learning*)
  untuk bagian CART.
- **Catatan sumber hulu:** untuk RF sudah sumber primer asli (`breiman-2001`).
  Untuk CART, buku aslinya adalah Breiman et al. (1984) (belum ada di `ref/`;
  keputusan pengguna: **lanjut dengan sumber tersedia di `ref/`**, memakai
  `hastie-2009` untuk CART regresi dan `breiman-2001` untuk RF).
- **Subtopik:**
  1. Pemisahan rekursif pada CART (kriteria penurunan MSE/*impurity*) dan alasan
     pohon tunggal tidak stabil.
  2. *Bagging*, pemilihan acak prediktor ($m_{\text{try}}$), dan pembentukan
     hutan pada *random forest*.
  3. Mekanisme prediksi *out-of-bag* (OOB) dan perbedaannya dengan prediksi
     *in-sample*.
  4. Penghitungan *variable importance* dan cara kerja argumen `sample_weight`
     di `scikit-learn` (pembobotan *impurity* dan daun vs *bootstrap* seragam).

---

## Modul 4 — Eskalasi MERT, RE-EM *Tree*, dan MERF

- **Sumber utama di `ref/`:** `hajjem-2014` (*Mixed-effects random forest for
  clustered data*, artikel asli MERF), didahului `hajjem-2011` (MERT) dan
  `sela-2012` (RE-EM *tree*).
- **Catatan sumber hulu:** **100% lengkap dari sumber primer aslinya di `ref/`.**
- **Subtopik:**
  1. Bagaimana MERT (`hajjem-2011`) dan RE-EM *tree* (`sela-2012`) mengganti
     $\mathbf{X}_i \boldsymbol{\beta}$ dengan pohon tunggal CART di dalam loop EM/REML.
  2. Bedah penuh `Step 0`–`Step 3` pada MERF (`hajjem-2014` hlm. 3–4): respons
     terkoreksi $\mathbf{y}_i^*$, prediksi OOB $\hat{f}(\mathbf{X}_i)$, BLUP
     $\hat{\mathbf{b}}_i$, pembaruan $\hat{\sigma}^2$ dan $\hat{\mathbf{D}}$,
     serta kriteria GLL.
  3. Prediksi untuk klaster teramati vs klaster baru.
  4. Bedah perbedaan `hajjem-2014` (OOB) vs `manifoldai/merf` (*in-sample*).

---

## Modul 5 — *Plausible Values* dan *Rubin's Rules*

- **Sumber primer utama:** `rubin-1987` (*Multiple Imputation for Nonresponse in
  Surveys*, Bab 3; file sementara di root: `Donald B. Rubin_1987.pdf`),
  `von-davier-2009` (*What are plausible values and why are they useful?*,
  IERI Monograph Series Vol. 2; file sementara di root:
  `IERI_Monograph_Volume_02_Chapter_01.pdf`), dan `oecd-2024-pisa2022-tr`
  (Bab 11, PDF hlm. 220–228), didampingi `huang-2024-pv`,
  `oecd-2026-pisa2025-tr-draft` (Bab 14 & 25), dan `nguyen-kelley-2018`.
- **Catatan sumber hulu:** Rubin (1987) dan von Davier, Gonzalez, & Mislevy
  (2009) sudah disediakan pengguna di root proyek (menunggu dipindahkan ke
  `Referensi/`). Opsional lanjutan (belum ada di `ref/`): Mislevy (1991),
  Barnard & Rubin (1999), dan Li dkk. (1991) / Schafer (1997).
- **Subtopik:**
  1. Sifat laten skor kemampuan PISA (model *item response* dikondisikan pada
     latar belakang) dan 10 tarikan distribusi posterior (*plausible values*).
  2. Mengapa memakai 1 PV atau merata-ratakan 10 PV menghasilkan galat baku yang
     terlalu rendah dan mendistorsi ketepatan prediktif.
  3. Penurunan rumus *Rubin's rules*: rata-rata titik $\bar{Q}$, ragam dalam
     imputasi $\bar{U}$, ragam antar imputasi $B$, dan ragam total $T$.
  4. Penerapan pooling 10 PV pada HLM (fungsi *wrapper* `mixPV` tutorial Huang di
     atas `WeMix::mix` vs pooling manual karena `WeMix` 4.0.3 tidak mengekspor
     `mixPV`) vs MERF (tanpa BRR-Fay / Opsi A).

---

## Modul 6 — Bobot Sampling Dua Level (*Pseudo-ML*) dan Integrasi ke MERF

- **Sumber primer utama di `ref/`:** `pfeffermann-1998` (*Weighting for unequal
  selection probabilities in multilevel models*, JRSS-B) dan `rabe-hesketh-2006`
  (*Multilevel modelling of complex survey data*, JRSS-A), didampingi
  `mang-2021` (simulasi struktur sampling PISA) dan `nguyen-kelley-2018`
  (operasional `EdSurvey`/`WeMix`).
- **Catatan sumber hulu:** **100% lengkap dari sumber primer aslinya di `ref/`**
  (`pfeffermann-1998` dan `rabe-hesketh-2006` sudah ditambahkan ke `Referensi/`).
- **Subtopik:**
  1. Desain *multistage stratified cluster sampling* (PPS) PISA, bobot sekolah
     `W_NRASCHBWT`, bobot siswa final `W_FSTUWT`, dan bobot kondisional.
  2. Mengapa `W_FSTUWT` mentah salah pada pemodelan multilevel dua level, serta
     rumus penskalaan *Scaled Weights: Cluster* (Metode 1) vs *ECluster* (Metode 2).
  3. Penurunan *pseudo-maximum likelihood* dua level: di mana bobot level-1
     ($\mathbf{W}_i$) dan bobot level-2 ($w_i^{(2)}$) masuk ke $\mathbf{V}_i$,
     $\hat{\mathbf{b}}_i$, $\hat{\mathbf{D}}$, $\hat{\sigma}^2$, dan GLL.
  4. Integrasi ke algoritma MERF (*patch* `merf.py`): opsi bobot pada langkah RF
     (kandidat A/B/C), kriteria konvergensi, dan protokol uji verifikasi kasus
     linear terhadap `WeMix`.
