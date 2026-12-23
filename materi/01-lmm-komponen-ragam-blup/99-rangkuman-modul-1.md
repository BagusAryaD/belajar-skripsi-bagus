# Modul 1: Rangkuman Key Takeaways

## Linear Mixed Models (LMM), Komponen Ragam, BLUP, dan ML vs REML

---

### 1. Benang Merah Modul

Modul 1 memformalkan struktur data hierarkis dua level (siswa tersarang dalam sekolah) melalui *linear mixed models* (LMM). Dengan memisahkan *fixed effects* ($\mathbf{X}_i\boldsymbol{\beta}$) dan *random effects* ($\mathbf{Z}_i\mathbf{b}_i$), LMM secara otomatis membentuk matriks kovarians marginal blok-diagonal $\mathbf{V}_i = \mathbf{Z}_i\mathbf{D}\mathbf{Z}_i^\top + \sigma^2\mathbf{I}_{n_i}$ yang menangkap korelasi antar siswa di sekolah yang sama. Proporsi ragam antar sekolah diukur lewat ICC dan *design effect*. Pada tahap estimasi, $\boldsymbol{\beta}$ diduga lewat GLS, $\mathbf{b}_i$ diprediksi lewat BLUP dengan efek *shrinkage* menuju nol, sedangkan komponen ragam $(\sigma^2, \mathbf{D})$ diduga dengan ML atau REML.

---

### 2. Tabel Rumus Inti Siap Kutip

| Konsep | Persamaan Final | Dimensi / Keterangan | Sumber Terverifikasi |
|---|---|---|---|
| Model umum LMM (Laird & Ware) | $\mathbf{y}_i = \mathbf{X}_i\boldsymbol{\beta} + \mathbf{Z}_i\mathbf{b}_i + \boldsymbol{\epsilon}_i$, $\mathbf{b}_i \sim \mathcal{N}_q(\mathbf{0}, \mathbf{D})$, $\boldsymbol{\epsilon}_i \sim \mathcal{N}_{n_i}(\mathbf{0}, \sigma^2\mathbf{I}_{n_i})$ | $\mathbf{y}_i \in \mathbb{R}^{n_i \times 1}$, $\mathbf{X}_i \in \mathbb{R}^{n_i \times p}$, $\mathbf{Z}_i \in \mathbb{R}^{n_i \times q}$, $\mathbf{b}_i \perp \boldsymbol{\epsilon}_i$ | `demidenko-2013`, Bab 2 Bagian 2.2.1, Pers. 2.5, hlm. PDF 75–77 |
| Kovarians marginal sekolah ke-$i$ | $\mathbf{V}_i = \operatorname{Cov}(\mathbf{y}_i) = \mathbf{Z}_i\mathbf{D}\mathbf{Z}_i^\top + \sigma^2\mathbf{I}_{n_i}$ | $\mathbf{V} = \operatorname{diag}(\mathbf{V}_1, \dots, \mathbf{V}_M)$ blok-diagonal | `demidenko-2013`, Bab 2 Bagian 2.2.1, hlm. PDF 76 |
| ICC dan *design effect* (DEFF) | $\text{ICC} = \rho_I = \frac{\tau_0^2}{\tau_0^2 + \sigma^2}$, $\text{DEFF} = 1 + (\bar{n} - 1)\text{ICC}$ | $\tau_0^2$ ragam antar sekolah, $\sigma^2$ ragam dalam sekolah, $\bar{n}$ rata-rata ukuran klaster | `demidenko-2013`, Bab 1 Bagian 1.1, hlm. PDF 34; `snijders-2012`, Bagian 4 & 11, hlm. PDF 12–13, 75–77 |
| Estimator GLS $\hat{\boldsymbol{\beta}}$ | $\hat{\boldsymbol{\beta}}_{\text{GLS}} = \left(\sum_{i=1}^{M}\mathbf{X}_i^\top\mathbf{V}_i^{-1}\mathbf{X}_i\right)^{-1}\left(\sum_{i=1}^{M}\mathbf{X}_i^\top\mathbf{V}_i^{-1}\mathbf{y}_i\right)$ | Terurai menjadi jumlah $M$ blok sekolah | `demidenko-2013`, Bab 2 Bagian 2.2.4, Pers. 2.28, hlm. PDF 80 |
| Prediktor BLUP $\hat{\mathbf{b}}_i$ dan *shrinkage* | $\hat{\mathbf{b}}_i = \mathbf{D}\mathbf{Z}_i^\top\mathbf{V}_i^{-1}(\mathbf{y}_i - \mathbf{X}_i\hat{\boldsymbol{\beta}})$; untuk $q=1$: $\hat{b}_i = \lambda_i(\bar{y}_i - \hat{\beta}_0)$, $\lambda_i = \frac{n_i\tau_0^2}{n_i\tau_0^2 + \sigma^2}$ | $\lambda_i \in (0, 1)$ menarik dugaan klaster kecil menuju $0$ | `demidenko-2013`, Bab 3 Bagian 3.7, Pers. 3.51, hlm. PDF 175–176 |
| Identitas Woodbury (reduksi dimensi) | $\mathbf{V}_i^{-1} = \sigma^{-2}\mathbf{I}_{n_i} - \sigma^{-2}\mathbf{Z}_i\mathbf{D}(\sigma^2\mathbf{I}_q + \mathbf{Z}_i^\top\mathbf{Z}_i\mathbf{D})^{-1}\mathbf{Z}_i^\top$ | Mengubah invers $n_i \times n_i$ menjadi invers $q \times q$ | `demidenko-2013`, Bab 2 Bagian 2.2.3, Pers. 2.21, hlm. PDF 79 |
| *Log-likelihood* REML | $\ell_{\text{REML}}(\mathbf{D}, \sigma^2) = \ell_{\text{ML}}(\hat{\boldsymbol{\beta}}_{\text{GLS}}, \mathbf{D}, \sigma^2) - \frac{1}{2}\ln\lvert\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{X}\rvert$ | Menghilangkan bias derajat bebas $p$ pada dugaan ragam | `demidenko-2013`, Bab 2 Bagian 2.2.6, Pers. 2.49–2.50, hlm. PDF 87–88 |

---

### 3. Poin Kritis dan Jebakan Umum (*Watch-Outs*)

1. **Mengapa sekolah dimodelkan sebagai *random effects* (bukan variabel dummy *fixed effects*):** Pada data PISA dengan ratusan sekolah ($M \approx 419$), variabel dummy akan memakan ratusan parameter, tidak dapat memasukkan variabel prediktor level sekolah (kolinear sempurna dengan dummy), dan tidak dapat menggeneralisasi ke sekolah baru di luar sampel. *Random effects* cukup menduga komponen ragam $\mathbf{D}$ dan meminjam kekuatan lintas sekolah (*partial pooling*).
2. **Aturan ketat perbandingan model ML vs REML:** Jangan pernah membandingkan dua model yang berbeda spesifikasi *fixed effects*-nya menggunakan uji rasio *likelihood* (LRT) atau AIC/BIC berbasis REML, karena ruang kontras residual REML berubah ketika matriks $\mathbf{X}$ berubah. Gunakan **ML** untuk perbandingan *fixed effects*, dan **REML** untuk melaporkan komponen ragam akhir LMM (`demidenko-2013`, Bab 2 Bagian 2.2.7, hlm. PDF 89).
3. **Kesetaraan asimtotik ML dan REML:** Pada sampel besar ($N \gg p$, seperti PISA 2025 dengan $N \approx 13\,250$ dan $p \approx 20$), selisih ML dan REML menyusut menuju nol (`demidenko-2013`, Bab 3 Bagian 3.6.3, Proposition 19, hlm. PDF 174).

---

### 4. Pemetaan Langsung ke Skripsi

- **Bab 1 & Bab 3 (Evaluasi struktur klaster):** Nilai ICC dan *design effect* dari *null model* PISA 2025 menjadi bukti empiris utama bahwa variabilitas skor sains antar sekolah substansial sehingga pemodelan multilevel wajib digunakan.
- **Bab 2 & Bab 3 (Model pembanding HLM):** Seluruh kerangka LMM, GLS, BLUP, dan ML/REML adalah fondasi model pembanding HLM (`WeMix`) terhadap MERF.
- **Jembatan ke MERF:** Rumus BLUP $\hat{\mathbf{b}}_i = \mathbf{D}\mathbf{Z}_i^\top\mathbf{V}_i^{-1}(\mathbf{y}_i - \hat{f}(\mathbf{X}_i))$ dan identitas reduksi dimensi Woodbury diwarisi langsung oleh MERF. Karena *random forest* tidak memiliki matriks desain linear $\mathbf{X}$ tetap, MERF memakai pendekatan **ML** (yang selisihnya sangat kecil dari REML pada ukuran sampel PISA).

---

### 5. Pertanyaan Sidang Khas dan Kerangka Jawaban

1. **Penguji:** *"Kenapa efek sekolah dijadikan random effects, bukan variabel dummy saja?"*
   **Kerangka jawaban:** Pertama, tujuan penelitian adalah menggeneralisasi ke populasi sekolah (bukan mengestimasi ratusan intersep sekolah sampel satu per satu). Kedua, variabel dummy akan kolinear sempurna dengan prediktor level sekolah sehingga efek karakteristik sekolah tidak dapat diestimasi. Ketiga, *random effects* menghasilkan prediksi BLUP yang lebih stabil pada sekolah berukuran kecil berkat mekanisme *shrinkage*.
2. **Penguji:** *"Bukankah ML bias ke bawah untuk komponen ragam, lalu mengapa MERF memakai ML dan bukan REML?"*
   **Kerangka jawaban:** REML membutuhkan suku koreksi $-\frac{1}{2}\ln|\mathbf{X}^\top\mathbf{V}^{-1}\mathbf{X}|$ yang bergantung pada matriks desain linear $\mathbf{X}$ berdimensi $N \times p$ yang tetap. Pada MERF, bagian *fixed effects* didekati secara nonparametrik oleh *random forest* sehingga matriks $\mathbf{X}$ tersebut tidak ada. Namun sesuai Proposition 19 (`demidenko-2013`, hlm. PDF 174), ML dan REML setara secara asimtotik, dan pada skala data PISA ($N \gg p$) selisih derajat bebasnya sangat kecil.
