# Modul 6.5: Peta Banding Tanpa Bobot vs Berbobot Dua Level

## Subtopik 6.5: Perbandingan *Side-by-Side* LMM, EM, *Random Forest*, MERF, serta Seluruh Kandidat Desain Bobot

**Tujuan dokumen:** menyatukan seluruh konsep Modul 1 sampai Modul 4 (tanpa bobot) berdampingan langsung dengan Modul 6.1 sampai Modul 6.4 (berbobot dua level) agar terlihat jelas **apa yang berubah**, **apa yang tetap sama**, dan **bagaimana setiap kandidat desain bobot bekerja**.
**Sumber acuan:** `demidenko-2013` (Modul 1 sampai 2), `breiman-2001` dan `hastie-2009` (Modul 3), `hajjem-2014` (Modul 4), `pfeffermann-1998`, `rabe-hesketh-2006`, `mang-2021`, `nguyen-kelley-2018` (Modul 6), serta `../Analisis/scie/DECISIONS.md`.

---

### 1. Peta Besar: Di Mana Bobot Masuk pada LMM, RF, dan MERF?

Secara ringkas, menambahkan bobot sampling dua level ($w_i^{(2)}$ untuk sekolah dan $\mathbf{W}_i^*$ untuk siswa terskala) **tidak mengubah arsitektur dasar** LMM, RF, maupun MERF. Yang berubah hanyalah **cara setiap amatan dan setiap sekolah diberi porsi kontribusi** pada persamaan estimasi:

| Komponen Model | Tanpa Bobot (Modul 1 sampai 4) | Berbobot Dua Level (Modul 6) | Bobot yang Bekerja |
|---|---|---|---|
| **LMM / E-step** ($\mathbf{R}_i, \mathbf{V}_i, \hat{\mathbf{b}}_i, \mathbf{C}_i$) | Semua siswa dalam sekolah punya galat homogen $\sigma^2 \mathbf{I}_{n_i}$ | Galat siswa diboboti menjadi $\sigma^2 (\mathbf{W}_i^*)^{-1}$ | **Hanya Level-1 ($\mathbf{W}_i^*$)** |
| **LMM / M-step** ($\hat{\mathbf{D}}, \hat{\sigma}^2$) & $\hat{\boldsymbol{\beta}}$ | Semua sekolah punya porsi sama ($1/m$) | Sekolah diboboti $w_i^{(2)}$, siswa dalam sekolah diboboti $\mathbf{W}_i^*$ | **Level-2 ($w_i^{(2)}$) & Level-1 ($\mathbf{W}_i^*$)** |
| ***Random Forest*** (`scikit-learn`) | Semua siswa sama rata pada *split* MSE dan rata-rata *leaf node* | *Split* MSE dan rata-rata *leaf node* memakai `sample_weight` (*bootstrap* tetap seragam) | **Vektor bobot RF ($\mathbf{w}_{\text{RF}}$)** |
| **MERF** (`Step 0` sampai `Step 3`) | RF biasa + OOB + E-step/M-step tanpa bobot + $\text{GLL}$ | RF berbobot + OOB + E-step/M-step berbobot + $\text{GLL}_w$ | **Keduanya + $\mathbf{w}_{\text{RF}}$** |

**Uji konsistensi universal:** apabila seluruh $w_i^{(2)} = 1$ dan seluruh $\mathbf{W}_i^* = \mathbf{I}_{n_i}$, maka setiap persamaan pada kolom kanan **menyusut persis kembali** menjadi persamaan pada kolom kiri.

---

### 2. Perbandingan *Side-by-Side*: LMM dan Algoritma EM (Modul 1 sampai 2 vs Modul 6.3)

| Komponen | Tanpa Bobot (Modul 1 sampai 2) | Berbobot Dua Level (Modul 6.3) | Inti Perubahan |
|---|---|---|---|
| **Fungsi objektif** | $\ell = \sum_{i=1}^{m} \ln \int \prod_j f(y_{ij}\lvert \mathbf{b}_i)\, g(\mathbf{b}_i)\, d\mathbf{b}_i$ | $\ell_{\text{PML}} = \sum_{i=1}^{m} w_i^{(2)} \ln \int \exp\!\left\{\sum_j w_{j\lvert i}^* \ln f(y_{ij}\lvert \mathbf{b}_i)\right\} g(\mathbf{b}_i)\, d\mathbf{b}_i$ | $w_{j\lvert i}^*$ menduplikasi siswa di dalam integral, $w_i^{(2)}$ menduplikasi sekolah di luar integral (`rabe-hesketh-2006`, PDF hlm. 6 sampai 7). |
| **Kovarians galat level-1** | $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}$ | $\mathbf{R}_{i,w} = \sigma^2 (\mathbf{W}_i^*)^{-1}$ | Siswa berbobot $w_{j\lvert i}^*$ lebih besar memiliki ragam efektif $\sigma^2 / w_{j\lvert i}^*$ lebih kecil (lebih didengar). |
| **Kovarians marginal klaster** | $\mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$ | $\mathbf{V}_{i,w} = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 (\mathbf{W}_i^*)^{-1}$ | Tetap simetris definit positif selama $w_{j\lvert i}^* > 0$. |
| ***Fixed effects* GLS** (LMM) | $\hat{\boldsymbol{\beta}} = \left(\sum_i \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{X}_i\right)^{-1} \left(\sum_i \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{y}_i\right)$ | $\hat{\boldsymbol{\beta}}_{\text{PML}} = \left(\sum_i w_i^{(2)} \mathbf{X}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{X}_i\right)^{-1} \left(\sum_i w_i^{(2)} \mathbf{X}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{y}_i\right)$ | Penjumlahan antar-sekolah dikalikan $w_i^{(2)}$ dan $\mathbf{V}_i$ diganti $\mathbf{V}_{i,w}$. |
| **E-step: BLUP $\hat{\mathbf{b}}_i$** (matriks) | $\hat{\mathbf{b}}_i = \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1} (\mathbf{y}_i - \boldsymbol{\mu}_i)$ | $\hat{\mathbf{b}}_i = \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_{i,w}^{-1} (\mathbf{y}_i - \boldsymbol{\mu}_i)$ | Hanya memakai $\mathbf{W}_i^*$ lewat $\mathbf{V}_{i,w}$. Bobot sekolah $w_i^{(2)}$ **tidak masuk**. |
| **E-step: BLUP $\hat{b}_i$** (*random intercept*) | $\hat{b}_i = \dfrac{\sum_{j=1}^{n_i} (y_{ij} - \mu_{ij})}{n_i + \sigma^2 / D}$ | $\hat{b}_i = \dfrac{\sum_{j=1}^{n_i} w_{j\lvert i}^* (y_{ij} - \mu_{ij})}{w_{\cdot\lvert i}^* + \sigma^2 / D}$ | $n_i$ diganti $w_{\cdot\lvert i}^* = \sum_j w_{j\lvert i}^*$. Inilah sebabnya $w_{j\lvert i}$ wajib diskalakan ke $n_i$ (atau $n_i^*$) di Subtopik 6.2. |
| **E-step: Kovarians bersyarat** | $\mathbf{C}_i = \mathbf{D} - \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1} \mathbf{Z}_i \mathbf{D}$ | $\mathbf{C}_{i,w} = \mathbf{D} - \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{Z}_i \mathbf{D}$ | Untuk *random intercept*, $C_{i,w} = (w_{\cdot\lvert i}^*/\sigma^2 + 1/D)^{-1}$. |
| **M-step: Ragam antar-sekolah $\hat{\mathbf{D}}_{(r)}$** | $\hat{\mathbf{D}}_{(r)} = \dfrac{1}{m} \sum_{i=1}^{m} \left(\hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \mathbf{C}_i\right)$ | $\hat{\mathbf{D}}_{(r)} = \dfrac{\sum_{i=1}^{m} w_i^{(2)} \left(\hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \mathbf{C}_{i,w}\right)}{\sum_{i=1}^{m} w_i^{(2)}}$ | Rata-rata biasa ($1/m$) berubah menjadi rata-rata berbobot sekolah ($w_i^{(2)} / \sum w_i^{(2)}$). |
| **M-step: Ragam dalam-sekolah $\hat{\sigma}^2_{(r)}$** | $\hat{\sigma}^2_{(r)} = \dfrac{\sum_i \left\{\hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i + \operatorname{tr}(\mathbf{Z}_i \mathbf{C}_i \mathbf{Z}_i^\top)\right\}}{\sum_i n_i}$ | $\hat{\sigma}^2_{(r)} = \dfrac{\sum_i w_i^{(2)} \left\{\hat{\boldsymbol{\epsilon}}_i^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_i + \operatorname{tr}(\mathbf{W}_i^* \mathbf{Z}_i \mathbf{C}_{i,w} \mathbf{Z}_i^\top)\right\}}{\sum_i w_i^{(2)} \operatorname{tr}(\mathbf{W}_i^*)}$ | Memakai $w_i^{(2)}$ di luar sekolah dan $\mathbf{W}_i^*$ di dalam sekolah, penyebut $n_i$ diganti $\operatorname{tr}(\mathbf{W}_i^*)$. |
| **Konvergensi GLL** | $\sum_i \left\{\frac{\hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i}{\hat{\sigma}^2} + \hat{\mathbf{b}}_i^\top \hat{\mathbf{D}}^{-1}\hat{\mathbf{b}}_i + \ln\lvert \hat{\mathbf{D}}\rvert + n_i\ln\hat{\sigma}^2\right\}$ | $\sum_i w_i^{(2)} \left\{\frac{\hat{\boldsymbol{\epsilon}}_i^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_i}{\hat{\sigma}^2} + \hat{\mathbf{b}}_i^\top \hat{\mathbf{D}}^{-1}\hat{\mathbf{b}}_i + \ln\lvert \hat{\mathbf{D}}\rvert + \operatorname{tr}(\mathbf{W}_i^*)\ln\hat{\sigma}^2\right\}$ | Mengalikan $w_i^{(2)}$ dengan konstanta $c$ hanya mengalikan $\text{GLL}_w$ dengan $c$, tidak mengubah titik optimum. |

---

### 3. Perbandingan *Side-by-Side*: *Random Forest* (`scikit-learn`, Modul 3 vs Modul 6.4)

| Mekanisme RF | Tanpa `sample_weight` (Modul 3.1 sampai 3.3) | Dengan `sample_weight = w_rf` (Modul 3.4 & 6.4) | Yang Perlu Diingat |
|---|---|---|---|
| **Penarikan *bootstrap* tiap pohon** | Penarikan acak seragam dengan pengembalian dari $N$ amatan (peluang $1/N$) | **Tetap penarikan acak seragam** (peluang $1/N$), bobot baru ikut masuk setelah sampel terpilih | Pada `scikit-learn`, `sample_weight` **tidak** mengubah peluang terpilihnya baris ke dalam *bootstrap* (Modul 3.4). |
| **Kriteria *split* CART (MSE / *impurity*)** | Meminimalkan $\sum_{k \in R_1} (y_k - \bar{y}_{R_1})^2 + \sum_{k \in R_2} (y_k - \bar{y}_{R_2})^2$ | Meminimalkan $\sum_{k \in R_1} w_k (y_k - \bar{y}_{R_1,w})^2 + \sum_{k \in R_2} w_k (y_k - \bar{y}_{R_2,w})^2$ | Amatan berbobot besar lebih kuat menarik posisi ambang *split* pohon. |
| **Nilai prediksi di *leaf node*** | Rata-rata biasa $\hat{y}_R = \dfrac{1}{n_R} \sum_{k \in R} y_k$ | Rata-rata berbobot $\hat{y}_{R,w} = \dfrac{\sum_{k \in R} w_k y_k}{\sum_{k \in R} w_k}$ | Amatan berbobot besar mendominasi nilai prediksi daun tempat ia jatuh. |
| **Prediksi OOB (`oob_prediction_`)** | Rata-rata $T_b(\mathbf{x}_{ij})$ hanya atas pohon $b \in \mathcal{O}_{ij}$ | **Tetap rata-rata biasa antar-pohon OOB**, tetapi setiap $T_b(\mathbf{x}_{ij})$ sudah terbentuk dari *split* dan daun berbobot | Tetap wajib memakai OOB (bukan *in-sample*) agar residual tidak menyusut semu (Modul 4.4). |
| **Prediksi untuk sekolah baru** | $\hat{\mathbf{y}}_{\text{baru}} = \hat{f}(\mathbf{X}_{\text{baru}})$ (karena $\hat{\mathbf{b}}_{\text{baru}} = \mathbf{0}$) | **Tetap** $\hat{\mathbf{y}}_{\text{baru}} = \hat{f}_w(\mathbf{X}_{\text{baru}})$ (karena $\hat{\mathbf{b}}_{\text{baru}} = \mathbf{0}$) | Rumus prediksinya tidak berubah, tetapi fungsi $\hat{f}_w$ sudah merepresentasikan struktur populasi berbobot. |

---

### 4. Perbandingan *Side-by-Side*: Algoritma MERF (`Step 0` sampai `Step 3`)

| Tahap | MERF Standar (`hajjem-2014`, Modul 4.2) | MERF Berbobot Dua Level (*Patch* `merf.py`, Modul 6.4) | Berubah atau Tetap? |
|---|---|---|---|
| **Step 0: Inisialisasi** | $\hat{\mathbf{b}}_{i(0)} = \mathbf{0}$, $\hat{\sigma}^2_{(0)} = 1$, $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$ | Sama, **ditambah praproses bobot:** $w_i^{(2)}$, $w_{j\lvert i}^{\text{kond}} = \text{W\_FSTUWT} / \text{W\_NRASCHBWT}$, skalakan menjadi $\mathbf{W}_i^*$ (*Cluster*/*ECluster*), dan bentuk $\mathbf{w}_{\text{RF}}$ | **Ditambah praproses bobot** |
| **Step 1(i): Respon terkoreksi** | $\mathbf{y}_{i(r)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r-1)}$ | $\mathbf{y}_{i(r)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r-1)}$ | **Tetap sama persis** |
| **Step 1(ii): Latih RF** | `rf.fit(X, y_star)` | `rf.fit(X, y_star, sample_weight=w_rf)` | **Berubah** (masuk `sample_weight`) |
| **Step 1(iii): Prediksi *fixed effects*** | $\hat{f}(\mathbf{X}_i)_{(r)}$ dari `rf.oob_prediction_` | $\hat{f}(\mathbf{X}_i)_{(r)}$ dari `rf.oob_prediction_` | **Tetap wajib OOB** |
| **Step 1(iv): BLUP (E-step)** | Pakai $\hat{\mathbf{V}}_i = \mathbf{Z}_i \hat{\mathbf{D}} \mathbf{Z}_i^\top + \hat{\sigma}^2 \mathbf{I}_{n_i}$ | Pakai $\hat{\mathbf{V}}_{i,w} = \mathbf{Z}_i \hat{\mathbf{D}} \mathbf{Z}_i^\top + \hat{\sigma}^2 (\mathbf{W}_i^*)^{-1}$ | **Berubah** (masuk $\mathbf{W}_i^*$) |
| **Step 2: Komponen ragam (M-step)** | Rata-rata biasa antar-sekolah dan antar-siswa | Rata-rata berbobot $w_i^{(2)}$ antar-sekolah dan $\mathbf{W}_i^*$ antar-siswa | **Berubah** (masuk $w_i^{(2)}$ & $\mathbf{W}_i^*$) |
| **Step 3: Konvergensi** | Pantau perubahan $\text{GLL}$ | Pantau perubahan $\text{GLL}_w$ (dengan iterasi minimum) | **Berubah** (masuk $w_i^{(2)}$ & $\mathbf{W}_i^*$) |

---

### 5. Perbandingan Seluruh Kandidat Desain Bobot pada Skripsi

#### 5.1. Kandidat Spesifikasi Bobot Dua Level (Skripsi Tahap 3 dan Tahap 4)

| Kode / Pendekatan | Bobot Level-2 ($w_i^{(2)}$) | Bobot Level-1 ($w_{j\lvert i}$) | Jumlah Bobot dalam Sekolah | Perilaku Matematis & Risiko | Posisi di Skripsi |
|---|---|---|---|---|---|
| **W0 (*No Weights*)** | $1$ | $1$ | $n_i$ | Bias pada $\hat{\beta}_0$ dan $\hat{\tau}^2$ jika desain PPS informatif (`mang-2021`, hlm. 33). | Baseline pembanding |
| **W1 (*Only Student Weights*)** | $1$ | `W_FSTUWT` (atau ternormalisasi) | Bervariasi besar | **Salah level:** mengabaikan bobot sekolah terpisah, *coverage rate* $\beta_0$ jatuh ke $0\%$ pada simulasi `mang-2021` (hlm. 18 sampai 19). | Uji sensitivitas Tahap 3 |
| **W2 (*Only School Weights*)** | `W_NRASCHBWT` | $1$ | $n_i$ | Tak bias jika $w_{j\lvert i}^{\text{kond}}$ seragam dalam sekolah (`mang-2021`, hlm. 33), tetapi mengabaikan variasi $f_{2ij}$ antar-siswa dalam sekolah. | Uji sensitivitas Tahap 3 |
| ***Unscaled* (baku `WeMix` `cWeights=FALSE`)** | `W_NRASCHBWT` | `W_FSTUWT / W_NRASCHBWT` | $w_{\cdot\lvert i} \gg n_i$ | Menimbulkan **ukuran klaster semu** ($H_i \gg 1$), mendorong $\hat{\tau}^2$ terlalu tinggi saat $n_i$ kecil (`pfeffermann-1998`, Tabel 2, hlm. 11). | Pembanding operasional `WeMix` |
| **W3 (*Scaled Weights: Cluster*)** | `W_NRASCHBWT` | $w_{j\lvert i}^{\text{kond}} \cdot \dfrac{n_i}{\sum_k w_{k\lvert i}^{\text{kond}}}$ | **$n_i$ (aktual)** | Menekan bias ukuran klaster semu dan **paling stabil** meski sampling level-1 informatif (`pfeffermann-1998`, hlm. 11; baku `EdSurvey` PISA). | **Spesifikasi utama** Tahap 3 & Tahap 4 |
| **W4 (*Scaled Weights: ECluster*)** | `W_NRASCHBWT` | $w_{j\lvert i}^{\text{kond}} \cdot \dfrac{\sum_k w_{k\lvert i}^{\text{kond}}}{\sum_k (w_{k\lvert i}^{\text{kond}})^2}$ | **$n_i^* \le n_i$ (efektif)** | Menolkan konstanta distorsi $H_i^* = 1$ secara eksak saat sampling level-1 non-informatif (`rabe-hesketh-2006`, hlm. 9). | Uji sensitivitas Tahap 4 (MERF) |

#### 5.2. Kandidat Cara Bobot Masuk ke Langkah RF di `merf.py` (Kandidat A vs B vs C)

| Aspek Perbandingan | Kandidat A (Utama) | Kandidat B (Pembanding) | Kandidat C (Ablasi) |
|---|---|---|---|
| **Rumus `sample_weight`** | $w_{ij}^{\text{RF,A}} = w_i^{(2)} \cdot w_{j\lvert i}^*$ | $w_{ij}^{\text{RF,B}} = \text{W\_FSTUWT} = w_i^{(2)} \cdot w_{j\lvert i}^{\text{kond}}$ | $w_{ij}^{\text{RF,C}} = 1$ (tanpa bobot) |
| **Keselarasan dengan M-step $\hat{\sigma}^2$** | **100% selaras** (bobot kuadrat residual di $\hat{\sigma}^2$ juga $w_i^{(2)} w_{j\lvert i}^*$) | Tidak selaras skala antar-sekolah (memakai $w_{j\lvert i}^{\text{kond}}$ tanpa skala) | Tidak selaras (RF meminimalkan MSE tak berbobot) |
| **Rasio porsi Sekolah 4 : Sekolah 1** (contoh mini 6.4) | **$4,40 : 1$** (mengikuti rasio bobot sekolah $5,50 / 1,25$) | **$1,03 : 1$** (bobot siswa sekolah besar membatalkan bobot sekolah kecil) | **$1,00 : 1$** (semua sekolah diperlakukan sama di RF) |
| **Invariansi saat $w_i^{(2)}$ dikali $10$** | **Ya** (rasio bobot antar-amatan di RF tidak berubah) | Ya (jika `W_FSTUWT` ikut dikali $10$) | Ya (karena bobot RF konstan $1$) |
| **Peran di eksperimen skripsi** | **Model utama MERF berbobot dua level** | Pembanding: melihat beda jika RF memakai bobot deskriptif satu level | Ablasi: memisahkan efek bobot di komponen EM vs komponen RF |

---

### 6. Checklist Mental 1 Menit (Pegangan Cepat)

1. **Level-1 ($\mathbf{W}_i^*$) bekerja di dalam sekolah:** ia masuk ke $\mathbf{R}_{i,w} = \sigma^2(\mathbf{W}_i^*)^{-1}$, $\mathbf{V}_{i,w}$, BLUP $\hat{\mathbf{b}}_i$, $\mathbf{C}_{i,w}$, dan jumlah kuadrat residual di $\hat{\sigma}^2$.
2. **Level-2 ($w_i^{(2)}$) bekerja antar-sekolah:** ia **tidak** masuk ke $\hat{\mathbf{b}}_i$, melainkan memboboti rata-rata antar-sekolah pada $\hat{\mathbf{D}}$, $\hat{\sigma}^2$, $\hat{\boldsymbol{\beta}}_{\text{PML}}$, dan $\text{GLL}_w$.
3. **Kenapa level-1 wajib diskalakan, sedangkan level-2 tidak:** mengalikan $w_i^{(2)}$ dengan konstanta $c$ habis dibagi antara pembilang dan penyebut, sedangkan mengubah skala $w_{j\lvert i}$ langsung mengubah penyebut $w_{\cdot\lvert i}^* + \sigma^2/D$ pada BLUP dan mengubah keseimbangan $\hat{\tau}^2$ (Subtopik 6.2).
4. **Di RF `scikit-learn`, `sample_weight` mengubah *split* dan *leaf*, bukan *bootstrap*:** prediksi Step 1(iii) tetap wajib memakai OOB.
5. **Kandidat A ($w_i^{(2)} w_{j\lvert i}^*$) adalah pasangan alami EM berbobot dua level:** bobot pada *loss* MSE di RF persis sama dengan bobot kuadrat residual pada M-step $\hat{\sigma}^2$.
