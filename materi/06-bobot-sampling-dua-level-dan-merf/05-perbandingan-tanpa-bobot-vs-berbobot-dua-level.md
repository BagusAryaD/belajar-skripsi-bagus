# Modul 6.5: Peta Banding Tanpa Bobot vs Berbobot Dua Level

## Subtopik 6.5: Perbandingan LMM, EM, *Random Forest*, MERF, serta Seluruh Kandidat Desain Bobot

**Tujuan dokumen:** menyatukan seluruh konsep Modul 1 sampai Modul 4 (tanpa bobot) dengan Modul 6.1 sampai Modul 6.4 (berbobot dua level) dalam format vertikal yang lega agar setiap persamaan, cara kerja, dan kandidat desain bobot mudah dibandingkan baris per baris.
**Sumber acuan:** `demidenko-2013` (Modul 1 sampai 2), `breiman-2001` dan `hastie-2009` (Modul 3), `hajjem-2014` (Modul 4), `pfeffermann-1998`, `rabe-hesketh-2006`, `mang-2021`, `nguyen-kelley-2018` (Modul 6), serta `../Analisis/scie/DECISIONS.md`.

---

### 1. Peta Besar: Di Mana Bobot Masuk pada LMM, RF, dan MERF?

Menambahkan bobot sampling dua level ($w_i^{(2)}$ untuk sekolah dan $\mathbf{W}_i^*$ untuk siswa terskala) **tidak mengubah arsitektur dasar** LMM, *Random Forest* (RF), maupun MERF. Yang berubah adalah porsi kontribusi tiap amatan dan tiap sekolah:

- **LMM / E-step ($\mathbf{R}_i, \mathbf{V}_i, \hat{\mathbf{b}}_i, \mathbf{C}_i$):** hanya memakai **bobot level-1 terskala ($\mathbf{W}_i^*$)**. Bobot sekolah $w_i^{(2)}$ tidak masuk ke sini.
- **LMM / M-step ($\hat{\mathbf{D}}, \hat{\sigma}^2$), GLS $\hat{\boldsymbol{\beta}}$, dan $\text{GLL}_w$:** memakai **bobot level-2 ($w_i^{(2)}$)** untuk rata-rata antar-sekolah serta **bobot level-1 ($\mathbf{W}_i^*$)** di dalam sekolah.
- ***Random Forest* (`scikit-learn`):** memakai **vektor bobot tingkat amatan ($\mathbf{w}_{\text{RF}}$)** melalui argumen `sample_weight` pada kriteria *split* MSE dan rata-rata *leaf node* (*bootstrap* tetap seragam).
- **MERF (`Step 0` sampai `Step 3`):** menggabungkan RF berbobot + prediksi OOB + E-step/M-step berbobot + $\text{GLL}_w$.

**Uji konsistensi universal:** apabila seluruh $w_i^{(2)} = 1$ dan seluruh $\mathbf{W}_i^* = \mathbf{I}_{n_i}$, maka setiap persamaan berbobot dua level di bawah ini **menyusut persis kembali** menjadi persamaan tanpa bobot pada Modul 1 sampai 4.

---

### 2. Perbandingan Persamaan: LMM dan Algoritma EM (Modul 1 sampai 2 vs Modul 6.3)

#### 2.1. Fungsi Objektif (*Log-Likelihood* vs *Two-Level Log-Pseudolikelihood*)
- **Tanpa bobot:**
  $$\ell(\boldsymbol{\theta}) = \sum_{i=1}^{m} \ln \int_{\mathbb{R}^q} \left[\prod_{j=1}^{n_i} f(y_{ij} \mid \mathbf{b}_i)\right] g(\mathbf{b}_i; \mathbf{D}) \, d\mathbf{b}_i$$
- **Berbobot dua level (`rabe-hesketh-2006`, PDF hlm. 6 sampai 7):**
  $$\ell_{\text{PML}}(\boldsymbol{\theta}) = \sum_{i=1}^{m} w_i^{(2)} \, \ln \int_{\mathbb{R}^q} \exp\!\left\{ \sum_{j=1}^{n_i} w_{j|i}^* \, \ln f(y_{ij} \mid \mathbf{b}_i) \right\} g(\mathbf{b}_i; \mathbf{D}) \, d\mathbf{b}_i$$
- **Inti perubahan:** $w_{j|i}^*$ bekerja seolah-olah menduplikasi siswa ke-$j$ di dalam integral sekolah ke-$i$, sedangkan $w_i^{(2)}$ menduplikasi sekolah ke-$i$ di luar integral.

#### 2.2. Matriks Kovarians Galat Level-1 ($\mathbf{R}_i$) dan Kovarians Marginal Klaster ($\mathbf{V}_i$)
- **Tanpa bobot:**
  $$\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}, \qquad \mathbf{V}_i = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 \mathbf{I}_{n_i}$$
- **Berbobot dua level:**
  $$\mathbf{R}_{i,w} = \sigma^2 (\mathbf{W}_i^*)^{-1}, \qquad \mathbf{V}_{i,w} = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 (\mathbf{W}_i^*)^{-1}$$
- **Inti perubahan:** siswa dengan bobot terskala $w_{j|i}^*$ lebih besar memiliki ragam galat efektif $\sigma^2 / w_{j|i}^*$ lebih kecil sehingga lebih besar pengaruhnya pada estimasi di dalam sekolah. Karena $w_{j|i}^* > 0$, $\mathbf{V}_{i,w}$ tetap simetris definit positif.

#### 2.3. Penduga *Fixed Effects* GLS pada LMM ($\hat{\boldsymbol{\beta}}$)
- **Tanpa bobot:**
  $$\hat{\boldsymbol{\beta}} = \left(\sum_{i=1}^{m} \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{X}_i\right)^{-1} \left(\sum_{i=1}^{m} \mathbf{X}_i^\top \mathbf{V}_i^{-1} \mathbf{y}_i\right)$$
- **Berbobot dua level (`pfeffermann-1998`, PDF hlm. 5 sampai 6):**
  $$\hat{\boldsymbol{\beta}}_{\text{PML}} = \left(\sum_{i=1}^{m} w_i^{(2)} \mathbf{X}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{X}_i\right)^{-1} \left(\sum_{i=1}^{m} w_i^{(2)} \mathbf{X}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{y}_i\right)$$
- **Inti perubahan:** penjumlahan antar-sekolah dikalikan bobot sekolah $w_i^{(2)}$, dan $\mathbf{V}_i$ diganti dengan $\mathbf{V}_{i,w}$.

#### 2.4. E-step: BLUP $\hat{\mathbf{b}}_i$ dan Kovarians Bersyarat $\mathbf{C}_i$
- **Tanpa bobot:**
  $$\hat{\mathbf{b}}_i = \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1} (\mathbf{y}_i - \boldsymbol{\mu}_i), \qquad \mathbf{C}_i = \mathbf{D} - \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_i^{-1} \mathbf{Z}_i \mathbf{D}$$
  Khusus *random intercept* ($q = 1$):
  $$\hat{b}_i = \frac{\sum_{j=1}^{n_i} (y_{ij} - \mu_{ij})}{n_i + \sigma^2 / D}, \qquad C_i = \left(\frac{n_i}{\sigma^2} + \frac{1}{D}\right)^{-1}$$
- **Berbobot dua level:**
  $$\hat{\mathbf{b}}_i = \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_{i,w}^{-1} (\mathbf{y}_i - \boldsymbol{\mu}_i), \qquad \mathbf{C}_{i,w} = \mathbf{D} - \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{Z}_i \mathbf{D}$$
  Khusus *random intercept* ($q = 1$, dengan $w_{\cdot|i}^* = \sum_{j=1}^{n_i} w_{j|i}^*$):
  $$\hat{b}_i = \frac{\sum_{j=1}^{n_i} w_{j|i}^* (y_{ij} - \mu_{ij})}{w_{\cdot|i}^* + \sigma^2 / D}, \qquad C_{i,w} = \left(\frac{w_{\cdot|i}^*}{\sigma^2} + \frac{1}{D}\right)^{-1}$$
- **Inti perubahan:** bobot sekolah $w_i^{(2)}$ **tidak masuk** ke $\hat{\mathbf{b}}_i$ maupun $\mathbf{C}_{i,w}$. Pada penyebutnya, $n_i$ diganti $w_{\cdot|i}^*$, dan inilah alasan langsung mengapa bobot level-1 wajib diskalakan ke $n_i$ (*Cluster*) atau $n_i^*$ (*ECluster*) pada Subtopik 6.2 agar *shrinkage* dan $C_{i,w}$ tidak terdistorsi oleh ukuran klaster semu.

#### 2.5. M-step: Pembaruan Ragam Antar-Sekolah $\hat{\mathbf{D}}_{(r)}$
- **Tanpa bobot:**
  $$\hat{\mathbf{D}}_{(r)} = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{\mathbf{b}}_{i(r)} \hat{\mathbf{b}}_{i(r)}^\top + \mathbf{C}_{i(r-1)}\right)$$
- **Berbobot dua level:**
  $$\hat{\mathbf{D}}_{(r)} = \frac{\sum_{i=1}^{m} w_i^{(2)} \left(\hat{\mathbf{b}}_{i(r)} \hat{\mathbf{b}}_{i(r)}^\top + \mathbf{C}_{i,w(r-1)}\right)}{\sum_{i=1}^{m} w_i^{(2)}}$$
- **Inti perubahan:** rata-rata biasa antar-sekolah ($1/m$) berubah menjadi rata-rata berbobot sekolah ($w_i^{(2)} / \sum_i w_i^{(2)}$).

#### 2.6. M-step: Pembaruan Ragam Dalam-Sekolah $\hat{\sigma}^2_{(r)}$
- **Tanpa bobot:**
  $$\hat{\sigma}^2_{(r)} = \frac{\sum_{i=1}^{m} \left\{\hat{\boldsymbol{\epsilon}}_{i(r)}^\top \hat{\boldsymbol{\epsilon}}_{i(r)} + \operatorname{tr}\!\left(\mathbf{Z}_i \mathbf{C}_{i(r-1)} \mathbf{Z}_i^\top\right)\right\}}{\sum_{i=1}^{m} n_i}$$
- **Berbobot dua level:**
  $$\hat{\sigma}^2_{(r)} = \frac{\sum_{i=1}^{m} w_i^{(2)} \left\{\hat{\boldsymbol{\epsilon}}_{i(r)}^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_{i(r)} + \operatorname{tr}\!\left(\mathbf{W}_i^* \mathbf{Z}_i \mathbf{C}_{i,w(r-1)} \mathbf{Z}_i^\top\right)\right\}}{\sum_{i=1}^{m} w_i^{(2)} \operatorname{tr}(\mathbf{W}_i^*)}$$
- **Inti perubahan:** memakai $w_i^{(2)}$ di luar sekolah dan $\mathbf{W}_i^*$ di dalam sekolah, sedangkan ukuran klaster $n_i$ di penyebut diganti $\operatorname{tr}(\mathbf{W}_i^*) = w_{\cdot|i}^*$.

#### 2.7. Kriteria Konvergensi *Generalized Log-Likelihood* ($\text{GLL}$ vs $\text{GLL}_w$)
- **Tanpa bobot (`hajjem-2014`, Modul 4.2):**
  $$\text{GLL} = \sum_{i=1}^{m} \left\{ \frac{1}{\hat{\sigma}^2}\hat{\boldsymbol{\epsilon}}_i^\top \hat{\boldsymbol{\epsilon}}_i + \hat{\mathbf{b}}_i^\top \hat{\mathbf{D}}^{-1}\hat{\mathbf{b}}_i + \ln\lvert \hat{\mathbf{D}} \rvert + n_i \ln(\hat{\sigma}^2) \right\}$$
- **Berbobot dua level:**
  $$\text{GLL}_w = \sum_{i=1}^{m} w_i^{(2)} \left\{ \frac{1}{\hat{\sigma}^2}\hat{\boldsymbol{\epsilon}}_i^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_i + \hat{\mathbf{b}}_i^\top \hat{\mathbf{D}}^{-1}\hat{\mathbf{b}}_i + \ln\lvert \hat{\mathbf{D}} \rvert + \operatorname{tr}(\mathbf{W}_i^*) \ln(\hat{\sigma}^2) \right\}$$
- **Inti perubahan:** setiap kontribusi klaster dikalikan $w_i^{(2)}$ di luar kurung, kuadrat residual memakai $\mathbf{W}_i^*$, dan $n_i$ diganti $\operatorname{tr}(\mathbf{W}_i^*)$. Mengalikan seluruh $w_i^{(2)}$ dengan konstanta $c$ hanya mengalikan $\text{GLL}_w$ dengan $c$ tanpa menggeser titik optimumnya.

---

### 3. Perbandingan Cara Kerja: *Random Forest* (`scikit-learn`, Modul 3 vs Modul 6.4)

1. **Penarikan sampel *bootstrap* tiap pohon:**
   - **Tanpa bobot:** penarikan acak seragam dengan pengembalian dari $N$ amatan (peluang tiap baris $1/N$).
   - **Dengan `sample_weight`:** **tetap penarikan acak seragam** (peluang tiap baris tetap $1/N$). Pada `scikit-learn`, `sample_weight` tidak mengubah peluang terpilih ke dalam *bootstrap*, melainkan baru bekerja setelah sampel *bootstrap* terbentuk (Modul 3.4).
2. **Kriteria pemisahan (*split*) CART:**
   - **Tanpa bobot:** meminimalkan jumlah kuadrat galat biasa:
     $$\sum_{k \in R_1} (y_k - \bar{y}_{R_1})^2 + \sum_{k \in R_2} (y_k - \bar{y}_{R_2})^2$$
   - **Dengan `sample_weight`:** meminimalkan jumlah kuadrat galat berbobot:
     $$\sum_{k \in R_1} w_k (y_k - \bar{y}_{R_1,w})^2 + \sum_{k \in R_2} w_k (y_k - \bar{y}_{R_2,w})^2$$
   - **Makna:** amatan berbobot besar lebih kuat menentukan letak variabel dan ambang *split* pohon.
3. **Nilai prediksi pada *leaf node*:**
   - **Tanpa bobot:** rata-rata biasa $\hat{y}_R = \dfrac{1}{n_R} \sum_{k \in R} y_k$.
   - **Dengan `sample_weight`:** rata-rata berbobot $\hat{y}_{R,w} = \dfrac{\sum_{k \in R} w_k y_k}{\sum_{k \in R} w_k}$.
4. **Prediksi *Out-of-Bag* (OOB) pada Step 1(iii) MERF:**
   - **Tanpa bobot vs dengan `sample_weight`:** mekanisme OOB **tetap sama**, yaitu merata-ratakan prediksi hanya dari pohon-pohon $b \in \mathcal{O}_{ij}$ yang sampel *bootstrap*-nya tidak memuat siswa $(i, j)$. Bedanya, setiap pohon OOB kini sudah dilatih dengan *split* dan nilai daun berbobot. Prediksi OOB tetap wajib dipakai (bukan *in-sample*) agar residual tidak menyusut semu (Modul 4.4).
5. **Prediksi untuk sekolah baru (*out-of-cluster*, Modul 4.3):**
   - **Tanpa bobot vs dengan `sample_weight`:** rumus prediksinya **tetap sama**, yaitu $\hat{\mathbf{y}}_{\text{baru}} = \hat{f}(\mathbf{X}_{\text{baru}})$ karena $\hat{\mathbf{b}}_{\text{baru}} = \mathbf{0}$. Bedanya, fungsi $\hat{f}$ yang dipakai memprediksi sudah merepresentasikan struktur populasi berbobot.

---

### 4. Perbandingan Alur Langkah: MERF Standar vs *Patch* MERF Berbobot Dua Level

1. **Step 0 (Inisialisasi):**
   - *MERF standar:* $\hat{\mathbf{b}}_{i(0)} = \mathbf{0}$, $\hat{\sigma}^2_{(0)} = 1$, $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$.
   - *MERF berbobot:* inisialisasi sama, **ditambah praproses bobot** yaitu mengambil $w_i^{(2)} = \text{W\_NRASCHBWT}_i$, menghitung $w_{j|i}^{\text{kond}} = \text{W\_FSTUWT}_{ij} / \text{W\_NRASCHBWT}_i$, menskalakan per sekolah menjadi $\mathbf{W}_i^*$ (*Cluster* atau *ECluster*), dan membentuk $\mathbf{w}_{\text{RF}}$.
2. **Step 1(i) (Respon terkoreksi):**
   - *Keduanya tetap sama persis:* $\mathbf{y}_{i(r)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r-1)}$.
3. **Step 1(ii) (Training RF):**
   - *MERF standar:* `rf.fit(X, y_star)`.
   - *MERF berbobot:* `rf.fit(X, y_star, sample_weight=w_rf)`.
4. **Step 1(iii) (Estimasi *fixed effects* $\hat{f}(\mathbf{X}_i)_{(r)}$):**
   - *Keduanya tetap wajib memakai OOB:* ambil `rf.oob_prediction_`.
5. **Step 1(iv) (E-step BLUP $\hat{\mathbf{b}}_{i(r)}$ dan $\mathbf{C}_{i,w(r-1)}$):**
   - *MERF standar:* memakai $\hat{\mathbf{V}}_i = \mathbf{Z}_i \hat{\mathbf{D}} \mathbf{Z}_i^\top + \hat{\sigma}^2 \mathbf{I}_{n_i}$.
   - *MERF berbobot:* memakai $\hat{\mathbf{V}}_{i,w} = \mathbf{Z}_i \hat{\mathbf{D}} \mathbf{Z}_i^\top + \hat{\sigma}^2 (\mathbf{W}_i^*)^{-1}$ (hanya level-1 $\mathbf{W}_i^*$).
6. **Step 2 (M-step $\hat{\mathbf{D}}_{(r)}$ dan $\hat{\sigma}^2_{(r)}$):**
   - *MERF standar:* rata-rata biasa antar-sekolah dan antar-siswa.
   - *MERF berbobot:* rata-rata berbobot $w_i^{(2)}$ antar-sekolah dan $\mathbf{W}_i^*$ antar-siswa (Bagian 2.5 dan 2.6).
7. **Step 3 (Kriteria konvergensi):**
   - *MERF standar:* pantau perubahan $\text{GLL}$.
   - *MERF berbobot:* pantau perubahan relatif $\text{GLL}_w$ setelah melewati jumlah iterasi minimum (`min_iter`).

---

### 5. Perbandingan Seluruh Kandidat Desain Bobot pada Skripsi

#### 5.1. Enam Spesifikasi Bobot pada Pemodelan Dua Level (W0 sampai W4 dan *Unscaled*)

1. **W0 (*No Weights*):** $w_i^{(2)} = 1$ dan $w_{j|i} = 1$ (jumlah per sekolah $= n_i$).
   - *Karakteristik:* baseline pembanding. Menghasilkan bias pada $\hat{\beta}_0$ dan komponen ragam bila desain PPS informatif (`mang-2021`, Tabel 8, PDF hlm. 33).
2. **W1 (*Only Student Weights*):** $w_i^{(2)} = 1$ dan $w_{j|i} = \text{W\_FSTUWT}$ (atau ternormalisasi rata-rata pada `lmer`).
   - *Karakteristik:* **keliru secara level** karena tidak memisahkan bobot sekolah. Pada simulasi PISA (`mang-2021`, hlm. 18 sampai 19) *coverage rate* $\beta_0$ jatuh hingga $0\%$. Dipakai sebagai pembanding sensitivitas Tahap 3.
3. **W2 (*Only School Weights*):** $w_i^{(2)} = \text{W\_NRASCHBWT}$ dan $w_{j|i} = 1$ (jumlah per sekolah $= n_i$).
   - *Karakteristik:* tak bias jika bobot kondisional siswa seragam di dalam sekolah (`mang-2021`, hlm. 33), tetapi mengabaikan variasi $f_{2ij}$ antar-siswa di dalam sekolah. Dipakai pada Tahap 3.
4. ***Unscaled* (baku `WeMix::mix(..., cWeights = FALSE)`):** $w_i^{(2)} = \text{W\_NRASCHBWT}$ dan $w_{j|i} = \text{W\_FSTUWT} / \text{W\_NRASCHBWT}$ (jumlah per sekolah $= w_{\cdot|i} \gg n_i$).
   - *Karakteristik:* memunculkan **ukuran klaster semu** ($H_i \gg 1$) yang mendorong $\hat{\tau}^2$ terlalu tinggi saat $n_i$ kecil (`pfeffermann-1998`, Tabel 2, PDF hlm. 11).
5. **W3 (*Scaled Weights: Cluster*, Spesifikasi Utama Tahap 3 & Tahap 4):** $w_i^{(2)} = \text{W\_NRASCHBWT}$ dan $w_{j|i}^* = w_{j|i}^{\text{kond}} \cdot \dfrac{n_i}{\sum_k w_{k|i}^{\text{kond}}}$ (jumlah per sekolah $= n_i$).
   - *Karakteristik:* menghilangkan masalah ukuran klaster semu dan **paling stabil** meski sampling level-1 informatif (`pfeffermann-1998`, hlm. 11, baku `EdSurvey` PISA).
6. **W4 (*Scaled Weights: ECluster*, Uji Sensitivitas Tahap 4 MERF):** $w_i^{(2)} = \text{W\_NRASCHBWT}$ dan $w_{j|i}^* = w_{j|i}^{\text{kond}} \cdot \dfrac{\sum_k w_{k|i}^{\text{kond}}}{\sum_k (w_{k|i}^{\text{kond}})^2}$ (jumlah per sekolah $= n_i^* \le n_i$).
   - *Karakteristik:* menolkan konstanta distorsi $H_i^* = 1$ secara eksak saat sampling level-1 non-informatif (`rabe-hesketh-2006`, hlm. 9).

#### 5.2. Tiga Kandidat Cara Bobot Masuk ke Langkah RF di `merf.py` (Kandidat A vs B vs C)

1. **Kandidat A (Utama, Bobot Gabungan Terskala):**
   $$w_{ij}^{\text{RF,A}} = w_i^{(2)} \cdot w_{j|i}^*$$
   - *Keselarasan matematis:* **100% selaras dengan M-step $\hat{\sigma}^2$**, karena bobot kuadrat residual tiap siswa $(i, j)$ di $\hat{\sigma}^2$ juga $w_i^{(2)} w_{j|i}^*$.
   - *Rasio porsi pada contoh mini 6.4 (Sekolah 4 : Sekolah 1):* **$4,40 : 1$** (tepat mengikuti rasio bobot sekolah $5,50 / 1,25$).
   - *Peran skripsi:* spesifikasi utama MERF berbobot dua level.
2. **Kandidat B (Pembanding, Bobot Siswa Final Mentah `W_FSTUWT`):**
   $$w_{ij}^{\text{RF,B}} = w_{ij}^{\text{final}} = w_i^{(2)} \cdot w_{j|i}^{\text{kond}}$$
   - *Keselarasan matematis:* langsung memakai bobot deskriptif satu level populasi siswa PISA, tetapi tidak terskala terhadap $n_i$ sehingga proporsi antar-sekolahnya berbeda dari komponen EM.
   - *Rasio porsi pada contoh mini 6.4 (Sekolah 4 : Sekolah 1):* **$1,03 : 1$** (karena $w_{j|1}^{\text{kond}}$ yang besar di sekolah besar membatalkan $w_1^{(2)}$ yang kecil).
   - *Peran skripsi:* pembanding untuk melihat seberapa sensitif $\hat{f}(\mathbf{X}_i)$ terhadap pilihan bobot RF terskala vs satu level.
3. **Kandidat C (Ablasi, RF Tanpa Bobot dan Bobot Hanya di Komponen EM):**
   $$w_{ij}^{\text{RF,C}} = 1$$
   - *Keselarasan matematis:* RF meminimalkan MSE sampel tak berbobot, sementara bobot dua level hanya bekerja di E-step dan M-step.
   - *Rasio porsi pada contoh mini 6.4 (Sekolah 4 : Sekolah 1):* **$1,00 : 1$** (semua sekolah diperlakukan sama pada langkah RF).
   - *Peran skripsi:* uji ablasi untuk memisahkan dampak bobot pada komponen *random effects* (EM) vs komponen *fixed effects* (RF).

---

### 6. Checklist Mental 1 Menit (Pegangan Cepat)

1. **Level-1 ($\mathbf{W}_i^*$) bekerja di dalam sekolah:** masuk ke $\mathbf{R}_{i,w} = \sigma^2(\mathbf{W}_i^*)^{-1}$, $\mathbf{V}_{i,w}$, BLUP $\hat{\mathbf{b}}_i$, $\mathbf{C}_{i,w}$, dan jumlah kuadrat residual di $\hat{\sigma}^2$.
2. **Level-2 ($w_i^{(2)}$) bekerja antar-sekolah:** **tidak** masuk ke $\hat{\mathbf{b}}_i$, melainkan memboboti rata-rata antar-sekolah pada $\hat{\mathbf{D}}$, $\hat{\sigma}^2$, $\hat{\boldsymbol{\beta}}_{\text{PML}}$, dan $\text{GLL}_w$.
3. **Kenapa level-1 wajib diskalakan, sedangkan level-2 tidak:** mengalikan $w_i^{(2)}$ dengan konstanta $c$ habis dibagi antara pembilang dan penyebut, sedangkan mengubah skala $w_{j|i}$ langsung mengubah penyebut $w_{\cdot|i}^* + \sigma^2/D$ pada BLUP dan mengubah keseimbangan $\hat{\tau}^2$ (Subtopik 6.2).
4. **Di RF `scikit-learn`, `sample_weight` mengubah *split* dan *leaf*, bukan *bootstrap*:** prediksi Step 1(iii) tetap wajib memakai OOB.
5. **Kandidat A ($w_i^{(2)} w_{j|i}^*$) adalah pasangan alami EM berbobot dua level:** bobot pada *loss* MSE di RF persis sama dengan bobot kuadrat residual pada M-step $\hat{\sigma}^2$.
