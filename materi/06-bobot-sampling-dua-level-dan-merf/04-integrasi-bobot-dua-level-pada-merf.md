# Modul 6.4: Integrasi Bobot Dua Level pada MERF

## Subtopik 6.4: *Patch* `merf.py`, Opsi Bobot RF (Kandidat A/B/C), Kriteria Konvergensi, dan Protokol Uji Verifikasi

**Sumber primer utama:** `hajjem-2014` (Bagian 2 sampai 3, PDF hlm. 3 sampai 5), `rabe-hesketh-2006` (Bagian 4.2 sampai 4.3, PDF hlm. 6 sampai 10), `pfeffermann-1998` (Bagian 5, PDF hlm. 7 sampai 8), dan `mang-2021` (PDF hlm. 9 sampai 11 dan 33).
**Sumber pendamping implementasi:** Modul 3.4 (`sample_weight` pada `scikit-learn`), Modul 4.2 dan 4.4 (`hajjem-2014` OOB vs `manifoldai/merf`), serta `../Analisis/scie/DECISIONS.md` (Bagian 4 dan Revisi 28 Des 2026).

---

### 1. Benang Merah Utuh: Menggabungkan Modul 3.4, Modul 4.2, dan Modul 6.1 sampai 6.3

Pada titik ini, seluruh potongan teka-teki metodologi skripsi MERF pada data survei kompleks PISA 2025 menyatu menjadi satu kesatuan:
1. **Modul 6.1:** dari kolom `W_FSTUWT` ($w_{ij}^{\text{final}}$) dan `W_NRASCHBWT` ($w_i^{(2)}$), kita pulihkan bobot kondisional level-1 $w_{j|i}^{\text{kond}} = \text{W\_FSTUWT} / \text{W\_NRASCHBWT}$.
2. **Modul 6.2:** untuk mencegah bias ukuran klaster semu, $w_{j|i}^{\text{kond}}$ diskalakan per sekolah menjadi $w_{j|i}^*$ memakai ***Scaled Weights: Cluster*** (spesifikasi utama W3) atau ***Scaled Weights: ECluster*** (uji sensitivitas W4).
3. **Modul 6.3:** bobot dua level $(w_i^{(2)}, \mathbf{W}_i^*)$ masuk secara eksak ke komponen E-step ($\mathbf{V}_{i,w}$, $\hat{\mathbf{b}}_i$, $\mathbf{C}_{i,w}$), M-step ($\hat{\mathbf{D}}_{(r)}$, $\hat{\sigma}^2_{(r)}$), dan kriteria konvergensi $\text{GLL}_w$.
4. **Modul 3.4 & Modul 4.2 sampai 4.4:** di dalam *loop* EM MERF, bagian *fixed effects* $\hat{f}(\mathbf{X}_i)$ diestimasi dengan *Random Forest* (`RandomForestRegressor`) yang memanfaatkan prediksi *out-of-bag* (OOB) dan argumen `sample_weight`.

Tugas **Subtopik 6.4** adalah menyusun prosedur algoritmik **MERF Berbobot Dua Level** (*patch* `merf.py`), membandingkan tiga kandidat pembobotan pada langkah RF (Kandidat A, B, dan C), serta menetapkan protokol uji verifikasi matematis sebelum model dijalankan pada data PISA 2025.

---

### 2. Tiga Kandidat Pembobotan pada Langkah *Random Forest* (Step 1(ii))

Pada LMM parametrik (Subtopik 6.3 Bagian 3.4), bobot dua level masuk secara otomatis ke estimasi *fixed effects* $\hat{\boldsymbol{\beta}}_{\text{PML}}$ melalui persamaan GLS berbobot. Namun pada MERF, fungsi *fixed effects* $f(\mathbf{X}_i)$ diestimasi secara nonparametrik oleh `RandomForestRegressor.fit(X, y_star, sample_weight=w_rf)` yang hanya menerima **satu vektor bobot tingkat amatan** $\mathbf{w}_{\text{RF}} \in \mathbb{R}^{N \times 1}$ (Modul 3.4).

Terdapat **tiga kandidat desain** untuk mengisi argumen `sample_weight` pada langkah RF:

| Kandidat | Rumus `sample_weight` untuk Siswa $(i, j)$ | Makna & Kelebihan | Catatan Kritis / Risiko |
|---|---|---|---|
| **Kandidat A (Utama)** | $w_{ij}^{\text{RF,A}} = w_i^{(2)} \cdot w_{j\lvert i}^*$ | **Konsisten penuh dengan *pseudo-ML* (Subtopik 6.3):** pada fungsi objektif EM berbobot, setiap amatan $(i, j)$ memberi bobot $w_i^{(2)} w_{j\lvert i}^*$ pada jumlah kuadrat residual $\sum_i w_i^{(2)} \hat{\boldsymbol{\epsilon}}_i^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_i$. Penurunan MSE *split* CART dan rata-rata *leaf node* RF memakai bobot yang persis selaras dengan M-step $\hat{\sigma}^2$. | Jika bobot antar-sekolah sangat timpang, segelintir sekolah berbobot $w_i^{(2)}$ besar dapat mendominasi *split* pohon (perlu dipantau stabilitas OOB). |
| **Kandidat B (Pembanding)** | $w_{ij}^{\text{RF,B}} = w_{ij}^{\text{final}} = \text{W\_FSTUWT}$ | Langsung memakai bobot populasi siswa final satu level PISA ($w_i^{(2)} \cdot w_{j\lvert i}^{\text{kond}}$) sehingga target fungsi $f(\mathbf{X})$ merepresentasikan rataan populasi siswa secara deskriptif. | Tidak terskala terhadap $n_i$: sekolah besar (yang punya $w_{j\lvert i}^{\text{kond}}$ besar) mendapat porsi berbeda relatif terhadap komponen EM yang memakai $w_{j\lvert i}^*$. |
| **Kandidat C (Ablasi)** | $w_{ij}^{\text{RF,C}} = 1$ (RF tanpa bobot, bobot hanya di E-step & M-step) | Berguna sebagai **uji ablasi** untuk memisahkan seberapa besar pergeseran hasil yang berasal dari pembobotan komponen *random effects* (EM) vs pembobotan *fixed effects* (RF). | Jika desain sampling informatif terhadap $\mathbf{X}$ atau $f(\mathbf{X})$, estimasi $\hat{f}(\mathbf{X}_i)$ berisiko tetap bias karena pohon CART meminimalkan MSE sampel tak berbobot. |

> **Peringatan Penting dari Modul 3.4 dan Modul 4.4 (`scikit-learn` + OOB):**
> 1. Pada `scikit-learn`, argumen `sample_weight` **hanya memboboti kriteria *split* (penurunan MSE) dan nilai prediksi di *leaf node***, sedangkan penarikan sampel *bootstrap* antar-pohon tetap seragam (*uniform*, Modul 3.4).
> 2. Pada Step 1(iii), vektor $\hat{f}(\mathbf{X}_i)_{(r)}$ **tetap wajib menggunakan prediksi OOB** (`oob_prediction_` pada `RandomForestRegressor(..., oob_score=True)`), **bukan** prediksi *in-sample* `.predict(X)` seperti pada `manifoldai/merf`, agar tidak terjadi *overfitting* yang menekan $\hat{\sigma}^2$ dan $\hat{\mathbf{D}}$ terlalu rendah (Modul 4.4).

---

### 3. Prosedur Algoritmik Lengkap MERF Berbobot Dua Level (*Patch* `merf.py`)

Berikut adalah modifikasi lengkap `Step 0` sampai `Step 3` dari `hajjem-2014` (Bagian 2, PDF hlm. 3 sampai 4) dengan integrasi bobot dua level dari Subtopik 6.1 sampai 6.3:

1. **Step 0 (Praproses bobot dan inisialisasi):**
   - Untuk setiap sekolah $i = 1, \dots, m$ dan siswa $j = 1, \dots, n_i$:
     - Tetapkan bobot level-2 $w_i^{(2)} = \text{W\_NRASCHBWT}_i$.
     - Hitung bobot kondisional $w_{j|i}^{\text{kond}} = \text{W\_FSTUWT}_{ij} / \text{W\_NRASCHBWT}_i$.
     - Skalakan $w_{j|i}^{\text{kond}}$ per sekolah menjadi $w_{j|i}^*$ menggunakan ***Cluster*** ($\lambda_i^{\text{act}} = n_i / \sum_k w_{k|i}^{\text{kond}}$, spesifikasi W3) atau ***ECluster*** ($\lambda_i^{\text{eff}} = \sum_k w_{k|i}^{\text{kond}} / \sum_k (w_{k|i}^{\text{kond}})^2$, spesifikasi W4), lalu bentuk $\mathbf{W}_i^* = \operatorname{diag}(w_{1|i}^*, \dots, w_{n_i|i}^*)$.
     - Bentuk vektor bobot RF $\mathbf{w}_{\text{RF}} \in \mathbb{R}^{N \times 1}$ sesuai kandidat terpilih (utama: Kandidat A, $w_{ij}^{\text{RF}} = w_i^{(2)} w_{j|i}^*$).
   - Inisialisasi $r = 0$, $\hat{\mathbf{b}}_{i(0)} = \mathbf{0}_q$, $\hat{\sigma}^2_{(0)} = 1$, dan $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$.
2. **Step 1 (Pembaruan respon terkoreksi, RF berbobot, OOB, dan BLUP berbobot):** Tetapkan $r = r + 1$:
   - **(i) Respon terkoreksi:** $\mathbf{y}_{i(r)}^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r-1)}$ untuk $i = 1, \dots, m$.
   - **(ii) Latih RF berbobot:** latih `RandomForestRegressor(oob_score=True)` pada $(\mathbf{X}, \mathbf{y}_{(r)}^*)$ dengan `sample_weight = w_rf`.
   - **(iii) Prediksi OOB:** ambil $\hat{f}(\mathbf{X}_i)_{(r)}$ dari `rf.oob_prediction_` untuk tiap sekolah $i = 1, \dots, m$.
   - **(iv) BLUP berbobot (E-step):** hitung $\hat{\mathbf{V}}_{i,w(r-1)} = \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top + \hat{\sigma}^2_{(r-1)} (\mathbf{W}_i^*)^{-1}$, lalu:
     $$\hat{\mathbf{b}}_{i(r)} = \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i,w(r-1)}^{-1} \left(\mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)}\right)$$
     $$\mathbf{C}_{i,w(r-1)} = \hat{\mathbf{D}}_{(r-1)} - \hat{\mathbf{D}}_{(r-1)} \mathbf{Z}_i^\top \hat{\mathbf{V}}_{i,w(r-1)}^{-1} \mathbf{Z}_i \hat{\mathbf{D}}_{(r-1)}$$
3. **Step 2 (Pembaruan komponen ragam berbobot, M-step):**
   - Hitung residual bersyarat $\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)} - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r)}$, lalu perbarui:
     $$\hat{\sigma}^2_{(r)} = \frac{\sum_{i=1}^{m} w_i^{(2)} \left\{ \hat{\boldsymbol{\epsilon}}_{i(r)}^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_{i(r)} + \operatorname{tr}\!\left(\mathbf{W}_i^* \mathbf{Z}_i \mathbf{C}_{i,w(r-1)} \mathbf{Z}_i^\top\right) \right\}}{\sum_{i=1}^{m} w_i^{(2)} \operatorname{tr}(\mathbf{W}_i^*)}$$
     $$\hat{\mathbf{D}}_{(r)} = \frac{\sum_{i=1}^{m} w_i^{(2)} \left(\hat{\mathbf{b}}_{i(r)} \hat{\mathbf{b}}_{i(r)}^\top + \mathbf{C}_{i,w(r-1)}\right)}{\sum_{i=1}^{m} w_i^{(2)}}$$
4. **Step 3 (Kriteria konvergensi $\text{GLL}_w$):**
   - Hitung:
     $$\text{GLL}_{w(r)} = \sum_{i=1}^{m} w_i^{(2)} \left\{ \frac{1}{\hat{\sigma}^2_{(r)}} \hat{\boldsymbol{\epsilon}}_{i(r)}^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_{i(r)} + \hat{\mathbf{b}}_{i(r)}^\top \hat{\mathbf{D}}_{(r)}^{-1} \hat{\mathbf{b}}_{i(r)} + \ln \lvert \hat{\mathbf{D}}_{(r)} \rvert + \operatorname{tr}(\mathbf{W}_i^*) \ln(\hat{\sigma}^2_{(r)}) \right\}$$
   - Karena RF mengandung keacakan antar-iterasi, terapkan jumlah iterasi minimum (`min_iter`, seperti saran `hajjem-2014`, Bagian 3, PDF hlm. 5), lalu hentikan bila perubahan relatif $\dfrac{\lvert \text{GLL}_{w(r)} - \text{GLL}_{w(r-1)} \rvert}{\lvert \text{GLL}_{w(r-1)} \rvert} < \delta$ (misalnya $\delta = 10^{-4}$) atau mencapai batas iterasi maksimum.

---

### 4. Contoh Numerik Mini: Membentuk Vektor `sample_weight` Kandidat A vs B dan Cek Invariansi

Melanjutkan dua sekolah dari Subtopik 6.1 sampai 6.3 ($n_1 = n_4 = 4$, $w_1^{(2)} = 1,25$, $w_4^{(2)} = 5,50$):
- **Kandidat A ($w_{ij}^{\text{RF,A}} = w_i^{(2)} \cdot w_{j|i}^{*,\text{Cluster}}$):**
  - **Sekolah 1** ($w_1^{(2)} = 1,25$, $\mathbf{w}_1^* = [0,8889;\; 0,8889;\; 1,1111;\; 1,1111]^\top$):
    $$\mathbf{w}_1^{\text{RF,A}} = 1,25 \times [0,8889;\; 0,8889;\; 1,1111;\; 1,1111]^\top = [1,1111;\; 1,1111;\; 1,3889;\; 1,3889]^\top$$
  - **Sekolah 4** ($w_4^{(2)} = 5,50$, $\mathbf{w}_4^* = [0,9524;\; 0,9524;\; 0,9524;\; 1,1429]^\top$):
    $$\mathbf{w}_4^{\text{RF,A}} = 5,50 \times [0,9524;\; 0,9524;\; 0,9524;\; 1,1429]^\top = [5,2381;\; 5,2381;\; 5,2381;\; 6,2857]^\top$$
- **Bandingkan proporsi total bobot Sekolah 4 terhadap Sekolah 1 pada Kandidat A vs Kandidat B:**
  - **Pada Kandidat A:** jumlah bobot Sekolah 1 $= 5,00$ ($= 1,25 \times 4$) dan Sekolah 4 $= 22,00$ ($= 5,50 \times 4$), sehingga rasio total Sekolah 4 : Sekolah 1 tepat **$4,40 : 1$** (sama dengan rasio bobot sekolah $5,50 / 1,25 = 4,40$).
  - **Pada Kandidat B (`W_FSTUWT`):** jumlah bobot Sekolah 1 $= 281,25$ dan Sekolah 4 $= 288,75$, sehingga rasio total Sekolah 4 : Sekolah 1 hanya **$1,03 : 1$** (karena $w_{j|1}^{\text{kond}} \approx 56$ di sekolah besar membatalkan $w_1^{(2)} = 1,25$ yang kecil).

Perbandingan angka ini menjelaskan mengapa **Kandidat A** dan **Kandidat B** dapat menghasilkan $\hat{f}(\mathbf{X}_i)$ yang berbeda: Kandidat A memberi porsi proporsional terhadap bobot sekolah terskala (selaras dengan M-step $\hat{\sigma}^2$), sedangkan Kandidat B memberi porsi proporsional terhadap jumlah populasi siswa yang diwakili masing-masing sekolah.

---

### 5. Protokol Uji Verifikasi Wajib Sebelum Memakai *Patch* `merf.py` ke PISA 2025

Sebelum *patch* `merf.py` dijalankan pada data PISA 2025 Indonesia (dan pada 10 *plausible values* di Modul 5), kode wajib lulus **tiga uji verifikasi matematis** (*unit tests*):

1. **Uji 1 — Identitas Tak Berbobot (*Sanity Check*):**
   - Set $w_i^{(2)} = 1$ dan $w_{j|i}^* = 1$ untuk semua amatan, dengan `random_state` RF dikunci sama.
   - **Kriteria lulus:** keluaran $\hat{f}(\mathbf{X}_i)$, $\hat{\mathbf{b}}_i$, $\hat{\mathbf{D}}$, $\hat{\sigma}^2$, dan $\text{GLL}_w$ harus identik hingga presisi mesin ($< 10^{-12}$) dengan MERF standar `hajjem-2014` tanpa bobot.
2. **Uji 2 — Invariansi Skala Level-2:**
   - Kalikan seluruh bobot sekolah $w_i^{(2)}$ dengan konstanta $c = 10$ (dengan `random_state` RF dikunci sama).
   - **Kriteria lulus:** pada verifikasi Python Subtopik 6.3, selisih $\hat{D}$ sebesar $0,00$ dan selisih $\hat{\sigma}^2$ sebesar $5,68 \times 10^{-14}$. Kriteria lulus implementasi: seluruh $\hat{\mathbf{b}}_i$, $\hat{\mathbf{D}}$, dan $\hat{\sigma}^2$ harus identik hingga $< 10^{-10}$ (nilai $\text{GLL}_w$ sendiri berubah tepat menjadi $10 \times \text{GLL}_w$, tetapi titik optimumnya tidak berubah).
3. **Uji 3 — Validasi Kasus Linear terhadap `WeMix` di R:**
   - Ganti sementara langkah RF pada Step 1(ii) dengan regresi linear berbobot (atau jalankan mesin EM berbobot dengan prediktor linear) pada data simulasi atau subset PISA 2025 memakai spesifikasi bobot terskala *Cluster* ($w_{j|i}^*$, $w_i^{(2)}$).
   - Bandingkan hasilnya dengan `WeMix::mix(..., weights = c("w1_cluster", "W_NRASCHBWT"), cWeights = TRUE)` di R.
   - **Kriteria lulus:** selisih koefisien $\hat{\boldsymbol{\beta}}$ dan komponen ragam $\hat{\tau}^2, \hat{\sigma}^2$ harus sangat kecil (misalnya $< 0,05$, selaras dengan kendali verifikasi `lmer` vs `WeMix` pada `../Analisis/scie/DECISIONS.md` Bagian 4). Jika Uji 3 lulus, maka mesin EM berbobot dua level di `merf.py` terbukti valid secara numerik sebelum langkah linearnya diganti kembali menjadi *Random Forest*.

---

### 6. Koneksi Langsung ke Skripsi PISA 2025

1. **Rancangan eksperimen Tahap 4 skripsi:**
   - Spesifikasi utama MERF berbobot dua level: **W3 (*Scaled Weights: Cluster*)** + **Kandidat A** pada RF + prediksi **OOB** `hajjem-2014`.
   - Uji sensitivitas metodologis: membandingkan **W3 (*Cluster*)** vs **W4 (*ECluster*)** serta membandingkan **Kandidat A** vs **Kandidat B (`W_FSTUWT`)** vs **Kandidat C (RF tanpa bobot)** pada 5-fold *cross-validation* per sekolah (sekolah uji baru diprediksi memakai $\hat{f}(\mathbf{X}_{\text{baru}})$ dari Modul 4.3).
2. **Transisi ke Modul 5 (*Plausible Values* dan *Rubin's Rules*):**
   - Seluruh prosedur MERF berbobot dua level di Subtopik 6.4 ini berjalan untuk **satu vektor respon $\mathbf{y}$** (satu *plausible value*, misalnya `PV1SCIE`). Pada **Modul 5**, kita akan membungkus seluruh mesin HLM berbobot (`WeMix`) dan MERF berbobot ini ke dalam *outer loop* $10$ *plausible values* (`PV1SCIE` sampai `PV10SCIE`) dan menggabungkannya dengan *Rubin's rules*.

---

### Latihan Cek Pemahaman

1. **Konseptual (Kandidat A vs B pada RF):** Berdasarkan contoh numerik di Bagian 4, mengapa rasio total bobot Sekolah 4 terhadap Sekolah 1 pada **Kandidat A** bernilai $4,40 : 1$, sedangkan pada **Kandidat B (`W_FSTUWT`)** hanya $1,03 : 1$? Jelaskan secara singkat mengapa Kandidat A lebih selaras secara matematis dengan M-step $\hat{\sigma}^2$ pada Subtopik 6.3.
2. **Protokol Verifikasi:** Misalkan saat menjalankan **Uji 2 (Invariansi Skala Level-2)** pada *patch* `merf.py` dengan mengalikan seluruh `W_NRASCHBWT` dengan $10$, ternyata dugaan $\hat{\mathbf{D}}$ berubah sebesar $12\%$ dan $\hat{\sigma}^2$ berubah sebesar $8\%$. Menurutmu di bagian mana kemungkinan besar terdapat *bug* pada kode `merf.py` tersebut?
