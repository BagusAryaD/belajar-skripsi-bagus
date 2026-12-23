# Modul 2: Rangkuman Key Takeaways

## Algoritma EM pada LMM: Incomplete Data, E-Step, M-Step, dan GLL

---

### 1. Benang Merah Modul

Modul 2 membedah mekanisme algoritma *Expectation-Maximization* (EM) pada LMM yang menjadi tulang punggung algoritmik MERT dan MERF. Dengan memperlakukan vektor *random effects* $\mathbf{b}_i$ sebagai data tak teramati (*incomplete data*), fungsi *complete-data log-likelihood* $\ell_{\text{com}}$ terpecah menjadi dua bagian sederhana yang terpisah antara $\sigma^2$ dan $\mathbf{D}$. Pada tiap iterasi, **E-step** menghitung ekspektasi bersyarat dua bentuk kuadratik menggunakan BLUP $\hat{\mathbf{b}}_i$ dan kovarians bersyarat $\boldsymbol{\Omega}_i$, lalu **M-step** memperbarui $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ secara tertutup lengkap dengan suku koreksi *trace* dan $\boldsymbol{\Omega}_i$ agar tidak bias ke bawah. Konvergensi dipantau melalui $\ell_{\text{obs}}$ (pada LMM) atau *generalized log-likelihood* (GLL) pada MERT dan MERF.

---

### 2. Tabel Rumus Inti Siap Kutip

| Tahap / Konsep | Persamaan Final | Dimensi / Keterangan | Sumber Terverifikasi |
|---|---|---|---|
| *Complete-data log-likelihood* | $\ell_{\text{com}} = C - \frac{N}{2}\ln\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^{M}\boldsymbol{\epsilon}_i^\top\boldsymbol{\epsilon}_i - \frac{M}{2}\ln\lvert\mathbf{D}\rvert - \frac{1}{2}\sum_{i=1}^{M}\mathbf{b}_i^\top\mathbf{D}^{-1}\mathbf{b}_i$ | Memisahkan $\sigma^2$ dan $\mathbf{D}$; $\mathbf{V}_i$ hilang berkat independensi bersyarat | `demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 118–119; `wu-2010`, Bab 3 Bagian 3.4.1, hlm. PDF 121–123 |
| E-step: momen bersyarat $\mathbf{b}_i\mid\mathbf{y}_i$ | $\hat{\mathbf{b}}_i = \mathbf{D}\mathbf{Z}_i^\top\mathbf{V}_i^{-1}(\mathbf{y}_i - \mathbf{X}_i\boldsymbol{\beta})$, $\boldsymbol{\Omega}_i = \mathbf{D} - \mathbf{D}\mathbf{Z}_i^\top\mathbf{V}_i^{-1}\mathbf{Z}_i\mathbf{D} = \sigma^2(\mathbf{Z}_i^\top\mathbf{Z}_i + \sigma^2\mathbf{D}^{-1})^{-1}$ | $\hat{\mathbf{b}}_i \in \mathbb{R}^{q \times 1}$, $\boldsymbol{\Omega}_i \in \mathbb{R}^{q \times q}$ simetris definit positif | `demidenko-2013`, Bab 2 Pers. 2.25 & 2.121, hlm. PDF 80, 119; `hajjem-2011`, Bagian 2.1, hlm. PDF 2 |
| E-step: dua ekspektasi kuadratik | $\mathbb{E}[\mathbf{b}_i\mathbf{b}_i^\top\mid\mathbf{y}_i] = \hat{\mathbf{b}}_i\hat{\mathbf{b}}_i^\top + \boldsymbol{\Omega}_i$, $\mathbb{E}[\boldsymbol{\epsilon}_i^\top\boldsymbol{\epsilon}_i\mid\mathbf{y}_i] = \hat{\boldsymbol{\epsilon}}_i^\top\hat{\boldsymbol{\epsilon}}_i + \sigma^2[n_i - \sigma^2\operatorname{tr}(\mathbf{V}_i^{-1})]$ | Identitas kunci: $\operatorname{tr}(\mathbf{Z}_i\boldsymbol{\Omega}_i\mathbf{Z}_i^\top) = \sigma^2[n_i - \sigma^2\operatorname{tr}(\mathbf{V}_i^{-1})]$ | `hajjem-2011`, Bagian 2.1, hlm. PDF 2; `hajjem-2014`, Bagian 2, hlm. PDF 4 |
| M-step: pembaruan $\hat{\sigma}^2_{(r)}$ | $\hat{\sigma}^2_{(r)} = \frac{1}{N}\sum_{i=1}^{M}\left\{\hat{\boldsymbol{\epsilon}}_{i(r)}^\top\hat{\boldsymbol{\epsilon}}_{i(r)} + \hat{\sigma}^2_{(r-1)}\left[n_i - \hat{\sigma}^2_{(r-1)}\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})\right]\right\}$ | Untuk $q=1$: suku koreksi per sekolah tepat sama dengan $\lambda_i\sigma^2$ | `hajjem-2011`, Bagian 2.1, hlm. PDF 2; `hajjem-2014`, Bagian 2, hlm. PDF 4 |
| M-step: pembaruan $\hat{\mathbf{D}}_{(r)}$ | $\hat{\mathbf{D}}_{(r)} = \frac{1}{M}\sum_{i=1}^{M}\left\{\hat{\mathbf{b}}_{i(r)}\hat{\mathbf{b}}_{i(r)}^\top + \boldsymbol{\Omega}_{i(r-1)}\right\}$ | Dijamin selalu definit positif bila $\hat{\mathbf{D}}_{(0)}$ definit positif | `demidenko-2013`, Pers. 2.120–2.121, hlm. PDF 118–119; `hajjem-2011`, hlm. PDF 2 |
| Kriteria GLL | $\operatorname{GLL}(f, \mathbf{b}_i\mid\mathbf{y}) = \sum_{i=1}^{M}\left\{\hat{\boldsymbol{\epsilon}}_i^\top\mathbf{R}_i^{-1}\hat{\boldsymbol{\epsilon}}_i + \hat{\mathbf{b}}_i^\top\mathbf{D}^{-1}\hat{\mathbf{b}}_i + \ln\lvert\mathbf{D}\rvert + \ln\lvert\mathbf{R}_i\rvert\right\}$ | Setara $-2\ell_{\text{com}} - (N+Mq)\ln(2\pi)$ (diminimalkan) | `hajjem-2011`, Pers. 3, hlm. PDF 3; `hajjem-2014`, Pers. 2, hlm. PDF 4 |

---

### 3. Poin Kritis dan Jebakan Umum (*Watch-Outs*)

1. **Salah cetak di paper asli `hajjem-2011` dan `hajjem-2014`:** Pada Step 2 di `hajjem-2011` (hlm. PDF 2–3) dan `hajjem-2014` (hlm. PDF 4), tertulis $\operatorname{trace}(\hat{\mathbf{V}}_{i(r-1)})$ tanpa tanda invers. Secara matematis, yang benar wajib **$\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})$** (jika tanpa invers, nilainya bahkan bisa menjadi negatif!).
2. **Jangan inisialisasi $\hat{\mathbf{D}}_{(0)} = \mathbf{0}$:** Titik $\mathbf{D} = \mathbf{0}$ adalah titik tetap batas yang menjebak EM selamanya di $\hat{\mathbf{D}}_{(r)} = \mathbf{0}$ dan $\hat{\mathbf{b}}_{i(r)} = \mathbf{0}$ (`demidenko-2013`, hlm. PDF 119). Selalu mulai dengan matriks definit positif (mis. $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$).
3. **Padanan notasi `demidenko-2013` vs `hajjem-2011`:** `demidenko-2013` (hlm. PDF 118) memakai kovarians terskala $\mathbf{D}_{\text{Dem}} = \mathbf{D}/\sigma^2$ dan $\mathbf{V}_{i,\text{Dem}} = \mathbf{V}_i/\sigma^2$, sedangkan `hajjem-2011`/`hajjem-2014` memakai kovarians tak terskala. Keduanya setara secara aljabar.
4. **Fluktuasi GLL pada MERF:** Karena *random forest* bersifat stokastik antar iterasi, nilai GLL bisa sedikit naik-turun. `hajjem-2014` (Bagian 3, hlm. PDF 5) mencegah *early stopping* dengan aturan tiga lapis: iterasi minimum (mis. 100), batas $|\operatorname{GLL}^{(r)} - \operatorname{GLL}^{(r-1)}| < 10^{-4}$, dan iterasi maksimum (mis. 200).

---

### 4. Pemetaan Langsung ke Skripsi

- **Bab 2 & Bab 3 (Arsitektur MERF):** Pemisahan E-step dan M-step menjelaskan mengapa MERF bisa memasukkan *random forest* ke dalam LMM tanpa memerlukan turunan $\partial \ell / \partial \boldsymbol{\beta}$ (berbeda dengan Newton-Raphson atau Fisher Scoring).
- **Implementasi & validasi `merf.py`:** Rumus Step 2 ($\hat{\sigma}^2_{(r)}$ dengan $\operatorname{tr}(\hat{\mathbf{V}}_i^{-1})$, $\hat{\mathbf{D}}_{(r)}$ dengan $\boldsymbol{\Omega}_i$) dan kriteria GLL adalah bagian inti yang akan dipakai dan dimodifikasi di Modul 6 untuk bobot sampling dua level PISA 2025.
- **Penulisan rumus di naskah skripsi:** Saat mengutip algoritma MERF dari `hajjem-2014`, wajib menuliskan $\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})$ dengan tanda invers yang benar (tidak menyalin mentah salah cetak artikelnya).

---

### 5. Pertanyaan Sidang Khas dan Kerangka Jawaban

1. **Penguji:** *"Mengapa pada M-step algoritma EM ada suku koreksi trace pada $\hat{\sigma}^2$ dan $\boldsymbol{\Omega}_i$ pada $\hat{\mathbf{D}}$? Kenapa tidak langsung pakai rata-rata kuadrat $\hat{\boldsymbol{\epsilon}}_i$ dan $\hat{\mathbf{b}}_i$ saja?"*
   **Kerangka jawaban:** Karena $\mathbf{b}_i$ tidak diamati dan hanya diganti prediksi BLUP $\hat{\mathbf{b}}_i$ yang mengalami *shrinkage* menuju nol, ragam $\hat{\mathbf{b}}_i$ selalu lebih kecil daripada ragam sebenarnya $\mathbf{D}$, sementara residual terduga $\hat{\boldsymbol{\epsilon}}_i$ menyusut karena sebagian galat terserap ke $\hat{\mathbf{b}}_i$. Suku $\boldsymbol{\Omega}_i = \operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i)$ dan koreksi *trace* $\operatorname{tr}(\mathbf{Z}_i\boldsymbol{\Omega}_i\mathbf{Z}_i^\top)$ memulihkan ketidakpastian posterior tersebut agar dugaan komponen ragam tidak bias ke bawah.
2. **Penguji:** *"Apa hubungan antara kriteria GLL di MERF dengan log-likelihood biasa, dan mengapa GLL diminimalkan?"*
   **Kerangka jawaban:** GLL adalah tepat $-2\ell_{\text{com}}$ (tanpa konstanta $(N+Mq)\ln(2\pi)$) yang dievaluasi pada dugaan titik $(\hat{f}, \hat{\mathbf{b}}_i)$. Karena faktor minus dua, memaksimalkan *complete-data log-likelihood* setara dengan meminimalkan GLL, dan perhitungannya jauh lebih efisien karena hanya menginvers $\mathbf{R}_i = \sigma^2\mathbf{I}_{n_i}$ yang diagonal serta $\mathbf{D}$ berukuran $q \times q$.
