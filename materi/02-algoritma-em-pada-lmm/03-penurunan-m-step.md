# Modul 2.3: Penurunan M-Step dan Arti Suku Koreksi Trace

## Pembaruan Parameter Ragam, Sifat Definit Positif, dan Padanan Notasi

---

### 1. Memaksimalkan Fungsi $Q$ pada M-Step

Pada Subtopik 2.2, kita telah menyusun fungsi ekspektasi *complete-data log-likelihood* pada iterasi ke-$r$ (`demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 118–119; `hajjem-2011`, Bagian 2.1, hlm. PDF 2):

$$
Q\left(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(r-1)}\right) = C - \frac{N}{2}\ln\sigma^2 - \frac{1}{2\sigma^2}\sum_{i=1}^{M} \mathbb{E}\!\left[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \;\middle|\; \mathbf{y}_i\right] - \frac{M}{2}\ln|\mathbf{D}| - \frac{1}{2}\sum_{i=1}^{M} \operatorname{tr}\!\left(\mathbf{D}^{-1}\,\mathbb{E}\!\left[\mathbf{b}_i\mathbf{b}_i^\top \;\middle|\; \mathbf{y}_i\right]\right)
$$

Keterangan simbol dan dimensi:
- $\boldsymbol{\theta} = (\boldsymbol{\beta}, \sigma^2, \mathbf{D})$: kumpulan parameter yang sedang dicari nilai pembaruannya pada iterasi ke-$r$.
- $N = \sum_{i=1}^{M} n_i$: jumlah total siswa dari $M$ sekolah.
- $\mathbb{E}[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \mid \mathbf{y}_i] \in \mathbb{R}$ dan $\mathbb{E}[\mathbf{b}_i\mathbf{b}_i^\top \mid \mathbf{y}_i] \in \mathbb{R}^{q \times q}$: dua hasil E-step dari Subtopik 2.2 yang dihitung menggunakan parameter iterasi sebelumnya $\boldsymbol{\theta}^{(r-1)}$.

Tugas **M-step (*Maximization step*)** adalah memilih $\boldsymbol{\theta}^{(r)}$ yang memaksimalkan $Q(\boldsymbol{\theta} \mid \boldsymbol{\theta}^{(r-1)})$. Keunggulan struktur $Q$ adalah suku yang mengandung $\sigma^2$ terpisah sepenuhnya dari suku yang mengandung $\mathbf{D}$, sehingga keduanya dapat dimaksimalkan secara terpisah dan tertutup (*closed form*).

#### 1.1 Penurunan Rumus Pembaruan $\hat{\sigma}^2_{(r)}$

Misalkan $A_\epsilon = \sum_{i=1}^{M} \mathbb{E}[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \mid \mathbf{y}_i]$. Ambil turunan parsial $Q$ terhadap skalar $\sigma^2$ (suku yang tidak memuat $\sigma^2$ memiliki turunan $0$):

$$
\begin{aligned}
\frac{\partial Q}{\partial \sigma^2}
&= -\frac{N}{2}\cdot\frac{1}{\sigma^2} - \frac{A_\epsilon}{2}\cdot\left(-\frac{1}{(\sigma^2)^2}\right) \\
&= -\frac{N}{2\sigma^2} + \frac{A_\epsilon}{2(\sigma^2)^2}
\end{aligned}
$$

- *Sifat turunan logaritma dan pangkat*: $\frac{d(\ln u)}{du} = \frac{1}{u}$ dan $\frac{d(u^{-1})}{du} = -u^{-2}$ dengan $u = \sigma^2 > 0$.

Samakan turunan dengan nol lalu kalikan kedua ruas dengan $2(\sigma^2)^2$:

$$
-\frac{N}{2\sigma^2} + \frac{A_\epsilon}{2(\sigma^2)^2} = 0
\implies A_\epsilon = N\sigma^2
\implies \hat{\sigma}^2_{(r)} = \frac{1}{N}\sum_{i=1}^{M} \mathbb{E}\!\left[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \;\middle|\; \mathbf{y}_i\right]
$$

Substitusikan hasil E-step dari Subtopik 2.2 ($\mathbb{E}[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \mid \mathbf{y}_i] = \hat{\boldsymbol{\epsilon}}_{i(r)}^\top \hat{\boldsymbol{\epsilon}}_{i(r)} + \hat{\sigma}^2_{(r-1)}[n_i - \hat{\sigma}^2_{(r-1)}\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})]$):

$$
\hat{\sigma}^2_{(r)} = \frac{1}{N}\sum_{i=1}^{M}\left\{\hat{\boldsymbol{\epsilon}}_{i(r)}^\top \hat{\boldsymbol{\epsilon}}_{i(r)} + \hat{\sigma}^2_{(r-1)}\left[n_i - \hat{\sigma}^2_{(r-1)}\operatorname{tr}\!\left(\hat{\mathbf{V}}_{i(r-1)}^{-1}\right)\right]\right\}
$$

dengan residual terduga $\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \mathbf{X}_i\hat{\boldsymbol{\beta}}_{(r)} - \mathbf{Z}_i\hat{\mathbf{b}}_{i(r)} \in \mathbb{R}^{n_i \times 1}$.

#### 1.2 Penurunan Rumus Pembaruan $\hat{\mathbf{D}}_{(r)}$

Misalkan $\mathbf{A}_b = \sum_{i=1}^{M} \mathbb{E}[\mathbf{b}_i\mathbf{b}_i^\top \mid \mathbf{y}_i] \in \mathbb{R}^{q \times q}$. Bagian $Q$ yang memuat $\mathbf{D}$ adalah:

$$
Q_{\mathbf{D}}(\mathbf{D}) = -\frac{M}{2}\ln|\mathbf{D}| - \frac{1}{2}\operatorname{tr}\!\left(\mathbf{D}^{-1}\mathbf{A}_b\right) = \frac{M}{2}\ln|\mathbf{D}^{-1}| - \frac{1}{2}\operatorname{tr}\!\left(\mathbf{D}^{-1}\mathbf{A}_b\right)
$$

- *Sifat determinan invers*: $|\mathbf{D}^{-1}| = |\mathbf{D}|^{-1}$, sehingga $\ln|\mathbf{D}| = -\ln|\mathbf{D}^{-1}|$.

Ambil turunan matriks $Q_{\mathbf{D}}$ terhadap $\mathbf{D}^{-1}$ (menggunakan sifat bahwa $\mathbf{D}^{-1}$ dan $\mathbf{A}_b$ simetris):

$$
\frac{\partial Q_{\mathbf{D}}}{\partial \mathbf{D}^{-1}} = \frac{M}{2}\mathbf{D} - \frac{1}{2}\mathbf{A}_b
$$

- *Sifat turunan log-determinan*: untuk matriks simetris definit positif $\mathbf{P} = \mathbf{D}^{-1}$, $\frac{\partial \ln|\mathbf{P}|}{\partial \mathbf{P}} = \mathbf{P}^{-1} = \mathbf{D}$.
- *Sifat turunan trace*: untuk matriks simetris $\mathbf{A}_b$, $\frac{\partial \operatorname{tr}(\mathbf{P}\mathbf{A}_b)}{\partial \mathbf{P}} = \mathbf{A}_b$.

Samakan turunan dengan matriks nol $\mathbf{0}_{q \times q}$:

$$
\frac{M}{2}\mathbf{D} - \frac{1}{2}\mathbf{A}_b = \mathbf{0}
\implies \hat{\mathbf{D}}_{(r)} = \frac{1}{M}\mathbf{A}_b = \frac{1}{M}\sum_{i=1}^{M}\mathbb{E}\!\left[\mathbf{b}_i\mathbf{b}_i^\top \;\middle|\; \mathbf{y}_i\right]
$$

Substitusikan hasil E-step dari Subtopik 2.2 ($\mathbb{E}[\mathbf{b}_i\mathbf{b}_i^\top \mid \mathbf{y}_i] = \hat{\mathbf{b}}_{i(r)}\hat{\mathbf{b}}_{i(r)}^\top + \boldsymbol{\Omega}_{i(r-1)}$):

$$
\hat{\mathbf{D}}_{(r)} = \frac{1}{M}\sum_{i=1}^{M}\left\{\hat{\mathbf{b}}_{i(r)}\hat{\mathbf{b}}_{i(r)}^\top + \left[\hat{\mathbf{D}}_{(r-1)} - \hat{\mathbf{D}}_{(r-1)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\mathbf{Z}_i\hat{\mathbf{D}}_{(r-1)}\right]\right\}
$$

#### 1.3 Ringkasan Siklus Lengkap Algoritma EM pada LMM

Menggabungkan Step 1 (pembaruan $\hat{\boldsymbol{\beta}}_{(r)}$ dengan GLS dan $\hat{\mathbf{b}}_{i(r)}$ dengan BLUP) serta Step 2 (M-step $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$) menghasilkan siklus lengkap algoritma EM yang persis dipakai pada `hajjem-2011` (Bagian 2.1, hlm. PDF 2):

1. **Step 0 (Inisialisasi):** Tetapkan $r = 0$, $\hat{\sigma}^2_{(0)} = 1$, dan $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$.
2. **Step 1 (Pembaruan *fixed* dan *random effects*):** Tetapkan $r = r + 1$, hitung $\hat{\mathbf{V}}_{i(r-1)} = \mathbf{Z}_i\hat{\mathbf{D}}_{(r-1)}\mathbf{Z}_i^\top + \hat{\sigma}^2_{(r-1)}\mathbf{I}_{n_i}$, lalu perbarui:
   $$
   \hat{\boldsymbol{\beta}}_{(r)} = \left(\sum_{i=1}^{M}\mathbf{X}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\mathbf{X}_i\right)^{-1}\left(\sum_{i=1}^{M}\mathbf{X}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\mathbf{y}_i\right), \qquad
   \hat{\mathbf{b}}_{i(r)} = \hat{\mathbf{D}}_{(r-1)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\left(\mathbf{y}_i - \mathbf{X}_i\hat{\boldsymbol{\beta}}_{(r)}\right)
   $$
3. **Step 2 (Pembaruan komponen ragam / M-step):** Perbarui $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ dengan dua rumus di Bagian 1.1 dan 1.2.
4. **Step 3 (Iterasi):** Ulangi Step 1 dan Step 2 hingga konvergen.

---

### 2. Padanan Aljabar: Versi Tak Terskala (`hajjem-2011`) vs Versi Terskala (`demidenko-2013`)

Saat membaca `demidenko-2013` (Bab 2 Bagian 2.12, Persamaan 2.119–2.120, hlm. PDF 118), bentuk rumus pembaruannya tampak sedikit berbeda karena `demidenko-2013` memakai **parameterisasi terskala** (*scaled covariance*):

| Besaran | Notasi `hajjem-2011` (tak terskala) | Notasi `demidenko-2013` (terskala) | Hubungan |
|---|---|---|---|
| Jumlah klaster | $n$ (di catatan kita: $M$) | $N$ | $M = N_{\text{Dem}}$ |
| Total pengamatan | $N = \sum_{i=1}^{M} n_i$ | $N_T = \sum_{i=1}^{N} n_i$ | $N = N_{T,\text{Dem}}$ |
| Ragam *random effects* | $\mathbf{D}$ | $\mathbf{D}_{\text{Dem}}$ | $\mathbf{D} = \sigma^2 \mathbf{D}_{\text{Dem}}$ |
| Kovarians marginal | $\mathbf{V}_i = \mathbf{Z}_i\mathbf{D}\mathbf{Z}_i^\top + \sigma^2\mathbf{I}_{n_i}$ | $\mathbf{V}_{i,\text{Dem}} = \mathbf{I}_{n_i} + \mathbf{Z}_i\mathbf{D}_{\text{Dem}}\mathbf{Z}_i^\top$ | $\mathbf{V}_i = \sigma^2 \mathbf{V}_{i,\text{Dem}}$ |

Untuk memeriksa kesetaraannya pada pembaruan $\mathbf{D}$, definisikan residual marginal $\mathbf{e}_{i(r)} = \mathbf{y}_i - \mathbf{X}_i\hat{\boldsymbol{\beta}}_{(r)}$. Substitusikan $\hat{\mathbf{b}}_{i(r)} = \hat{\mathbf{D}}_{(r-1)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\mathbf{e}_{i(r)}$, $\hat{\mathbf{D}}_{(r-1)} = \hat{\sigma}^2_{(r-1)}\mathbf{D}_s$, dan $\hat{\mathbf{V}}_{i(r-1)}^{-1} = \hat{\sigma}^{-2}_{(r-1)}\mathbf{V}_{is}^{-1}$ ke rumus $\hat{\mathbf{D}}_{(r)}$:

$$
\begin{aligned}
\hat{\mathbf{D}}_{(r)}
&= \hat{\mathbf{D}}_{(r-1)} - \frac{1}{M}\sum_{i=1}^{M}\left[\hat{\mathbf{D}}_{(r-1)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\mathbf{Z}_i\hat{\mathbf{D}}_{(r-1)} - \hat{\mathbf{D}}_{(r-1)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\mathbf{e}_{i(r)}\mathbf{e}_{i(r)}^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\mathbf{Z}_i\hat{\mathbf{D}}_{(r-1)}\right] \\
&= \hat{\sigma}^2_{(r-1)}\mathbf{D}_s - \frac{1}{M}\sum_{i=1}^{M}\left[\hat{\sigma}^2_{(r-1)}\mathbf{D}_s\mathbf{Z}_i^\top \mathbf{V}_{is}^{-1}\mathbf{Z}_i\mathbf{D}_s - \mathbf{D}_s\mathbf{Z}_i^\top \mathbf{V}_{is}^{-1}\mathbf{e}_{i(r)}\mathbf{e}_{i(r)}^\top \mathbf{V}_{is}^{-1}\mathbf{Z}_i\mathbf{D}_s\right]
\end{aligned}
$$

- *Sifat konstanta skalar pada perkalian matriks*: $(\hat{\sigma}^2\mathbf{D}_s)(\hat{\sigma}^{-2}\mathbf{V}_{is}^{-1})(\hat{\sigma}^2\mathbf{D}_s) = \hat{\sigma}^2\mathbf{D}_s\mathbf{V}_{is}^{-1}\mathbf{D}_s$ dan $(\hat{\sigma}^2)^2(\hat{\sigma}^{-2})^2 = 1$.

Membagi kedua ruas dengan $\hat{\sigma}^2_{(r-1)}$ langsung menghasilkan **Persamaan (2.120)** pada `demidenko-2013` (hlm. PDF 118):

$$
\mathbf{D}_{s+1} = \mathbf{D}_s - \frac{1}{M}\sum_{i=1}^{M}\left[\mathbf{D}_s\mathbf{Z}_i^\top \mathbf{V}_{is}^{-1}\mathbf{Z}_i\mathbf{D}_s - \hat{\sigma}^{-2}_{(r-1)}\mathbf{D}_s\mathbf{Z}_i^\top \mathbf{V}_{is}^{-1}\mathbf{e}_{i(r)}\mathbf{e}_{i(r)}^\top \mathbf{V}_{is}^{-1}\mathbf{Z}_i\mathbf{D}_s\right]
$$

Artinya, rumus pembaruan $\hat{\mathbf{D}}_{(r)}$ pada `hajjem-2011` dan `demidenko-2013` adalah **rumus yang sama secara aljabar**, hanya berbeda skala faktor $\sigma^2$. Pada titik konvergensi (*fixed point*), kedua versi juga memenuhi persamaan skor MLE yang sama persis ($\partial \ell_{\text{obs}} / \partial \sigma^2 = 0$ dan $\partial \ell_{\text{obs}} / \partial \mathbf{D} = \mathbf{0}$, `demidenko-2013`, hlm. PDF 119).

---

### 3. Arti Statistik Suku Koreksi *Trace* dan $\boldsymbol{\Omega}_i$

Kedua rumus M-step memiliki struktur identik: **kuadrat dugaan titik + koreksi ketidakpastian posterior**.

1. **Pada $\hat{\mathbf{D}}_{(r)}$:**
   - Suku pertama $\hat{\mathbf{b}}_{i(r)}\hat{\mathbf{b}}_{i(r)}^\top$ adalah kuadrat prediksi BLUP. Karena BLUP mengalami *shrinkage* ke arah $\mathbf{0}$, ragam antar $\hat{\mathbf{b}}_i$ selalu lebih kecil daripada ragam sebenarnya $\mathbf{D}$.
   - Suku kedua $\boldsymbol{\Omega}_{i(r-1)} = \hat{\mathbf{D}}_{(r-1)} - \hat{\mathbf{D}}_{(r-1)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(r-1)}^{-1}\mathbf{Z}_i\hat{\mathbf{D}}_{(r-1)}$ menambahkan kembali ketidakpastian bersyarat $\operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i)$ agar dugaan $\hat{\mathbf{D}}_{(r)}$ tidak menyusut bias ke bawah.

2. **Pada $\hat{\sigma}^2_{(r)}$:**
   - Suku pertama $\hat{\boldsymbol{\epsilon}}_{i(r)}^\top \hat{\boldsymbol{\epsilon}}_{i(r)}$ adalah jumlah kuadrat residual terduga. Karena $\hat{\mathbf{b}}_{i(r)}$ ikut menyesuaikan diri dengan data $\mathbf{y}_i$, residual terduga $\hat{\boldsymbol{\epsilon}}_{i(r)}$ selalu terlalu kecil dibandingkan galat sejati $\boldsymbol{\epsilon}_i$.
   - Suku kedua $\hat{\sigma}^2_{(r-1)}[n_i - \hat{\sigma}^2_{(r-1)}\operatorname{tr}(\hat{\mathbf{V}}_{i(r-1)}^{-1})] = \operatorname{tr}(\mathbf{Z}_i\boldsymbol{\Omega}_{i(r-1)}\mathbf{Z}_i^\top)$ adalah jumlah ragam prediksi $\mathbf{Z}_i(\mathbf{b}_i - \hat{\mathbf{b}}_i)$ yang hilang karena mengganti $\mathbf{b}_i$ sejati dengan $\hat{\mathbf{b}}_i$.

#### Pemeriksaan Batas (*Sanity Check*) pada Model *Random Intercept*

Untuk model *random intercept* ($q = 1$, $\mathbf{Z}_i = \mathbf{1}_{n_i}$, $\mathbf{D} = \tau_0^2$), pada Subtopik 2.2 kita sudah memperoleh $\Omega_i = \frac{\sigma^2 \tau_0^2}{n_i \tau_0^2 + \sigma^2}$. Maka suku koreksi *trace* menjadi:

$$
\sigma^2\left[n_i - \sigma^2\operatorname{tr}\!\left(\mathbf{V}_i^{-1}\right)\right] = \operatorname{tr}\!\left(\mathbf{Z}_i\Omega_i\mathbf{Z}_i^\top\right) = n_i\Omega_i = \frac{n_i \tau_0^2}{n_i \tau_0^2 + \sigma^2}\,\sigma^2 = \lambda_i\sigma^2
$$

Perhatikan hasil penting ini: karena faktor *shrinkage* memenuhi $0 < \lambda_i < 1$, maka untuk setiap sekolah:

$$
0 < n_i - \sigma^2\operatorname{tr}\!\left(\mathbf{V}_i^{-1}\right) = \lambda_i < 1
$$

Artinya, suku koreksi *trace* **pasti bernilai positif** dan besarnya setara dengan $\lambda_i$ bagian dari satu pengamatan galat ($\lambda_i\sigma^2$). Saat $\tau_0^2 \to \infty$ atau $n_i \to \infty$, $\lambda_i \to 1$, sehingga koreksi setiap sekolah mendekati $1 \cdot \sigma^2$ (tepat mengompensasi hilangnya 1 derajat bebas akibat menduga 1 intersep acak sekolah $b_i$).

---

### 4. Bukti $\hat{\mathbf{D}}_{(r)}$ Selalu Definit Positif dan Karakteristik Konvergensi EM

Salah satu alasan utama algoritma EM sangat stabil untuk LMM dan MERF adalah jaminan bahwa matriks ragam $\hat{\mathbf{D}}_{(r)}$ **tidak pernah rusak menjadi tidak definit positif** (`demidenko-2013`, Bab 2 Bagian 2.12, Persamaan 2.121, hlm. PDF 119).

#### 4.1 Ilustrasi Struktur Matriks Ukuran Mini ($q = 2$: *Random Intercept* + *Random Slope*)

Misalkan $\hat{\mathbf{b}}_i = \begin{bmatrix} \hat{b}_{i0} \\ \hat{b}_{i1} \end{bmatrix} \in \mathbb{R}^{2 \times 1}$ dan $\boldsymbol{\Omega}_i = \begin{bmatrix} \omega_{00} & \omega_{01} \\ \omega_{01} & \omega_{11} \end{bmatrix} \in \mathbb{R}^{2 \times 2}$. Kontribusi sekolah ke-$i$ terhadap $\hat{\mathbf{D}}_{(r)}$ adalah penjumlahan dua matriks $2 \times 2$:

$$
\hat{\mathbf{b}}_i\hat{\mathbf{b}}_i^\top + \boldsymbol{\Omega}_i =
\underbrace{\begin{bmatrix} \hat{b}_{i0}^2 & \hat{b}_{i0}\hat{b}_{i1} \\ \hat{b}_{i0}\hat{b}_{i1} & \hat{b}_{i1}^2 \end{bmatrix}}_{\text{rank } \le 1 \text{ (semidefinit positif)}}
+
\underbrace{\begin{bmatrix} \omega_{00} & \omega_{01} \\ \omega_{01} & \omega_{11} \end{bmatrix}}_{\text{definit positif } (\omega_{00}>0,\; \omega_{00}\omega_{11}-\omega_{01}^2>0)}
$$

Perhatikan bahwa $\hat{\mathbf{b}}_i\hat{\mathbf{b}}_i^\top$ sendiri hanya ber-rank $1$ (determinannya $\hat{b}_{i0}^2\hat{b}_{i1}^2 - (\hat{b}_{i0}\hat{b}_{i1})^2 = 0$), sehingga hanya semidefinit positif. Kehadiran $\boldsymbol{\Omega}_i$ lah yang menjamin jumlahnya selalu definit positif penuh!

#### 4.2 Bukti Induksi (`demidenko-2013`, Persamaan 2.121, hlm. PDF 119)

**Klaim:** Jika matriks awal $\hat{\mathbf{D}}_{(0)}$ simetris definit positif, maka $\hat{\mathbf{D}}_{(r)}$ simetris definit positif untuk setiap iterasi $r \ge 1$.

**Bukti (dengan induksi matematika):**
1. **Basis induksi ($r = 0$):** $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$ jelas simetris definit positif.
2. **Langkah induksi:** Asumsikan $\hat{\mathbf{D}}_{(r-1)}$ simetris definit positif dan $\hat{\sigma}^2_{(r-1)} > 0$. Ambil sebarang vektor tak nol $\mathbf{u} \in \mathbb{R}^{q \times 1}$ ($\mathbf{u} \neq \mathbf{0}$), lalu hitung bentuk kuadratik $\mathbf{u}^\top \hat{\mathbf{D}}_{(r)}\mathbf{u}$:
   $$
   \mathbf{u}^\top \hat{\mathbf{D}}_{(r)}\mathbf{u} = \frac{1}{M}\sum_{i=1}^{M}\left(\mathbf{u}^\top \hat{\mathbf{b}}_{i(r)}\hat{\mathbf{b}}_{i(r)}^\top \mathbf{u} + \mathbf{u}^\top \boldsymbol{\Omega}_{i(r-1)}\mathbf{u}\right)
   $$
   - Suku pertama: $\mathbf{u}^\top \hat{\mathbf{b}}_{i(r)}\hat{\mathbf{b}}_{i(r)}^\top \mathbf{u} = (\hat{\mathbf{b}}_{i(r)}^\top \mathbf{u})^2 \ge 0$ (kuadrat bilangan real tidak pernah negatif, sehingga $\hat{\mathbf{b}}_{i(r)}\hat{\mathbf{b}}_{i(r)}^\top$ **semidefinit positif**).
   - Suku kedua: dari Subtopik 2.2, kita sudah membuktikan identitas $\boldsymbol{\Omega}_{i(r-1)} = \hat{\sigma}^2_{(r-1)}(\mathbf{Z}_i^\top \mathbf{Z}_i + \hat{\sigma}^2_{(r-1)}\hat{\mathbf{D}}_{(r-1)}^{-1})^{-1}$. Karena $\hat{\mathbf{D}}_{(r-1)}$ definit positif maka $\hat{\mathbf{D}}_{(r-1)}^{-1}$ definit positif, $\mathbf{Z}_i^\top \mathbf{Z}_i$ semidefinit positif, dan jumlahnya definit positif. Invers dari matriks simetris definit positif juga simetris definit positif, sehingga $\mathbf{u}^\top \boldsymbol{\Omega}_{i(r-1)}\mathbf{u} > 0$.
   - Karena setiap suku adalah jumlah bilangan $\ge 0$ dan bilangan $> 0$, maka $\mathbf{u}^\top \hat{\mathbf{D}}_{(r)}\mathbf{u} > 0$ untuk semua $\mathbf{u} \neq \mathbf{0}$. Terbukti $\hat{\mathbf{D}}_{(r)}$ **simetris definit positif**.

#### 4.3 Keunggulan dan Keterbatasan Algoritma EM (`demidenko-2013`, hlm. PDF 119)

`demidenko-2013` merangkum dua keunggulan dan satu kelemahan utama EM dibandingkan Newton-Raphson (NR) dan Fisher Scoring (FS):
- **Keunggulan 1 (Monoton naik):** Nilai *observed-data log-likelihood* meningkat pada setiap iterasi ($\ell_{s+1} > \ell_s$) selama gradien belum nol.
- **Keunggulan 2 (Menjaga $\hat{\mathbf{D}}_{(r)}$ definit positif):** Tidak seperti NR dan FS yang dapat menghasilkan matriks ragam negatif di tengah iterasi, EM selalu menghasilkan matriks definit positif di setiap langkah berhingga.
- **Kelemahan (Konvergensi lambat dekat batas nol):** Jika nilai sejati $\mathbf{D}$ sangat dekat dengan $\mathbf{0}$ (ragam antar sekolah hampir tidak ada), laju konvergensi EM dapat menjadi lambat. Selain itu, jika titik awal dipilih $\hat{\mathbf{D}}_{(0)} = \mathbf{0}$, maka semua $\hat{\mathbf{D}}_{(r)} = \mathbf{0}$ (algoritma terjebak di nol), sehingga inisialisasi awal wajib definit positif seperti $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$.

---

### 5. Ilustrasi Numerik Mini: Satu Siklus Penuh M-Step ($M = 2$ Sekolah)

Kita lanjutkan **Sekolah A** dari Subtopik 2.2 dan tambahkan **Sekolah B** dengan struktur yang sama ($q = 1$, $\mathbf{Z}_i = \begin{bmatrix} 1 \\ 1 \end{bmatrix}$, $n_A = n_B = 2$, total $N = 4$ siswa) pada iterasi $r = 1$, dengan parameter awal $\hat{\beta}_0 = 480$, $\hat{\tau}^2_{0(0)} = 800$, dan $\hat{\sigma}^2_{(0)} = 1600$:

- **Sekolah A (dari Subtopik 2.2):** $\mathbf{y}_A = \begin{bmatrix} 520 \\ 560 \end{bmatrix}$, $\hat{b}_{A(1)} = +30$, $\Omega_{A(0)} = 400$, $\hat{\boldsymbol{\epsilon}}_{A(1)} = \begin{bmatrix} 10 \\ 50 \end{bmatrix}$, $\hat{\boldsymbol{\epsilon}}_{A(1)}^\top \hat{\boldsymbol{\epsilon}}_{A(1)} = 2600$, dan koreksi *trace* $= 800$.
- **Sekolah B:** $\mathbf{y}_B = \begin{bmatrix} 400 \\ 440 \end{bmatrix}$ (rata-rata $\bar{y}_B = 420$).

#### Langkah 1: Hitung besaran E-step untuk Sekolah B
- **Faktor *shrinkage* dan BLUP:**
  - Rumus simbolik: $\lambda_B = \frac{n_B \hat{\tau}^2_{0(0)}}{n_B \hat{\tau}^2_{0(0)} + \hat{\sigma}^2_{(0)}}$ dan $\hat{b}_{B(1)} = \lambda_B(\bar{y}_B - \hat{\beta}_0)$.
  - Peta simbol: $n_B = 2$, $\hat{\tau}^2_{0(0)} = 800$, $\hat{\sigma}^2_{(0)} = 1600$, $\bar{y}_B = 420$, $\hat{\beta}_0 = 480$.
  - Substitusi angka:
    $$
    \lambda_B = \frac{2 \cdot 800}{2 \cdot 800 + 1600} = 0{,}50, \qquad
    \hat{b}_{B(1)} = 0{,}50 \cdot (420 - 480) = -30
    $$
- **Ragam bersyarat $\Omega_{B(0)}$ dan suku koreksi *trace*:**
  - Rumus simbolik: $\Omega_{B(0)} = (1 - \lambda_B)\hat{\tau}^2_{0(0)}$ dan $\operatorname{tr}(\mathbf{Z}_B\Omega_{B(0)}\mathbf{Z}_B^\top) = \lambda_B\hat{\sigma}^2_{(0)}$.
  - Substitusi angka:
    $$
    \Omega_{B(0)} = (1 - 0{,}50)(800) = 400, \qquad
    \operatorname{tr}\!\left(\mathbf{Z}_B\Omega_{B(0)}\mathbf{Z}_B^\top\right) = 0{,}50 \cdot 1600 = 800
    $$
- **Residual terduga $\hat{\boldsymbol{\epsilon}}_{B(1)}$:**
  - Rumus simbolik: $\hat{\boldsymbol{\epsilon}}_{B(1)} = \mathbf{y}_B - \hat{\beta}_0\mathbf{1}_2 - \hat{b}_{B(1)}\mathbf{1}_2$.
  - Substitusi angka:
    $$
    \hat{\boldsymbol{\epsilon}}_{B(1)} = \begin{bmatrix} 400 \\ 440 \end{bmatrix} - 480\begin{bmatrix} 1 \\ 1 \end{bmatrix} - (-30)\begin{bmatrix} 1 \\ 1 \end{bmatrix} = \begin{bmatrix} -50 \\ -10 \end{bmatrix}
    \implies \hat{\boldsymbol{\epsilon}}_{B(1)}^\top \hat{\boldsymbol{\epsilon}}_{B(1)} = (-50)^2 + (-10)^2 = 2600
    $$

#### Langkah 2: Hitung pembaruan M-step $\hat{\sigma}^2_{(1)}$ dan $\hat{\tau}^2_{0(1)}$
1. **Pembaruan ragam galat $\hat{\sigma}^2_{(1)}$:**
   - Rumus simbolik: $\hat{\sigma}^2_{(1)} = \frac{1}{N}\sum_{i \in \{A, B\}}\left[\hat{\boldsymbol{\epsilon}}_{i(1)}^\top \hat{\boldsymbol{\epsilon}}_{i(1)} + \lambda_i\hat{\sigma}^2_{(0)}\right]$.
   - Peta simbol: $N = 4$, $\hat{\boldsymbol{\epsilon}}_{A(1)}^\top \hat{\boldsymbol{\epsilon}}_{A(1)} = 2600$, $\hat{\boldsymbol{\epsilon}}_{B(1)}^\top \hat{\boldsymbol{\epsilon}}_{B(1)} = 2600$, $\lambda_A\hat{\sigma}^2_{(0)} = 800$, $\lambda_B\hat{\sigma}^2_{(0)} = 800$.
   - Substitusi angka:
     $$
     \hat{\sigma}^2_{(1)} = \frac{(2600 + 800) + (2600 + 800)}{4} = \frac{3400 + 3400}{4} = \frac{6800}{4} = 1700
     $$
   *(Bandingkan dengan cara naif tanpa koreksi trace: $\frac{2600 + 2600}{4} = 1300$, terlalu rendah sebesar $400$.)*

2. **Pembaruan ragam antar sekolah $\hat{\tau}^2_{0(1)}$:**
   - Rumus simbolik: $\hat{\tau}^2_{0(1)} = \frac{1}{M}\sum_{i \in \{A, B\}}\left[\hat{b}_{i(1)}^2 + \Omega_{i(0)}\right]$.
   - Peta simbol: $M = 2$, $\hat{b}_{A(1)} = 30$, $\hat{b}_{B(1)} = -30$, $\Omega_{A(0)} = 400$, $\Omega_{B(0)} = 400$.
   - Substitusi angka:
     $$
     \hat{\tau}^2_{0(1)} = \frac{(30^2 + 400) + ((-30)^2 + 400)}{2} = \frac{1300 + 1300}{2} = 1300
     $$
   *(Bandingkan dengan cara naif tanpa $\Omega_i$: $\frac{900 + 900}{2} = 900$, terlalu rendah sebesar $400$.)*

---

### 6. Koneksi ke Skripsi

1. **Step 2 algoritma MERF (`hajjem-2014`, Bagian 2, hlm. PDF 4):** Rumus pembaruan $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$ pada MERF **100% identik** dengan rumus M-step LMM yang baru diturunkan di atas. Satu-satunya perbedaan ada pada definisi residualnya: $\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \hat{f}(\mathbf{X}_i)_{(r)} - \mathbf{Z}_i\hat{\mathbf{b}}_{i(r)}$, dengan $\hat{f}(\mathbf{X}_i)_{(r)}$ berasal dari prediksi *out-of-bag* *random forest* (bukan $\mathbf{X}_i\hat{\boldsymbol{\beta}}_{(r)}$).
2. **Stabilitas numerik pada data PISA 2025:** Karena bukti induksi di Bagian 4 menjamin $\hat{\mathbf{D}}_{(r)}$ selalu definit positif (asalkan $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$) dan $\hat{\sigma}^2_{(r)} > 0$, iterasi EM pada MERF aman dari kegagalan invers matriks $\hat{\mathbf{D}}_{(r)}^{-1}$ maupun $\hat{\mathbf{V}}_{i(r)}^{-1}$ saat nanti diterapkan pada ratusan sekolah PISA 2025.

---

## 7. Latihan Pemahaman Singkat

1. **(Analitis / Bukti singkat):** Andaikan pada inisialisasi Step 0 seseorang keliru menetapkan $\hat{\mathbf{D}}_{(0)} = \mathbf{0}_{q \times q}$ (bukan $\mathbf{I}_q$). Tunjukkan dengan memakai rumus Step 1 ($\hat{\mathbf{b}}_{i(1)}$) dan Step 2 ($\hat{\mathbf{D}}_{(1)}$) mengapa algoritma EM akan langsung terjebak di $\hat{\mathbf{D}}_{(r)} = \mathbf{0}$ selamanya untuk semua $r \ge 1$!
2. **(Konseptual / Desain model):** Pada model *random intercept* ($q = 1$), kita baru saja melihat bahwa suku koreksi *trace* untuk sekolah ke-$i$ bernilai $\lambda_i\sigma^2$. Misalkan kita membandingkan dua dataset PISA dengan jumlah total siswa sama ($N = 1000$): Dataset 1 terdiri dari $M = 20$ sekolah besar ($n_i = 50$), sedangkan Dataset 2 terdiri dari $M = 200$ sekolah kecil ($n_i = 5$). Dengan nilai $\tau_0^2$ dan $\sigma^2$ yang sama, pada dataset manakah **total proporsi koreksi *trace* terhadap $\hat{\sigma}^2$** (yakni $\frac{1}{N}\sum_{i=1}^{M}\lambda_i\sigma^2$) jauh lebih besar, dan apa makna statistiknya?

<div style="page-break-before: always;"></div>

#### Pembahasan Latihan (Subtopik 2.3)

1. **Mengapa inisialisasi $\hat{\mathbf{D}}_{(0)} = \mathbf{0}_{q \times q}$ membuat EM terjebak di nol selamanya:**
   Misalkan pada Step 0 ditetapkan $\hat{\mathbf{D}}_{(0)} = \mathbf{0}_{q \times q}$ dan $\hat{\sigma}^2_{(0)} > 0$.
   - **Pada Step 1 ($r = 1$):** Matriks kovarians marginal menjadi $\hat{\mathbf{V}}_{i(0)} = \mathbf{Z}_i\mathbf{0}\mathbf{Z}_i^\top + \hat{\sigma}^2_{(0)}\mathbf{I}_{n_i} = \hat{\sigma}^2_{(0)}\mathbf{I}_{n_i}$, lalu prediksi BLUP setiap sekolah menjadi:
     $$
     \hat{\mathbf{b}}_{i(1)} = \hat{\mathbf{D}}_{(0)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1}\left(\mathbf{y}_i - \mathbf{X}_i\hat{\boldsymbol{\beta}}_{(1)}\right) = \mathbf{0}\cdot\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1}\left(\mathbf{y}_i - \mathbf{X}_i\hat{\boldsymbol{\beta}}_{(1)}\right) = \mathbf{0}_{q \times 1}
     $$
   - **Pada Step 2 ($r = 1$):** Kovarians bersyarat menjadi $\boldsymbol{\Omega}_{i(0)} = \hat{\mathbf{D}}_{(0)} - \hat{\mathbf{D}}_{(0)}\mathbf{Z}_i^\top \hat{\mathbf{V}}_{i(0)}^{-1}\mathbf{Z}_i\hat{\mathbf{D}}_{(0)} = \mathbf{0} - \mathbf{0} = \mathbf{0}_{q \times q}$. Maka pembaruan $\hat{\mathbf{D}}_{(1)}$ adalah:
     $$
     \hat{\mathbf{D}}_{(1)} = \frac{1}{M}\sum_{i=1}^{M}\left(\hat{\mathbf{b}}_{i(1)}\hat{\mathbf{b}}_{i(1)}^\top + \boldsymbol{\Omega}_{i(0)}\right) = \frac{1}{M}\sum_{i=1}^{M}\left(\mathbf{0} + \mathbf{0}\right) = \mathbf{0}_{q \times q}
     $$
   - **Kesimpulan induksi:** Karena $\hat{\mathbf{D}}_{(1)} = \mathbf{0}_{q \times q}$, kondisi awal iterasi $r = 2$ persis sama dengan $r = 1$, sehingga $\hat{\mathbf{D}}_{(r)} = \mathbf{0}_{q \times q}$ dan $\hat{\mathbf{b}}_{i(r)} = \mathbf{0}$ untuk semua $r \ge 1$. Titik $\mathbf{D} = \mathbf{0}$ adalah titik tetap (*fixed point*) batas yang menjebak algoritma EM (`demidenko-2013`, Bab 2 Bagian 2.12, hlm. PDF 119). Oleh karena itu, inisialisasi wajib definit positif (seperti $\hat{\mathbf{D}}_{(0)} = \mathbf{I}_q$).

2. **Perbandingan total koreksi *trace* pada Dataset 1 ($M = 20, n = 50$) vs Dataset 2 ($M = 200, n = 5$):**
   Karena seluruh sekolah berukuran sama ($n_i = n = N/M$), maka $\lambda_i = \lambda = \frac{n\tau_0^2}{n\tau_0^2 + \sigma^2}$ bernilai sama untuk setiap sekolah. Total kontribusi koreksi *trace* pada $\hat{\sigma}^2$ dapat disederhanakan secara simbolik:
   $$
   \frac{1}{N}\sum_{i=1}^{M}\lambda_i\sigma^2 = \frac{M\lambda}{N}\sigma^2 = \frac{\lambda}{n}\sigma^2 = \frac{1}{n}\cdot\frac{n\tau_0^2}{n\tau_0^2 + \sigma^2}\,\sigma^2 = \frac{\tau_0^2\sigma^2}{n\tau_0^2 + \sigma^2} = \frac{\sigma^2}{n + \sigma^2/\tau_0^2}
   $$
   Karena penyebut $n + \sigma^2/\tau_0^2$ membesar seiring bertambahnya $n$, nilai koreksi *trace* **jauh lebih besar pada Dataset 2 ($M = 200$ sekolah kecil, $n = 5$)** dibandingkan Dataset 1 ($M = 20$ sekolah besar, $n = 50$).
   - **Verifikasi numerik singkat** (misalkan $\tau_0^2 = 500$ dan $\sigma^2 = 1500$, sehingga $\sigma^2/\tau_0^2 = 3$):
     - Dataset 1 ($n = 50$): $\frac{1500}{50 + 3} = \frac{1500}{53} \approx 28{,}30$ (sekitar $1{,}89\%$ dari $\sigma^2$).
     - Dataset 2 ($n = 5$): $\frac{1500}{5 + 3} = \frac{1500}{8} = 187{,}50$ (tepat $12{,}5\%$ dari $\sigma^2$, lebih dari enam kali lipat lebih besar).
   - **Makna statistik:** Untuk total $N = 1000$ siswa yang sama, Dataset 2 harus menduga jauh lebih banyak efek acak sekolah ($200$ intersep sekolah vs hanya $20$ intersep sekolah). Semakin banyak efek sekolah yang diduga per total pengamatan, semakin besar bagian variasi galat yang "terserap" ke dalam prediksi $\hat{b}_i$ (sehingga residual terduga $\hat{\boldsymbol{\epsilon}}_i$ menyusut lebih tajam), dan koreksi *trace* harus mengompensasi lebih banyak agar dugaan $\hat{\sigma}^2$ tetap tidak bias ke bawah.
