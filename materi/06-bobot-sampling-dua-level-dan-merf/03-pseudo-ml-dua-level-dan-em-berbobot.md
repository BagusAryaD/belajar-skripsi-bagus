# Modul 6.3: Pseudo-ML Dua Level dan EM Berbobot

## Subtopik 6.3: Penurunan *Pseudo-Maximum Likelihood* Dua Level pada $\mathbf{V}_i$, $\hat{\mathbf{b}}_i$, $\hat{\mathbf{D}}$, $\hat{\sigma}^2$, dan $\text{GLL}_w$

**Sumber primer utama:** `rabe-hesketh-2006` (Bagian 4.1 sampai 4.2, Persamaan 4 sampai 5, PDF hlm. 6 sampai 7) dan `pfeffermann-1998` (Bagian 3, PDF hlm. 4 sampai 6).
**Sumber pendamping aljabar EM:** Modul 2 (`demidenko-2013`, Bab 2 Bagian 2.12, PDF hlm. 118 sampai 120) dan Modul 4.2 (`hajjem-2014`, Bagian 2, PDF hlm. 3 sampai 4).

---

### 1. Gagasan Inti: *Pseudo-Log-Likelihood* Dua Level melalui Interpretasi Duplikasi

Pada Subtopik 6.1 dan 6.2 kita sudah menyiapkan dua set bobot terpisah untuk setiap sekolah $i = 1, \dots, m$ dan siswa $j = 1, \dots, n_i$:
- **Bobot level-2 (sekolah):** $w_i^{(2)} = w_i^{\text{sch}} > 0$ (`W_NRASCHBWT`), tidak perlu diskalakan.
- **Bobot level-1 terskala (siswa dalam sekolah):** $w_{j|i}^* > 0$ (hasil penskalaan *Cluster* atau *ECluster* dari $w_{j|i}^{\text{kond}} = \text{W\_FSTUWT} / \text{W\_NRASCHBWT}$), disusun dalam matriks diagonal $\mathbf{W}_i^* = \operatorname{diag}(w_{1|i}^*, \dots, w_{n_i|i}^*) \in \mathbb{R}^{n_i \times n_i}$.

Pertanyaan utamanya sekarang: **di mana tepatnya $w_i^{(2)}$ dan $\mathbf{W}_i^*$ masuk ke dalam persamaan LMM dan algoritma EM?**

Cara paling jernih untuk memahaminya adalah **interpretasi duplikasi** (*replication interpretation*) dari `pfeffermann-1998` (Bagian 3, PDF hlm. 5) dan `rabe-hesketh-2006` (Bagian 4.2, PDF hlm. 7): bayangkan bobot berupa bilangan bulat.
1. **Di dalam sekolah ke-$i$ (level-1):** setiap siswa ke-$j$ diperlakukan seolah-olah diduplikasi sebanyak $w_{j|i}^*$ kali. Karena siswa di dalam sekolah saling independen bila $\mathbf{b}_i$ diketahui, kontribusi *log-likelihood* bersyarat level-1 sekolah ke-$i$ menjadi:
   $$\ell_i^{(1)}(\mathbf{b}_i) = \sum_{j=1}^{n_i} w_{j|i}^* \, \ln f(y_{ij} \mid \mathbf{b}_i)$$
2. **Antar-sekolah (level-2):** setelah $\mathbf{b}_i$ diintegralkan keluar untuk memperoleh *log-likelihood* marginal sekolah ke-$i$, setiap sekolah ke-$i$ diperlakukan seolah-olah diduplikasi sebanyak $w_i^{(2)}$ kali. Inilah fungsi ***two-level log-pseudolikelihood*** (`rabe-hesketh-2006`, Bagian 4.2, Persamaan 4 sampai 5, PDF hlm. 6 sampai 7):

$$
\ell_{\text{PML}}(\boldsymbol{\theta}) = \sum_{i=1}^{m} w_i^{(2)} \, \ln \left( \int_{\mathbb{R}^q} \exp\!\left\{ \sum_{j=1}^{n_i} w_{j|i}^* \, \ln f(y_{ij} \mid \mathbf{b}_i) \right\} g(\mathbf{b}_i; \mathbf{D}) \, d\mathbf{b}_i \right)
$$

Daftar simbol dan dimensi:
- $\boldsymbol{\theta}$: kumpulan parameter model ($\boldsymbol{\beta}$ atau $f(\cdot)$, $\mathbf{D}$, dan $\sigma^2$).
- $f(y_{ij} \mid \mathbf{b}_i)$: fungsi densitas bersyarat respon siswa $y_{ij}$ jika *random effects* $\mathbf{b}_i \in \mathbb{R}^{q \times 1}$ diketahui.
- $g(\mathbf{b}_i; \mathbf{D})$: fungsi densitas normal multivariat $\mathcal{N}(\mathbf{0}, \mathbf{D})$ bagi $\mathbf{b}_i$, dengan $\mathbf{D} \in \mathbb{R}^{q \times q}$.
- $w_{j|i}^* > 0$: bobot level-1 terskala siswa ke-$j$ di sekolah ke-$i$ (skalar).
- $w_i^{(2)} > 0$: bobot level-2 sekolah ke-$i$ (skalar).

**Bukti 1 baris invariansi skala level-2 (melengkapi Subtopik 6.2 Bagian 3.4):** jika seluruh $w_i^{(2)}$ dikalikan konstanta $c > 0$, maka $\ell_{\text{PML}}(\boldsymbol{\theta})$ hanya berubah menjadi $c \cdot \ell_{\text{PML}}(\boldsymbol{\theta})$. Karena $c \frac{\partial \ell_{\text{PML}}}{\partial \boldsymbol{\theta}} = \mathbf{0} \iff \frac{\partial \ell_{\text{PML}}}{\partial \boldsymbol{\theta}} = \mathbf{0}$, titik maksimum $\hat{\boldsymbol{\theta}}$ **tidak bergeser sedikit pun**. Sebaliknya, mengubah $w_{j|i}^*$ mengubah isi pangkat di dalam integral sehingga langsung memengaruhi estimasi $\mathbf{D}$ dan $\sigma^2$.

---

### 2. Kasus Gaussian: Mengapa Bobot Level-1 Mengubah $\mathbf{R}_i$ Menjadi $\sigma^2 (\mathbf{W}_i^*)^{-1}$

Pada LMM (Modul 1) dan MERF (Modul 4), model bersyarat bagi respon siswa ke-$j$ di sekolah ke-$i$ berdistribusi normal:

$$y_{ij} \mid \mathbf{b}_i \sim \mathcal{N}\!\left(\mu_{ij} + \mathbf{z}_{ij}^\top \mathbf{b}_i, \; \sigma^2\right)$$

dengan $\mu_{ij} = \mathbf{x}_{ij}^\top \boldsymbol{\beta}$ (pada LMM) atau $\mu_{ij} = f(\mathbf{x}_{ij})$ (pada MERF). Substitusikan densitas normal ke dalam suku level-1 $\ell_i^{(1)}(\mathbf{b}_i)$:

$$
\begin{aligned}
\ell_i^{(1)}(\mathbf{b}_i) &= \sum_{j=1}^{n_i} w_{j|i}^* \left[ -\frac{1}{2}\ln(2\pi \sigma^2) - \frac{(y_{ij} - \mu_{ij} - \mathbf{z}_{ij}^\top \mathbf{b}_i)^2}{2\sigma^2} \right] \\
&= -\frac{1}{2} \left(\sum_{j=1}^{n_i} w_{j|i}^*\right) \ln(2\pi \sigma^2) - \frac{1}{2\sigma^2} \sum_{j=1}^{n_i} w_{j|i}^* (y_{ij} - \mu_{ij} - \mathbf{z}_{ij}^\top \mathbf{b}_i)^2 && \text{\footnotesize[Sifat: linearitas penjumlahan]} \\
&= -\frac{1}{2} \operatorname{tr}(\mathbf{W}_i^*) \ln(2\pi \sigma^2) - \frac{1}{2} (\mathbf{y}_i - \boldsymbol{\mu}_i - \mathbf{Z}_i \mathbf{b}_i)^\top \left[\sigma^2 (\mathbf{W}_i^*)^{-1}\right]^{-1} (\mathbf{y}_i - \boldsymbol{\mu}_i - \mathbf{Z}_i \mathbf{b}_i) && \text{\footnotesize[Sifat: } \frac{1}{\sigma^2}\mathbf{W}_i^* = \left(\sigma^2 (\mathbf{W}_i^*)^{-1}\right)^{-1}\text{\footnotesize]}
\end{aligned}
$$

**Hasil kunci yang menyatukan seluruh aljabar:** pada bentuk kuadratik, bobot level-1 terskala $\mathbf{W}_i^*$ bekerja persis seperti mengganti matriks kovarians galat homogen $\mathbf{R}_i = \sigma^2 \mathbf{I}_{n_i}$ menjadi matriks kovarians galat berbobot:

$$\mathbf{R}_{i,w} = \sigma^2 (\mathbf{W}_i^*)^{-1} \in \mathbb{R}^{n_i \times n_i}, \qquad \mathbf{V}_{i,w} = \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top + \sigma^2 (\mathbf{W}_i^*)^{-1} \in \mathbb{R}^{n_i \times n_i}$$

#### Ilustrasi Eksplisit Matriks $\mathbf{R}_{i,w}$ dan $\mathbf{V}_{i,w}$ Ukuran $4 \times 4$

Untuk model *random intercept* ($q = 1$, $\mathbf{Z}_i = [1, 1, 1, 1]^\top$, $\mathbf{D} = D$) pada Sekolah 1 dengan $n_1 = 4$ siswa dan bobot terskala $w_{1|1}^*, \dots, w_{4|1}^*$:

$$
\mathbf{R}_{1,w} = \begin{bmatrix}
\dfrac{\sigma^2}{w_{1|1}^*} & 0 & 0 & 0 \\
0 & \dfrac{\sigma^2}{w_{2|1}^*} & 0 & 0 \\
0 & 0 & \dfrac{\sigma^2}{w_{3|1}^*} & 0 \\
0 & 0 & 0 & \dfrac{\sigma^2}{w_{4|1}^*}
\end{bmatrix}_{4 \times 4}, \qquad
\mathbf{V}_{1,w} = \begin{bmatrix}
D + \dfrac{\sigma^2}{w_{1|1}^*} & D & D & D \\
D & D + \dfrac{\sigma^2}{w_{2|1}^*} & D & D \\
D & D & D + \dfrac{\sigma^2}{w_{3|1}^*} & D \\
D & D & D & D + \dfrac{\sigma^2}{w_{4|1}^*}
\end{bmatrix}_{4 \times 4}
$$

**Asal-usul sifat matriks $\mathbf{V}_{i,w}$:** karena $\mathbf{W}_i^*$ simetris definit positif (Subtopik 6.1 sampai 6.2) dan $\sigma^2 > 0$, maka $\mathbf{R}_{i,w} = \sigma^2 (\mathbf{W}_i^*)^{-1}$ simetris definit positif. Karena $\mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top$ simetris semidefinit positif ($\mathbf{u}^\top \mathbf{Z}_i \mathbf{D} \mathbf{Z}_i^\top \mathbf{u} \ge 0$), penjumlahannya $\mathbf{V}_{i,w}$ dijamin **simetris definit positif**, sehingga inversnya $\mathbf{V}_{i,w}^{-1}$ selalu ada dan determinannya $\lvert \mathbf{V}_{i,w} \rvert > 0$.

---

### 3. Penurunan Lima Komponen EM Berbobot Dua Level

Sekarang kita turunkan tepat bagaimana $\mathbf{W}_i^*$ (level-1) dan $w_i^{(2)}$ (level-2) masuk ke setiap persamaan E-step, M-step, dan konvergensi GLL.

#### 3.1. E-step: BLUP $\hat{\mathbf{b}}_i$ dan Kovarians Bersyarat $\mathbf{C}_{i,w}$ (Hanya Memakai $\mathbf{W}_i^*$)

Karena *random effects* $\mathbf{b}_i$ bersifat spesifik di dalam sekolah ke-$i$, distribusi posterior $\mathbf{b}_i \mid \mathbf{y}_i$ ditentukan oleh hasil kali $\exp\{\ell_i^{(1)}(\mathbf{b}_i)\} \, g(\mathbf{b}_i; \mathbf{D})$ di dalam integral sekolah ke-$i$. Bobot sekolah $w_i^{(2)}$ berada **di luar** logaritma integral, sehingga **$w_i^{(2)}$ tidak masuk ke rumus $\hat{\mathbf{b}}_i$ maupun $\mathbf{C}_{i,w}$**.

Dengan mengganti $\mathbf{R}_i$ menjadi $\mathbf{R}_{i,w} = \sigma^2 (\mathbf{W}_i^*)^{-1}$ dan $\mathbf{V}_i$ menjadi $\mathbf{V}_{i,w}$ pada rumus distribusi bersyarat normal multivariat (Modul 0.2 dan Modul 2.2), diperoleh:

$$
\hat{\mathbf{b}}_i = \mathbb{E}_w[\mathbf{b}_i \mid \mathbf{y}_i] = \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_{i,w}^{-1} (\mathbf{y}_i - \boldsymbol{\mu}_i) \in \mathbb{R}^{q \times 1}
$$

$$
\mathbf{C}_{i,w} \equiv \operatorname{Cov}_w(\mathbf{b}_i \mid \mathbf{y}_i) = \mathbf{D} - \mathbf{D} \mathbf{Z}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{Z}_i \mathbf{D} \in \mathbb{R}^{q \times q}
$$

Menggunakan identitas matriks Woodbury (sama seperti Modul 1.3), keduanya dapat ditulis dalam bentuk presisi yang sangat transparan:

$$
\mathbf{C}_{i,w} = \left(\frac{1}{\sigma^2} \mathbf{Z}_i^\top \mathbf{W}_i^* \mathbf{Z}_i + \mathbf{D}^{-1}\right)^{-1}, \qquad
\hat{\mathbf{b}}_i = \left(\mathbf{Z}_i^\top \mathbf{W}_i^* \mathbf{Z}_i + \sigma^2 \mathbf{D}^{-1}\right)^{-1} \mathbf{Z}_i^\top \mathbf{W}_i^* (\mathbf{y}_i - \boldsymbol{\mu}_i)
$$

**Bentuk skalar untuk *random intercept* ($q = 1$, $\mathbf{Z}_i = \mathbf{1}_{n_i}$, $\mathbf{D} = D$):**
Karena $\mathbf{Z}_i^\top \mathbf{W}_i^* \mathbf{Z}_i = \sum_{j=1}^{n_i} w_{j|i}^* = w_{\cdot|i}^*$, diperoleh:

$$
C_{i,w} = \left(\frac{w_{\cdot|i}^*}{\sigma^2} + \frac{1}{D}\right)^{-1}, \qquad
\hat{b}_i = \frac{\sum_{j=1}^{n_i} w_{j|i}^* (y_{ij} - \mu_{ij})}{w_{\cdot|i}^* + \sigma^2 / D}
$$

Perhatikan benang merah langsung dengan Subtopik 6.2: pada penyebut $C_{i,w}$ dan $\hat{b}_i$, yang menentukan *shrinkage* sekolah ke-$i$ adalah **$w_{\cdot|i}^* = \sum_{j=1}^{n_i} w_{j|i}^*$**! Dengan penskalaan *Cluster*, $w_{\cdot|i}^* = n_i$ (jumlah siswa aktual), bukan ukuran klaster semu $w_{\cdot|i} = 225$.

#### 3.2. M-step untuk $\hat{\mathbf{D}}$ (Memakai Bobot Level-2 $w_i^{(2)}$)

Pada *complete-data log-pseudolikelihood*, bagian yang bergantung pada $\mathbf{D}$ adalah $\sum_{i=1}^{m} w_i^{(2)} \left[-\frac{1}{2}\ln\lvert \mathbf{D} \rvert - \frac{1}{2}\mathbf{b}_i^\top \mathbf{D}^{-1} \mathbf{b}_i\right]$. Ambil ekspektasi bersyarat (E-step) menggunakan sifat $\mathbb{E}[\mathbf{b}_i \mathbf{b}_i^\top \mid \mathbf{y}_i] = \hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \mathbf{C}_{i,w}$, lalu turunkan terhadap $\mathbf{D}^{-1}$ dan samakan dengan $\mathbf{0}$ (mengikuti langkah turunan matriks Modul 2.3):

$$
\begin{aligned}
\frac{\partial Q_w}{\partial \mathbf{D}^{-1}} &= \frac{1}{2} \sum_{i=1}^{m} w_i^{(2)} \mathbf{D} - \frac{1}{2} \sum_{i=1}^{m} w_i^{(2)} \left(\hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \mathbf{C}_{i,w}\right) = \mathbf{0} && \text{\footnotesize[Sifat: } \frac{\partial \ln\lvert \mathbf{D}^{-1}\rvert}{\partial \mathbf{D}^{-1}} = \mathbf{D},\; \frac{\partial \operatorname{tr}(\mathbf{A}\mathbf{D}^{-1})}{\partial \mathbf{D}^{-1}} = \mathbf{A}^\top\text{\footnotesize]} \\
\left(\sum_{i=1}^{m} w_i^{(2)}\right) \hat{\mathbf{D}} &= \sum_{i=1}^{m} w_i^{(2)} \left(\hat{\mathbf{b}}_i \hat{\mathbf{b}}_i^\top + \mathbf{C}_{i,w}\right)
\end{aligned}
$$

Sehingga rumus pembaruan $\hat{\mathbf{D}}_{(r)}$ pada iterasi ke-$r$ adalah:

$$
\hat{\mathbf{D}}_{(r)} = \frac{\sum_{i=1}^{m} w_i^{(2)} \left(\hat{\mathbf{b}}_{i(r)} \hat{\mathbf{b}}_{i(r)}^\top + \mathbf{C}_{i,w(r-1)}\right)}{\sum_{i=1}^{m} w_i^{(2)}} \in \mathbb{R}^{q \times q}
$$

*(Cek konsistensi: jika $w_i^{(2)} = 1$ untuk seluruh sekolah, penyebut menjadi $m$ dan rumus kembali tepat ke Modul 2.3 dan Modul 4.2.)*

#### 3.3. M-step untuk $\hat{\sigma}^2$ (Memakai Kedua Bobot $w_i^{(2)}$ dan $\mathbf{W}_i^*$)

Bagian *complete-data log-pseudolikelihood* yang bergantung pada $\sigma^2$ adalah:

$$\sum_{i=1}^{m} w_i^{(2)} \left[ -\frac{1}{2} \operatorname{tr}(\mathbf{W}_i^*) \ln(\sigma^2) - \frac{1}{2\sigma^2} (\mathbf{y}_i - \boldsymbol{\mu}_i - \mathbf{Z}_i \mathbf{b}_i)^\top \mathbf{W}_i^* (\mathbf{y}_i - \boldsymbol{\mu}_i - \mathbf{Z}_i \mathbf{b}_i) \right]$$

Definisikan residual bersyarat $\hat{\boldsymbol{\epsilon}}_{i(r)} = \mathbf{y}_i - \boldsymbol{\mu}_{i(r)} - \mathbf{Z}_i \hat{\mathbf{b}}_{i(r)} \in \mathbb{R}^{n_i \times 1}$. Karena $\mathbf{y}_i - \boldsymbol{\mu}_i - \mathbf{Z}_i \mathbf{b}_i = \hat{\boldsymbol{\epsilon}}_i - \mathbf{Z}_i(\mathbf{b}_i - \hat{\mathbf{b}}_i)$, ambil ekspektasi bersyarat dari bentuk kuadratiknya:

$$
\begin{aligned}
\mathbb{E}_w\!\left[\boldsymbol{\epsilon}_i^\top \mathbf{W}_i^* \boldsymbol{\epsilon}_i \mid \mathbf{y}_i\right] &= \hat{\boldsymbol{\epsilon}}_i^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_i + \mathbb{E}_w\!\left[(\mathbf{b}_i - \hat{\mathbf{b}}_i)^\top \mathbf{Z}_i^\top \mathbf{W}_i^* \mathbf{Z}_i (\mathbf{b}_i - \hat{\mathbf{b}}_i) \mid \mathbf{y}_i\right] && \text{\footnotesize[Sifat: suku silang nol karena } \mathbb{E}_w[\mathbf{b}_i - \hat{\mathbf{b}}_i \mid \mathbf{y}_i] = \mathbf{0}\text{\footnotesize]} \\
&= \hat{\boldsymbol{\epsilon}}_i^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_i + \operatorname{tr}\!\left(\mathbf{Z}_i^\top \mathbf{W}_i^* \mathbf{Z}_i \mathbf{C}_{i,w}\right) && \text{\footnotesize[Sifat: } \mathbb{E}[\mathbf{u}^\top \mathbf{A} \mathbf{u}] = \operatorname{tr}(\mathbf{A}\operatorname{Cov}(\mathbf{u})) \text{ bila } \mathbb{E}[\mathbf{u}]=\mathbf{0}\text{\footnotesize]} \\
&= \hat{\boldsymbol{\epsilon}}_i^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_i + \operatorname{tr}\!\left(\mathbf{W}_i^* \mathbf{Z}_i \mathbf{C}_{i,w} \mathbf{Z}_i^\top\right) && \text{\footnotesize[Sifat siklik trace: } \operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})\text{\footnotesize]}
\end{aligned}
$$

Turunkan $Q_w$ terhadap $\sigma^2$ dan samakan dengan $0$, maka diperoleh rumus pembaruan $\hat{\sigma}^2_{(r)}$:

$$
\hat{\sigma}^2_{(r)} = \frac{\sum_{i=1}^{m} w_i^{(2)} \left\{ \hat{\boldsymbol{\epsilon}}_{i(r)}^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_{i(r)} + \operatorname{tr}\!\left(\mathbf{W}_i^* \mathbf{Z}_i \mathbf{C}_{i,w(r-1)} \mathbf{Z}_i^\top\right) \right\}}{\sum_{i=1}^{m} w_i^{(2)} \operatorname{tr}(\mathbf{W}_i^*)}
$$

Untuk kasus *random intercept* ($q = 1$, $\mathbf{Z}_i = \mathbf{1}_{n_i}$), suku *trace* menyederhana menjadi skalar yang sangat ringkas: $\operatorname{tr}(\mathbf{W}_i^* \mathbf{1}_{n_i} C_{i,w} \mathbf{1}_{n_i}^\top) = C_{i,w} \operatorname{tr}(\mathbf{W}_i^*) = C_{i,w} \, w_{\cdot|i}^*$.

#### 3.4. Kriteria Konvergensi *Weighted GLL* ($\text{GLL}_w$) dan Kasus Linear (GLS Berbobot)

1. ***Weighted Generalized Log-Likelihood* ($\text{GLL}_w$):** memperluas GLL `hajjem-2014` (Modul 4.2) dengan menyertakan $w_i^{(2)}$ di luar kurung klaster dan $\mathbf{W}_i^*$ di dalam suku level-1:
   $$
   \text{GLL}_w = \sum_{i=1}^{m} w_i^{(2)} \left\{ \frac{1}{\hat{\sigma}^2} \hat{\boldsymbol{\epsilon}}_i^\top \mathbf{W}_i^* \hat{\boldsymbol{\epsilon}}_i + \hat{\mathbf{b}}_i^\top \hat{\mathbf{D}}^{-1} \hat{\mathbf{b}}_i + \ln \lvert \hat{\mathbf{D}} \rvert + \operatorname{tr}(\mathbf{W}_i^*) \ln(\hat{\sigma}^2) \right\}
   $$
   *(Cek konsistensi: saat $w_i^{(2)} = 1$ dan $\mathbf{W}_i^* = \mathbf{I}_{n_i}$, $\operatorname{tr}(\mathbf{W}_i^*) = n_i$, sehingga $\text{GLL}_w$ kembali persis ke GLL `hajjem-2014`.)*
2. **Kasus Linear Pembanding ($\hat{\boldsymbol{\beta}}_{\text{PML}}$):** apabila bagian *fixed effects* berbentuk linear $\boldsymbol{\mu}_i = \mathbf{X}_i \boldsymbol{\beta}$, memaksimumkan $\ell_{\text{PML}}$ terhadap $\boldsymbol{\beta}$ menghasilkan penduga GLS berbobot dua level (sama dengan Stage 1 PWIGLS pada `pfeffermann-1998`, Persamaan 8, PDF hlm. 5 sampai 6):
   $$
   \hat{\boldsymbol{\beta}}_{\text{PML}} = \left(\sum_{i=1}^{m} w_i^{(2)} \mathbf{X}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{X}_i\right)^{-1} \left(\sum_{i=1}^{m} w_i^{(2)} \mathbf{X}_i^\top \mathbf{V}_{i,w}^{-1} \mathbf{y}_i\right)
   $$

---

### 4. Contoh Numerik Mini Terverifikasi (1 Iterasi EM Berbobot Dua Level)

Kita gunakan dua sekolah dari Subtopik 6.1 dan 6.2 ($n_1 = n_4 = 4$, model *random intercept* $q = 1$) dengan bobot sekolah $w_1^{(2)} = 1,25$, $w_4^{(2)} = 5,50$, serta bobot level-1 terskala ***Cluster*** ($\operatorname{tr}(\mathbf{W}_1^*) = \operatorname{tr}(\mathbf{W}_4^*) = 4$):
- **Sekolah 1:** $\mathbf{y}_1 = [520;\; 540;\; 510;\; 550]^\top$, $\boldsymbol{\mu}_1 = [500;\; 500;\; 490;\; 490]^\top$, $\mathbf{w}_1^* = [\tfrac{8}{9};\; \tfrac{8}{9};\; \tfrac{10}{9};\; \tfrac{10}{9}]^\top$.
- **Sekolah 4:** $\mathbf{y}_4 = [430;\; 450;\; 440;\; 460]^\top$, $\boldsymbol{\mu}_4 = [460;\; 460;\; 470;\; 470]^\top$, $\mathbf{w}_4^* = [\tfrac{20}{21};\; \tfrac{20}{21};\; \tfrac{20}{21};\; \tfrac{24}{21}]^\top$.
- Nilai parameter iterasi sebelumnya: $\hat{D}_{(0)} = 400$ dan $\hat{\sigma}^2_{(0)} = 200$.

#### Langkah 1: Hitung residual marginal dan E-step ($\hat{b}_i$ dan $C_{i,w}$)

1. **Rumus simbolik:** $r_{ij} = y_{ij} - \mu_{ij}$, $C_{i,w} = \left(\dfrac{w_{\cdot|i}^*}{\hat{\sigma}^2_{(0)}} + \dfrac{1}{\hat{D}_{(0)}}\right)^{-1}$, dan $\hat{b}_i = \dfrac{\sum_j w_{j|i}^* r_{ij}}{w_{\cdot|i}^* + \hat{\sigma}^2_{(0)} / \hat{D}_{(0)}}$.
2. **Pemetaan dan substitusi:**
   - Karena $w_{\cdot|1}^* = w_{\cdot|4}^* = 4$, $\hat{\sigma}^2_{(0)} = 200$, $\hat{D}_{(0)} = 400$:
     $$C_{1,w} = C_{4,w} = \left(\frac{4}{200} + \frac{1}{400}\right)^{-1} = \left(\frac{9}{400}\right)^{-1} = 44,4444$$
     dan penyebut $\hat{b}_i$ adalah $4 + \frac{200}{400} = 4,50$.
   - **Sekolah 1:** $\mathbf{r}_1 = [20;\; 40;\; 20;\; 60]^\top$, sehingga $\sum_j w_{j|1}^* r_{1j} = \tfrac{8}{9}(20) + \tfrac{8}{9}(40) + \tfrac{10}{9}(20) + \tfrac{10}{9}(60) = 142,2222$:
     $$\hat{b}_1 = \frac{142,2222}{4,50} = +31,6049$$
   - **Sekolah 4:** $\mathbf{r}_4 = [-30;\; -10;\; -30;\; -10]^\top$, sehingga $\sum_j w_{j|4}^* r_{4j} = \tfrac{20}{21}(-30 - 10 - 30) + \tfrac{24}{21}(-10) = -78,0952$:
     $$\hat{b}_4 = \frac{-78,0952}{4,50} = -17,3545$$

#### Langkah 2: Hitung M-step ($\hat{D}_{(1)}$ dan $\hat{\sigma}^2_{(1)}$) dan bandingkan dengan Tak Berbobot

1. **Pembaruan $\hat{D}_{(1)}$:**
   - Rumus simbolik: $\hat{D}_{(1)} = \dfrac{\sum_i w_i^{(2)} (\hat{b}_i^2 + C_{i,w})}{\sum_i w_i^{(2)}}$.
   - Substitusi ($w_1^{(2)} = 1,25$, $w_4^{(2)} = 5,50$, total $= 6,75$):
     $$\hat{D}_{(1)} = \frac{1,25\,(31,6049^2 + 44,4444) + 5,50\,((-17,3545)^2 + 44,4444)}{1,25 + 5,50} = \frac{1.304,14 + 1.900,93}{6,75} = 474,8255$$
2. **Pembaruan $\hat{\sigma}^2_{(1)}$:**
   - Residual bersyarat: $\hat{\boldsymbol{\epsilon}}_1 = \mathbf{r}_1 - 31,6049\mathbf{1}_4 = [-11,6049;\; 8,3951;\; -11,6049;\; 28,3951]^\top$ menghasilkan $\hat{\boldsymbol{\epsilon}}_1^\top \mathbf{W}_1^* \hat{\boldsymbol{\epsilon}}_1 = 1.227,8616$.
   - $\hat{\boldsymbol{\epsilon}}_4 = \mathbf{r}_4 - (-17,3545)\mathbf{1}_4 = [-12,6455;\; 7,3545;\; -12,6455;\; 7,3545]^\top$ menghasilkan $\hat{\boldsymbol{\epsilon}}_4^\top \mathbf{W}_4^* \hat{\boldsymbol{\epsilon}}_4 = 417,9166$.
   - Suku koreksi *trace* di tiap sekolah: $C_{i,w} w_{\cdot|i}^* = 44,4444 \times 4 = 177,7778$.
   - Substitusi ke rumus $\hat{\sigma}^2_{(1)}$ (penyebut $= 1,25(4) + 5,50(4) = 27,00$):
     $$\hat{\sigma}^2_{(1)} = \frac{1,25\,(1.227,8616 + 177,7778) + 5,50\,(417,9166 + 177,7778)}{27,00} = \frac{1.757,05 + 3.276,32}{27,00} = 186,4211$$
3. **Bandingkan langsung dengan EM tak berbobot ($w_i^{(2)} = 1$, $\mathbf{W}_i^* = \mathbf{I}_4$):**

| Besaran | EM Tak Berbobot ($w^{(2)} = 1, \mathbf{W}^* = \mathbf{I}$) | EM Berbobot Dua Level ($w^{(2)} = [1,25;\; 5,50]$, *Cluster*) |
|---|---:|---:|
| $\hat{b}_1$ / $\hat{b}_4$ | $+31,1111$ / $-17,7778$ | $+31,6049$ / $-17,3545$ |
| $C_{1,w}$ / $C_{4,w}$ | $44,4444$ / $44,4444$ | $44,4444$ / $44,4444$ |
| $\hat{D}_{(1)}$ | $686,4198$ | **$474,8255$** |
| $\hat{\sigma}^2_{(1)}$ | $241,9753$ | **$186,4211$** |

Perhatikan efek nyata bobot sekolah: pada EM tak berbobot, Sekolah 1 (yang berdeviasi besar) dan Sekolah 4 diberi porsi $1 : 1$ sehingga $\hat{D}_{(1)}$ tertarik naik ke $686,42$. Pada EM berbobot, Sekolah 4 mewakili $4,4\times$ lebih banyak sekolah di populasi ($5,50$ vs $1,25$) sehingga $\hat{D}_{(1)}$ turun ke $474,83$ dan $\hat{\sigma}^2_{(1)}$ turun ke $186,42$.

---

### 5. Koneksi Langsung ke Skripsi

Kelima persamaan di Bagian 3 ($\mathbf{V}_{i,w}$, $\hat{\mathbf{b}}_i$, $\mathbf{C}_{i,w}$, $\hat{\mathbf{D}}_{(r)}$, $\hat{\sigma}^2_{(r)}$, dan $\text{GLL}_w$) adalah **mesin EM berbobot dua level yang sama persis** yang dipakai baik untuk:
1. Validasi kasus linear terhadap `WeMix::mix(..., cWeights = TRUE)` di R, maupun
2. *Patch* komponen E-step dan M-step pada `merf.py` yang akan kita bedah lengkap pada **Subtopik 6.4**.

---

### Latihan Cek Pemahaman

1. **Konseptual:** Pada rumus E-step untuk BLUP $\hat{\mathbf{b}}_i$ dan kovarians bersyarat $\mathbf{C}_{i,w}$ di Bagian 3.1, mengapa bobot sekolah $w_i^{(2)}$ **tidak** muncul, sedangkan pada M-step $\hat{\mathbf{D}}_{(r)}$ di Bagian 3.2, $w_i^{(2)}$ muncul di pembilang dan penyebut?
2. **Verifikasi Aljabar:** Tunjukkan dalam 2 baris aljabar bahwa jika seluruh bobot sekolah $w_i^{(2)}$ pada rumus $\hat{\mathbf{D}}_{(r)}$ dan $\hat{\sigma}^2_{(r)}$ (Bagian 3.2 dan 3.3) dikalikan dengan konstanta $c = 10$, maka nilai $\hat{\mathbf{D}}_{(r)}$ dan $\hat{\sigma}^2_{(r)}$ tidak berubah sama sekali.
