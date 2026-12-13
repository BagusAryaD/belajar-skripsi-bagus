# Modul 0: Penyegaran Fondasi (OLS/GLS, Normal Multivariat, dan MLE)

**Sumber pendamping:** `demidenko-2013` (*Mixed Models: Theory and Applications with R*, Bab 2 Bagian 2.4.2 PDF hlm. 101, serta Bab 3 Bagian 3.6.1 PDF hlm. 168 sampai 169).

---

## Subtopik 0.1: Aljabar Matriks OLS Saat Galat Berkorelasi dan Pengantar GLS

### 1. Definisi Formal dan Ilustrasi Bentuk Matriks

Model regresi linear dalam bentuk matriks untuk $N$ pengamatan (misalnya $N$ siswa secara keseluruhan) ditulis sebagai:

$$
\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}
$$

Keterangan simbol dan dimensi:
- $\mathbf{y} \in \mathbb{R}^{N \times 1}$: vektor variabel respon (skor siswa).
- $\mathbf{X} \in \mathbb{R}^{N \times p}$: matriks desain prediktor (termasuk kolom angka $1$ untuk intersep), dengan $p$ adalah jumlah parameter *fixed effects*.
- $\boldsymbol{\beta} \in \mathbb{R}^{p \times 1}$: vektor parameter regresi yang tidak diketahui.
- $\boldsymbol{\epsilon} \in \mathbb{R}^{N \times 1}$: vektor galat acak dengan $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$.

#### A. Seperti apa isi matriks $\operatorname{Cov}(\boldsymbol{\epsilon})$ secara umum?

Misalkan ada $N = 4$ siswa dengan vektor galat $\boldsymbol{\epsilon} = \begin{pmatrix} \epsilon_1 \\ \epsilon_2 \\ \epsilon_3 \\ \epsilon_4 \end{pmatrix} \in \mathbb{R}^{4 \times 1}$.

Matriks kovarians $\operatorname{Cov}(\boldsymbol{\epsilon}) \in \mathbb{R}^{4 \times 4}$ adalah tabel $4 \times 4$ yang berisi **ragam** masing-masing galat di diagonal utama, dan **kovarians** antar pasangan galat di luar diagonal:

$$
\operatorname{Cov}(\boldsymbol{\epsilon}) =
\begin{pmatrix}
\operatorname{Var}(\epsilon_1) & \operatorname{Cov}(\epsilon_1, \epsilon_2) & \operatorname{Cov}(\epsilon_1, \epsilon_3) & \operatorname{Cov}(\epsilon_1, \epsilon_4) \\
\operatorname{Cov}(\epsilon_2, \epsilon_1) & \operatorname{Var}(\epsilon_2) & \operatorname{Cov}(\epsilon_2, \epsilon_3) & \operatorname{Cov}(\epsilon_2, \epsilon_4) \\
\operatorname{Cov}(\epsilon_3, \epsilon_1) & \operatorname{Cov}(\epsilon_3, \epsilon_2) & \operatorname{Var}(\epsilon_3) & \operatorname{Cov}(\epsilon_3, \epsilon_4) \\
\operatorname{Cov}(\epsilon_4, \epsilon_1) & \operatorname{Cov}(\epsilon_4, \epsilon_2) & \operatorname{Cov}(\epsilon_4, \epsilon_3) & \operatorname{Var}(\epsilon_4)
\end{pmatrix}
$$

Perhatikan: baris ke-$j$ dan kolom ke-$k$ menyatakan kovarians antara galat siswa ke-$j$ dan siswa ke-$k$. Karena $\operatorname{Cov}(\epsilon_j, \epsilon_k) = \operatorname{Cov}(\epsilon_k, \epsilon_j)$, matriks ini selalu simetris.

#### B. Seperti apa bentuk $\operatorname{Cov}(\boldsymbol{\epsilon}) = \sigma^2 \mathbf{I}_N$ pada OLS klasik?

Pada OLS klasik, diasumsikan dua hal:
1. Ragam galat setiap siswa sama (homoskedastis): $\operatorname{Var}(\epsilon_1) = \operatorname{Var}(\epsilon_2) = \operatorname{Var}(\epsilon_3) = \operatorname{Var}(\epsilon_4) = \sigma^2$.
2. Galat antar siswa berbeda tidak berkorelasi: $\operatorname{Cov}(\epsilon_j, \epsilon_k) = 0$ untuk semua $j \neq k$.

Untuk $N = 4$, matriks identitas $\mathbf{I}_4$ dan hasil kalinya dengan skalar $\sigma^2$ berbentuk:

$$
\operatorname{Cov}(\boldsymbol{\epsilon}) = \sigma^2 \mathbf{I}_4 = \sigma^2
\begin{pmatrix}
1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 \\
0 & 0 & 1 & 0 \\
0 & 0 & 0 & 1
\end{pmatrix}
=
\begin{pmatrix}
\sigma^2 & 0 & 0 & 0 \\
0 & \sigma^2 & 0 & 0 \\
0 & 0 & \sigma^2 & 0 \\
0 & 0 & 0 & \sigma^2
\end{pmatrix}
$$

Jadi $\sigma^2 \mathbf{I}_N$ artinya semua elemen diagonal utama bernilai $\sigma^2$, dan seluruh elemen di luar diagonal bernilai $0$.

#### C. Seperti apa bentuk $\operatorname{Cov}(\boldsymbol{\epsilon}) = \mathbf{V}$ pada data berklaster (siswa dalam sekolah)?

Sekarang bayangkan $4$ siswa tadi berasal dari $2$ sekolah:
- Siswa 1 dan Siswa 2 berasal dari **Sekolah A**.
- Siswa 3 dan Siswa 4 berasal dari **Sekolah B**.

Siswa dari sekolah yang sama berbagi lingkungan sekolah yang sama, sehingga galatnya saling berkorelasi dengan kovarians misalnya $c \neq 0$ (sementara antar siswa dari sekolah berbeda tetap $0$). Bentuk matriks $\mathbf{V} \in \mathbb{R}^{4 \times 4}$ menjadi:

$$
\operatorname{Cov}(\boldsymbol{\epsilon}) = \mathbf{V} =
\begin{pmatrix}
\sigma^2 & c & 0 & 0 \\
c & \sigma^2 & 0 & 0 \\
0 & 0 & \sigma^2 & c \\
0 & 0 & c & \sigma^2
\end{pmatrix}
=
\begin{pmatrix}
\mathbf{V}_A & \mathbf{0} \\
\mathbf{0} & \mathbf{V}_B
\end{pmatrix}
$$

dengan blok untuk Sekolah A adalah $\mathbf{V}_A = \begin{pmatrix} \sigma^2 & c \\ c & \sigma^2 \end{pmatrix} \in \mathbb{R}^{2 \times 2}$ dan blok untuk Sekolah B adalah $\mathbf{V}_B = \begin{pmatrix} \sigma^2 & c \\ c & \sigma^2 \end{pmatrix} \in \mathbb{R}^{2 \times 2}$.

Bentuk seperti ini disebut **matriks blok diagonal**: elemen tak nol hanya muncul di dalam blok masing-masing sekolah, sedangkan di luar blok bernilai $0$. Karena ada angka $c \neq 0$ di luar diagonal utama, maka $\mathbf{V} \neq \sigma^2 \mathbf{I}_4$.

Menurut `demidenko-2013` (Bab 3 Bagian 3.6.1, PDF hlm. 168), baik estimator OLS maupun *generalized least squares* (GLS) bersifat tak bias pada model regresi linear asalkan $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$ (dan matriks kovarians diketahui pada GLS).

---

### 2. Penurunan Matematis Langkah demi Langkah

#### A. Mengapa $\hat{\boldsymbol{\beta}}_{\text{OLS}}$ tetap tak bias?

Mulai dari rumus estimator OLS, lalu substitusikan $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$:

$$
\begin{aligned}
\hat{\boldsymbol{\beta}}_{\text{OLS}} &= (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y} \\
&= (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top (\mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}) && \text{[substitusi model } \mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}\text{]} \\
&= (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{X}\boldsymbol{\beta} + (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \boldsymbol{\epsilon} && \text{[sifat distributif: } \mathbf{A}(\mathbf{B}+\mathbf{C}) = \mathbf{A}\mathbf{B} + \mathbf{A}\mathbf{C}\text{]} \\
&= \mathbf{I}_p \boldsymbol{\beta} + (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \boldsymbol{\epsilon} && \text{[sifat invers: } \mathbf{M}^{-1}\mathbf{M} = \mathbf{I}_p \text{ dengan } \mathbf{M} = \mathbf{X}^\top\mathbf{X}\text{]} \\
&= \boldsymbol{\beta} + (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \boldsymbol{\epsilon} && \text{[sifat matriks identitas: } \mathbf{I}_p \boldsymbol{\beta} = \boldsymbol{\beta}\text{]}
\end{aligned}
$$

Sekarang kita hitung nilai ekspektasi $\mathbb{E}[\hat{\boldsymbol{\beta}}_{\text{OLS}}]$ secara perlahan. Ingat bahwa dalam kerangka regresi dengan $\mathbf{X}$ tetap (non-stokastik):
- $\boldsymbol{\beta}$ adalah parameter tetap (konstanta), bukan variabel acak.
- $\mathbf{X}$ adalah matriks data prediktor yang dianggap tetap, sehingga seluruh matriks $(\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top$ adalah **matriks konstanta**.
- Satu-satunya bagian yang acak hanyalah vektor galat $\boldsymbol{\epsilon}$.

Untuk mempermudah pembacaan, misalkan $\mathbf{A} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \in \mathbb{R}^{p \times N}$ (matriks konstanta). Maka $\hat{\boldsymbol{\beta}}_{\text{OLS}} = \boldsymbol{\beta} + \mathbf{A}\boldsymbol{\epsilon}$. Sekarang terapkan $\mathbb{E}[\cdot]$ ke kedua ruas:

$$
\begin{aligned}
\mathbb{E}[\hat{\boldsymbol{\beta}}_{\text{OLS}}] &= \mathbb{E}[\boldsymbol{\beta} + \mathbf{A}\boldsymbol{\epsilon}] \\
&= \mathbb{E}[\boldsymbol{\beta}] + \mathbb{E}[\mathbf{A}\boldsymbol{\epsilon}] && \text{[Sifat 1: kelinearan ekspektasi]} \\
&= \boldsymbol{\beta} + \mathbb{E}[\mathbf{A}\boldsymbol{\epsilon}] && \text{[Sifat 2: ekspektasi konstanta]} \\
&= \boldsymbol{\beta} + \mathbf{A}\mathbb{E}[\boldsymbol{\epsilon}] && \text{[Sifat 3: matriks konstanta keluar dari ekspektasi]} \\
&= \boldsymbol{\beta} + (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbb{E}[\boldsymbol{\epsilon}] && \text{[kembalikan definisi } \mathbf{A}\text{]} \\
&= \boldsymbol{\beta} + (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{0} && \text{[asumsi } \mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}\text{]} \\
&= \boldsymbol{\beta}
\end{aligned}
$$

> **Catatan sifat ekspektasi yang dipakai di atas:**
> - **Sifat 1 (kelinearan ekspektasi):** $\mathbb{E}[\mathbf{u} + \mathbf{v}] = \mathbb{E}[\mathbf{u}] + \mathbb{E}[\mathbf{v}]$.
> - **Sifat 2 (ekspektasi konstanta):** jika $\mathbf{c}$ adalah vektor konstanta, maka $\mathbb{E}[\mathbf{c}] = \mathbf{c}$.
> - **Sifat 3 (matriks konstanta keluar dari ekspektasi):** jika $\mathbf{A}$ adalah matriks konstanta dan $\mathbf{u}$ adalah vektor acak, maka $\mathbb{E}[\mathbf{A}\mathbf{u}] = \mathbf{A}\mathbb{E}[\mathbf{u}]$. Inilah alasan mengapa operator $\mathbb{E}[\cdot]$ pada akhirnya hanya tersisa pada $\boldsymbol{\epsilon}$.

Kesimpulan penting: pembuktian ketakbiasan ini **tidak pernah memakai** asumsi $\operatorname{Cov}(\boldsymbol{\epsilon}) = \sigma^2 \mathbf{I}_N$. Syaratnya hanya $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$.

#### B. Bagian mana yang rusak? Matriks kovarians $\operatorname{Cov}(\hat{\boldsymbol{\beta}}_{\text{OLS}})$

Dari hasil bagian A, kita punya $\hat{\boldsymbol{\beta}}_{\text{OLS}} = \boldsymbol{\beta} + \mathbf{A}\boldsymbol{\epsilon}$ dengan $\mathbf{A} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \in \mathbb{R}^{p \times N}$. Sekarang hitung kovariansnya:

$$
\begin{aligned}
\operatorname{Cov}(\hat{\boldsymbol{\beta}}_{\text{OLS}}) &= \operatorname{Cov}(\boldsymbol{\beta} + \mathbf{A}\boldsymbol{\epsilon}) \\
&= \operatorname{Cov}(\mathbf{A}\boldsymbol{\epsilon}) && \text{[Sifat 4: pergeseran konstanta pada kovarians]} \\
&= \mathbf{A} \operatorname{Cov}(\boldsymbol{\epsilon}) \mathbf{A}^\top && \text{[Sifat 5: transformasi linear kovarians]}
\end{aligned}
$$

> **Catatan sifat kovarians yang dipakai di atas:**
> - **Sifat 4 (pergeseran konstanta):** untuk vektor konstanta $\mathbf{c}$ dan vektor acak $\mathbf{u}$, berlaku $\operatorname{Cov}(\mathbf{c} + \mathbf{u}) = \operatorname{Cov}(\mathbf{u})$. Menambah konstanta hanya menggeser pusat, tidak mengubah keragaman.
> - **Sifat 5 (transformasi linear kovarians):** untuk matriks konstanta $\mathbf{A}$ dan vektor acak $\mathbf{u}$, berlaku $\operatorname{Cov}(\mathbf{A}\mathbf{u}) = \mathbf{A}\operatorname{Cov}(\mathbf{u})\mathbf{A}^\top$. Ini adalah versi matriks dari sifat skalar $\operatorname{Var}(a u) = a^2 \operatorname{Var}(u) = a \operatorname{Var}(u) a$.

Sebelum menyubstitusikan kembali $\mathbf{A}$, kita hitung dulu $\mathbf{A}^\top$:

$$
\begin{aligned}
\mathbf{A}^\top &= \left((\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top\right)^\top \\
&= (\mathbf{X}^\top)^\top \left((\mathbf{X}^\top \mathbf{X})^{-1}\right)^\top && \text{[Sifat 6: transposisi hasil kali } (\mathbf{M}\mathbf{N})^\top = \mathbf{N}^\top \mathbf{M}^\top\text{]} \\
&= \mathbf{X} (\mathbf{X}^\top \mathbf{X})^{-1} && \text{[Sifat 7: } (\mathbf{X}^\top)^\top = \mathbf{X} \text{ dan matriks simetris } \mathbf{S}^\top = \mathbf{S}\text{]}
\end{aligned}
$$

> **Catatan sifat transposisi yang dipakai di atas:**
> - **Sifat 6:** $(\mathbf{M}\mathbf{N})^\top = \mathbf{N}^\top \mathbf{M}^\top$ (urutan perkalian dibalik saat ditranspos).
> - **Sifat 7:** $(\mathbf{X}^\top)^\top = \mathbf{X}$, dan karena $\mathbf{X}^\top \mathbf{X}$ adalah matriks simetris, inversnya $(\mathbf{X}^\top \mathbf{X})^{-1}$ juga simetris sehingga $\left((\mathbf{X}^\top \mathbf{X})^{-1}\right)^\top = (\mathbf{X}^\top \mathbf{X})^{-1}$.

Sekarang bandingkan dua kasus:

1. **Jika $\operatorname{Cov}(\boldsymbol{\epsilon}) = \sigma^2 \mathbf{I}_N$ (asumsi OLS klasik):**

$$
\begin{aligned}
\operatorname{Cov}_{\text{klasik}}(\hat{\boldsymbol{\beta}}_{\text{OLS}}) &= \mathbf{A} (\sigma^2 \mathbf{I}_N) \mathbf{A}^\top \\
&= (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top (\sigma^2 \mathbf{I}_N) \mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1} \\
&= \sigma^2 (\mathbf{X}^\top \mathbf{X})^{-1} (\mathbf{X}^\top \mathbf{X}) (\mathbf{X}^\top \mathbf{X})^{-1} && \text{[skalar } \sigma^2 \text{ keluar dan } \mathbf{I}_N \text{ tidak mengubah matriks]} \\
&= \sigma^2 \mathbf{I}_p (\mathbf{X}^\top \mathbf{X})^{-1} && \text{[sifat invers: } (\mathbf{X}^\top \mathbf{X})^{-1}(\mathbf{X}^\top \mathbf{X}) = \mathbf{I}_p\text{]} \\
&= \sigma^2 (\mathbf{X}^\top \mathbf{X})^{-1}
\end{aligned}
$$

2. **Jika sebenarnya $\operatorname{Cov}(\boldsymbol{\epsilon}) = \mathbf{V}$ (galat berkorelasi):**

$$
\operatorname{Cov}_{\text{sebenarnya}}(\hat{\boldsymbol{\beta}}_{\text{OLS}}) = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{V} \mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1}
$$

Matriks $\mathbf{V}$ terjepit di tengah dan tidak bisa ditarik keluar seperti skalar $\sigma^2$. Perangkat lunak yang menjalankan OLS biasa tetap menghitung *standard error* dari $\hat{\sigma}^2 (\mathbf{X}^\top \mathbf{X})^{-1}$, padahal ragam sejatinya adalah $(\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{V} \mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1}$.

#### C. Pengantar *Generalized Least Squares* (GLS)

Karena $\mathbf{V}$ simetris definit positif, ada matriks akar invers simetris $\mathbf{V}^{-1/2} \in \mathbb{R}^{N \times N}$ yang memenuhi:
- $(\mathbf{V}^{-1/2})^\top = \mathbf{V}^{-1/2}$ (simetris),
- $\mathbf{V}^{-1/2}\mathbf{V}\mathbf{V}^{-1/2} = \mathbf{I}_N$,
- $\mathbf{V}^{-1/2}\mathbf{V}^{-1/2} = \mathbf{V}^{-1}$.

Kalikan kedua ruas model regresi dari kiri dengan $\mathbf{V}^{-1/2}$:

$$
\underbrace{\mathbf{V}^{-1/2}\mathbf{y}}_{\tilde{\mathbf{y}}} = \underbrace{\mathbf{V}^{-1/2}\mathbf{X}}_{\tilde{\mathbf{X}}}\boldsymbol{\beta} + \underbrace{\mathbf{V}^{-1/2}\boldsymbol{\epsilon}}_{\tilde{\boldsymbol{\epsilon}}}
$$

Cek matriks kovarians galat hasil transformasi $\tilde{\boldsymbol{\epsilon}}$ memakai Sifat 5 ($\operatorname{Cov}(\mathbf{A}\mathbf{u}) = \mathbf{A}\operatorname{Cov}(\mathbf{u})\mathbf{A}^\top$):

$$
\begin{aligned}
\operatorname{Cov}(\tilde{\boldsymbol{\epsilon}}) &= \operatorname{Cov}(\mathbf{V}^{-1/2}\boldsymbol{\epsilon}) \\
&= \mathbf{V}^{-1/2} \operatorname{Cov}(\boldsymbol{\epsilon}) (\mathbf{V}^{-1/2})^\top && \text{[Sifat 5: transformasi linear kovarians]} \\
&= \mathbf{V}^{-1/2} \mathbf{V} \mathbf{V}^{-1/2} && \text{[karena } \operatorname{Cov}(\boldsymbol{\epsilon}) = \mathbf{V} \text{ dan } (\mathbf{V}^{-1/2})^\top = \mathbf{V}^{-1/2}\text{]} \\
&= \mathbf{I}_N
\end{aligned}
$$

Galat $\tilde{\boldsymbol{\epsilon}}$ kini independen dan beragam $1$ (proses ini disebut *whitening*). Terapkan rumus OLS biasa pada $(\tilde{\mathbf{y}}, \tilde{\mathbf{X}})$ untuk memperoleh estimator **GLS**:

$$
\begin{aligned}
\hat{\boldsymbol{\beta}}_{\text{GLS}} &= (\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})^{-1} \tilde{\mathbf{X}}^\top \tilde{\mathbf{y}} \\
&= \left((\mathbf{V}^{-1/2}\mathbf{X})^\top (\mathbf{V}^{-1/2}\mathbf{X})\right)^{-1} (\mathbf{V}^{-1/2}\mathbf{X})^\top (\mathbf{V}^{-1/2}\mathbf{y}) \\
&= (\mathbf{X}^\top \mathbf{V}^{-1/2} \mathbf{V}^{-1/2} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{V}^{-1/2} \mathbf{V}^{-1/2} \mathbf{y} && \text{[Sifat 6 dan simetri } \mathbf{V}^{-1/2}\text{]} \\
&= (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{V}^{-1} \mathbf{y} && \text{[karena } \mathbf{V}^{-1/2}\mathbf{V}^{-1/2} = \mathbf{V}^{-1}\text{]}
\end{aligned}
$$

Sekarang kita turunkan matriks kovarians $\operatorname{Cov}(\hat{\boldsymbol{\beta}}_{\text{GLS}})$ secara lengkap langkah demi langkah (selaras dengan rumus GLS di `demidenko-2013`, Bab 2 Bagian 2.4.2, PDF hlm. 101).

Pertama, substitusikan $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$ ke rumus $\hat{\boldsymbol{\beta}}_{\text{GLS}}$:

$$
\begin{aligned}
\hat{\boldsymbol{\beta}}_{\text{GLS}} &= (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{V}^{-1} (\mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}) \\
&= (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}) \boldsymbol{\beta} + (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{V}^{-1} \boldsymbol{\epsilon} && \text{[sifat distributif]} \\
&= \mathbf{I}_p \boldsymbol{\beta} + (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{V}^{-1} \boldsymbol{\epsilon} && \text{[sifat invers: } \mathbf{M}^{-1}\mathbf{M} = \mathbf{I}_p\text{]} \\
&= \boldsymbol{\beta} + \mathbf{B}\boldsymbol{\epsilon}
\end{aligned}
$$

dengan $\mathbf{B} = (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{V}^{-1} \in \mathbb{R}^{p \times N}$ adalah matriks konstanta.

Kedua, hitung transpos $\mathbf{B}^\top$:

$$
\begin{aligned}
\mathbf{B}^\top &= \left( (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{V}^{-1} \right)^\top \\
&= (\mathbf{V}^{-1})^\top (\mathbf{X}^\top)^\top \left( (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \right)^\top && \text{[Sifat 6: } (\mathbf{P}\mathbf{Q}\mathbf{R})^\top = \mathbf{R}^\top \mathbf{Q}^\top \mathbf{P}^\top\text{]} \\
&= \mathbf{V}^{-1} \mathbf{X} (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} && \text{[Sifat 7: } \mathbf{V}^{-1} \text{ dan } (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \text{ simetris, } (\mathbf{X}^\top)^\top = \mathbf{X}\text{]}
\end{aligned}
$$

Ketiga, terapkan sifat kovarians pada $\hat{\boldsymbol{\beta}}_{\text{GLS}} = \boldsymbol{\beta} + \mathbf{B}\boldsymbol{\epsilon}$:

$$
\begin{aligned}
\operatorname{Cov}(\hat{\boldsymbol{\beta}}_{\text{GLS}}) &= \operatorname{Cov}(\boldsymbol{\beta} + \mathbf{B}\boldsymbol{\epsilon}) \\
&= \operatorname{Cov}(\mathbf{B}\boldsymbol{\epsilon}) && \text{[Sifat 4: pergeseran konstanta]} \\
&= \mathbf{B} \operatorname{Cov}(\boldsymbol{\epsilon}) \mathbf{B}^\top && \text{[Sifat 5: transformasi linear kovarians]} \\
&= \left((\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{V}^{-1}\right) \mathbf{V} \left(\mathbf{V}^{-1} \mathbf{X} (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}\right) && \text{[substitusi } \mathbf{B}, \operatorname{Cov}(\boldsymbol{\epsilon}) = \mathbf{V}, \text{ dan } \mathbf{B}^\top\text{]} \\
&= (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \mathbf{X}^\top \underbrace{(\mathbf{V}^{-1}\mathbf{V})}_{\mathbf{I}_N} \mathbf{V}^{-1} \mathbf{X} (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} && \text{[sifat invers: } \mathbf{V}^{-1}\mathbf{V} = \mathbf{I}_N\text{]} \\
&= (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} \underbrace{(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X}) (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}}_{\mathbf{I}_p} && \text{[sifat invers: } \mathbf{M}\mathbf{M}^{-1} = \mathbf{I}_p\text{]} \\
&= (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1} && \text{[sifat matriks identitas]}
\end{aligned}
$$

Sebagai pengecekan silang cepat: pada model hasil *whitening* $\tilde{\mathbf{y}} = \tilde{\mathbf{X}}\boldsymbol{\beta} + \tilde{\boldsymbol{\epsilon}}$, ragam galatnya adalah $\operatorname{Cov}(\tilde{\boldsymbol{\epsilon}}) = 1 \cdot \mathbf{I}_N$ ($\sigma^2 = 1$). Memasukkan $\sigma^2 = 1$ ke rumus OLS klasik $\sigma^2(\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})^{-1}$ langsung memberikan hasil yang persis sama, yaitu $(\tilde{\mathbf{X}}^\top \tilde{\mathbf{X}})^{-1} = (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}$.

Keterangan simbol dan dimensi:
- $\hat{\boldsymbol{\beta}}_{\text{GLS}} \in \mathbb{R}^{p \times 1}$: vektor penduga GLS.
- $\mathbf{V}^{-1} \in \mathbb{R}^{N \times N}$: invers matriks kovarians galat yang memberi bobot lebih kecil pada pengamatan yang saling berkorelasi tinggi.

#### Catatan Pendalaman: Asal-Usul Sifat $\mathbf{V}$ dan Matriks $\mathbf{V}^{-1/2}$

**1. Dari mana asal $\mathbf{V}$ simetris dan definit positif?**

Kedua sifat ini bukan asumsi sembarangan, melainkan konsekuensi langsung dari sifat matriks kovarians $\mathbf{V} = \operatorname{Cov}(\boldsymbol{\epsilon})$:

- **Simetris ($\mathbf{V}^\top = \mathbf{V}$):** elemen baris ke-$j$ kolom ke-$k$ adalah $\operatorname{Cov}(\epsilon_j, \epsilon_k)$. Karena perkalian skalar bersifat komutatif, $\operatorname{Cov}(\epsilon_j, \epsilon_k) = \operatorname{Cov}(\epsilon_k, \epsilon_j)$, sehingga matriksnya selalu simetris.
- **Definit positif ($\mathbf{a}^\top \mathbf{V} \mathbf{a} > 0$ untuk setiap vektor $\mathbf{a} \neq \mathbf{0}$):** ambil sembarang vektor konstanta tak nol $\mathbf{a} \in \mathbb{R}^{N \times 1}$, lalu bentuk kombinasi linear skalar $w = \mathbf{a}^\top \boldsymbol{\epsilon}$. Dengan Sifat 5 (transformasi linear kovarians), ragam dari skalar $w$ adalah:
  $$
  \operatorname{Var}(\mathbf{a}^\top \boldsymbol{\epsilon}) = \mathbf{a}^\top \operatorname{Cov}(\boldsymbol{\epsilon}) \mathbf{a} = \mathbf{a}^\top \mathbf{V} \mathbf{a}
  $$
  Karena ragam dari variabel acak apa pun tidak pernah negatif, pasti berlaku $\mathbf{a}^\top \mathbf{V} \mathbf{a} \ge 0$ (semidefinit positif). Tanda lebih besar ketat ($> 0$, definit positif) berlaku selama tidak ada elemen galat yang merupakan kombinasi linear eksak dari galat lain. Pada LMM nanti, keberadaan galat acak individu $\sigma^2 \mathbf{I}_{n_i}$ dengan $\sigma^2 > 0$ selalu menjamin $\mathbf{V}_i$ definit positif.

**2. Dari mana asal matriks $\mathbf{V}^{-1/2}$ dan ketiga sifatnya?**

Matriks $\mathbf{V}^{-1/2}$ bukan sekadar definisi abstrak, melainkan dijamin ada dan dapat dikonstruksi secara eksplisit melalui **Teorema Dekomposisi Spektral** untuk matriks simetris:

$$
\mathbf{V} = \mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top
$$

Keterangan simbol dan dimensi:
- $\mathbf{Q} \in \mathbb{R}^{N \times N}$: matriks ortogonal (kolom-kolomnya adalah *eigenvector* yang saling tegak lurus berpanjang $1$), memenuhi $\mathbf{Q}^\top \mathbf{Q} = \mathbf{Q}\mathbf{Q}^\top = \mathbf{I}_N$.
- $\boldsymbol{\Lambda} = \operatorname{diag}(\lambda_1, \dots, \lambda_N) \in \mathbb{R}^{N \times N}$: matriks diagonal berisi *eigenvalue* dari $\mathbf{V}$. Karena $\mathbf{V}$ definit positif, seluruh *eigenvalue* bernilai positif ketat ($\lambda_j > 0$), sehingga $1/\sqrt{\lambda_j}$ selalu terdefinisi.

Secara eksplisit, bentuk matriks diagonal $\boldsymbol{\Lambda}^{-1/2}$ untuk ukuran mini $3 \times 3$ adalah:

$$
\boldsymbol{\Lambda}^{-1/2} =
\begin{pmatrix}
\lambda_1^{-1/2} & 0 & 0 \\
0 & \lambda_2^{-1/2} & 0 \\
0 & 0 & \lambda_3^{-1/2}
\end{pmatrix}
$$

Dari sini, matriks $\mathbf{V}^{-1/2}$ dikonstruksi sebagai:

$$
\mathbf{V}^{-1/2} = \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top
$$

Ketiga sifat sebelumnya langsung **terbukti** dari konstruksi ini:

1. **Simetris ($(\mathbf{V}^{-1/2})^\top = \mathbf{V}^{-1/2}$):**
   $$
   \begin{aligned}
   (\mathbf{V}^{-1/2})^\top &= (\mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top)^\top \\
   &= (\mathbf{Q}^\top)^\top (\boldsymbol{\Lambda}^{-1/2})^\top \mathbf{Q}^\top && \text{[Sifat 6: transposisi hasil kali]} \\
   &= \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top && \text{[matriks diagonal selalu simetris]} \\
   &= \mathbf{V}^{-1/2}
   \end{aligned}
   $$
2. **$\mathbf{V}^{-1/2}\mathbf{V}^{-1/2} = \mathbf{V}^{-1}$:**
   $$
   \begin{aligned}
   \mathbf{V}^{-1/2}\mathbf{V}^{-1/2} &= (\mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top)(\mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top) \\
   &= \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}(\mathbf{Q}^\top \mathbf{Q})\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top && \text{[sifat asosiatif perkalian matriks]} \\
   &= \mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{I}_N\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top && \text{[ortogonalitas: } \mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_N\text{]} \\
   &= \mathbf{Q}\boldsymbol{\Lambda}^{-1}\mathbf{Q}^\top && \text{[elemen diagonal: } \lambda_j^{-1/2} \cdot \lambda_j^{-1/2} = \lambda_j^{-1}\text{]} \\
   &= \mathbf{V}^{-1}
   \end{aligned}
   $$
3. **$\mathbf{V}^{-1/2}\mathbf{V}\mathbf{V}^{-1/2} = \mathbf{I}_N$:**
   $$
   \begin{aligned}
   \mathbf{V}^{-1/2}\mathbf{V}\mathbf{V}^{-1/2} &= (\mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top)(\mathbf{Q}\boldsymbol{\Lambda}\mathbf{Q}^\top)(\mathbf{Q}\boldsymbol{\Lambda}^{-1/2}\mathbf{Q}^\top) \\
   &= \mathbf{Q}(\boldsymbol{\Lambda}^{-1/2}\boldsymbol{\Lambda}\boldsymbol{\Lambda}^{-1/2})\mathbf{Q}^\top && \text{[ortogonalitas: } \mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_N\text{]} \\
   &= \mathbf{Q}\mathbf{I}_N\mathbf{Q}^\top && \text{[elemen diagonal: } \lambda_j^{-1/2}\lambda_j\lambda_j^{-1/2} = 1\text{]} \\
   &= \mathbf{Q}\mathbf{Q}^\top = \mathbf{I}_N
   \end{aligned}
   $$

---

### 3. Contoh Numerik Mini (4 Siswa di 2 Sekolah)

Misalkan kita mengestimasi rata-rata skor sains populasi $\beta_0$ (model intersep saja) dari $N = 4$ siswa yang berasal dari **2 sekolah** (Siswa 1 dan 2 dari Sekolah A, Siswa 3 dan 4 dari Sekolah B).

Maka $\mathbf{X} = \begin{pmatrix} 1 \\ 1 \\ 1 \\ 1 \end{pmatrix} \in \mathbb{R}^{4 \times 1}$, sehingga $\mathbf{X}^\top \mathbf{X} = 4$ dan $(\mathbf{X}^\top \mathbf{X})^{-1} = \frac{1}{4}$.

Misalkan ragam skor tiap siswa adalah $\sigma^2 = 100$, kovarians antar dua siswa di sekolah yang sama adalah $c = 50$ (korelasi $\rho = 50/100 = 0.5$), dan kovarians antar siswa dari sekolah berbeda adalah $0$. Matriks kovariansnya adalah:

$$
\mathbf{V} = \begin{pmatrix}
100 & 50 & 0 & 0 \\
50 & 100 & 0 & 0 \\
0 & 0 & 100 & 50 \\
0 & 0 & 50 & 100
\end{pmatrix}
$$

Perbandingan dua hitungan ragam untuk $\hat{\beta}_{0,\text{OLS}} = \bar{y}$:

1. **Ragam versi OLS klasik (menganggap 4 siswa independen):**

$$
\operatorname{Var}_{\text{klasik}}(\hat{\beta}_{0,\text{OLS}}) = \sigma^2 (\mathbf{X}^\top \mathbf{X})^{-1} = 100 \times \frac{1}{4} = 25 \implies \text{SE}_{\text{klasik}} = \sqrt{25} = 5
$$

2. **Ragam sebenarnya dengan struktur blok $\mathbf{V}$:**

Karena $\mathbf{X} = \begin{pmatrix} 1 & 1 & 1 & 1 \end{pmatrix}^\top$, perkalian $\mathbf{X}^\top \mathbf{V} \mathbf{X}$ menjumlahkan seluruh elemen matriks $\mathbf{V}$:

$$
\mathbf{X}^\top \mathbf{V} \mathbf{X} = (100 + 50 + 50 + 100) + (100 + 50 + 50 + 100) = 600
$$

Maka:

$$
\operatorname{Var}_{\text{sebenarnya}}(\hat{\beta}_{0,\text{OLS}}) = \frac{1}{4} \times 600 \times \frac{1}{4} = \frac{600}{16} = 37.5 \implies \text{SE}_{\text{sebenarnya}} = \sqrt{37.5} \approx 6.124
$$

Rumus OLS biasa melaporkan *standard error* sebesar $5$, padahal *standard error* yang benar adalah $6.124$ (terlalu kecil sekitar $18\%$). Rasio ragam $\frac{37.5}{25} = 1.5$ ini adalah cikal bakal *design effect* yang dibahas di Modul 1.

---

### 4. Koneksi ke Skripsi

Pada LMM dan MERF untuk data PISA 2025, setiap sekolah $i$ membentuk satu blok kovarians $\mathbf{V}_i$ di diagonal utama $\mathbf{V}$. Karena $\mathbf{V}$ blok diagonal, invers matriks besar $\mathbf{V}^{-1}$ cukup dihitung per sekolah $\mathbf{V}_i^{-1}$. Matriks $\mathbf{V}_i^{-1}$ ini akan muncul terus pada:
- estimasi *fixed effects* GLS pada HLM (`WeMix`),
- penghitungan BLUP *random effects* $\hat{\mathbf{b}}_i$ pada setiap iterasi EM di `merf.py`,
- fungsi *generalized log-likelihood* (GLL) untuk cek konvergensi MERF.

---

### 5. Latihan Cek Pemahaman (Subtopik 0.1)

1. Pada contoh 4 siswa (2 sekolah) di atas, jika korelasi antar siswa dalam sekolah yang sama naik dari $\rho = 0.5$ menjadi $\rho = 0.9$ (kovarians dalam blok menjadi $c = 90$, ragam tiap siswa tetap $\sigma^2 = 100$), hitung $\mathbf{X}^\top \mathbf{V} \mathbf{X}$ dan $\operatorname{Var}_{\text{sebenarnya}}(\hat{\beta}_{0,\text{OLS}})$. Apakah *standard error* sejatinya makin besar atau makin kecil?
2. Tunjukkan singkat (2 sampai 3 baris) mengapa $\hat{\boldsymbol{\beta}}_{\text{GLS}} = (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{V}^{-1}\mathbf{y}$ juga bersifat tak bias jika $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$, dan sebutkan sifat ekspektasi mana saja yang dipakai.

#### Pembahasan Latihan (Subtopik 0.1)

**Nomor 1:**

Dengan $\sigma^2 = 100$ dan $c = 90$, matriks kovarians blok diagonalnya menjadi:

$$
\mathbf{V} =
\begin{pmatrix}
100 & 90 & 0 & 0 \\
90 & 100 & 0 & 0 \\
0 & 0 & 100 & 90 \\
0 & 0 & 90 & 100
\end{pmatrix}
$$

Jumlah seluruh elemen matriks $\mathbf{V}$ adalah:

$$
\mathbf{X}^\top \mathbf{V} \mathbf{X} = (100 + 90 + 90 + 100) + (100 + 90 + 90 + 100) = 380 + 380 = 760
$$

Maka ragam dan *standard error* sejatinya adalah:

$$
\operatorname{Var}_{\text{sebenarnya}}(\hat{\beta}_{0,\text{OLS}}) = \frac{1}{4} \times 760 \times \frac{1}{4} = \frac{760}{16} = 47.5 \implies \text{SE}_{\text{sebenarnya}} = \sqrt{47.5} \approx 6.892
$$

Nilai ini makin besar dibandingkan ragam klasik $25$ ($\text{SE}_{\text{klasik}} = 5$) maupun kasus $\rho = 0.5$ ($\operatorname{Var} = 37.5$). Semakin tinggi korelasi antar siswa dalam sekolah yang sama, semakin besar informasi yang tumpang tindih, sehingga *standard error* sejatinya semakin besar.

**Nomor 2:**

Substitusikan $\mathbf{y} = \mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}$ ke $\hat{\boldsymbol{\beta}}_{\text{GLS}}$:

$$
\begin{aligned}
\hat{\boldsymbol{\beta}}_{\text{GLS}} &= (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{V}^{-1}(\mathbf{X}\boldsymbol{\beta} + \boldsymbol{\epsilon}) \\
&= \underbrace{(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})}_{\mathbf{I}_p}\boldsymbol{\beta} + (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{V}^{-1}\boldsymbol{\epsilon} && \text{[sifat distributif dan invers]} \\
&= \boldsymbol{\beta} + \mathbf{A}\boldsymbol{\epsilon}
\end{aligned}
$$

dengan $\boldsymbol{\beta} \in \mathbb{R}^{p \times 1}$ adalah **vektor konstanta**, $\mathbf{A} = (\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{V}^{-1} \in \mathbb{R}^{p \times N}$ adalah **matriks konstanta** (dengan syarat $\mathbf{X}$ tetap dan $\mathbf{V}$ diketahui), dan $\boldsymbol{\epsilon} \in \mathbb{R}^{N \times 1}$ adalah satu-satunya vektor acak.

Ambil nilai ekspektasi kedua ruas:

$$
\begin{aligned}
\mathbb{E}[\hat{\boldsymbol{\beta}}_{\text{GLS}}] &= \mathbb{E}[\boldsymbol{\beta} + \mathbf{A}\boldsymbol{\epsilon}] \\
&= \mathbb{E}[\boldsymbol{\beta}] + \mathbb{E}[\mathbf{A}\boldsymbol{\epsilon}] && \text{[Sifat 1: kelinearan ekspektasi]} \\
&= \boldsymbol{\beta} + \mathbf{A}\mathbb{E}[\boldsymbol{\epsilon}] && \text{[Sifat 2: ekspektasi konstanta, Sifat 3: matriks konstanta keluar]} \\
&= \boldsymbol{\beta} + \mathbf{A}\mathbf{0} && \text{[asumsi } \mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}\text{]} \\
&= \boldsymbol{\beta}
\end{aligned}
$$

Jadi $\hat{\boldsymbol{\beta}}_{\text{GLS}}$ terbukti **tak bias** selama $\mathbb{E}[\boldsymbol{\epsilon}] = \mathbf{0}$ dan matriks $\mathbf{V}$ diketahui (`demidenko-2013`, Bab 3 Bagian 3.6.1, PDF hlm. 168).

#### Catatan Tambahan: Kasus Nyata Saat $\mathbf{V}$ Diestimasi dari Sampel (EGLS)

Pada kasus nyata (termasuk data PISA 2025 pada `WeMix` dan `merf.py`), matriks kovarians $\mathbf{V}$ hampir selalu tidak diketahui dan memang diestimasi dari sampel $\mathbf{y}$ (misalnya melalui ML, REML, atau EM). Ketika $\mathbf{V}$ diganti oleh penduganya $\hat{\mathbf{V}}$, estimator yang diperoleh disebut **EGLS** (*estimated GLS*) atau **FGLS** (*feasible GLS*):

$$
\hat{\boldsymbol{\beta}}_{\text{EGLS}} = (\mathbf{X}^\top \hat{\mathbf{V}}^{-1} \mathbf{X})^{-1}\mathbf{X}^\top \hat{\mathbf{V}}^{-1}\mathbf{y}
$$

Alasan syarat "$\mathbf{V}$ diketahui" ditekankan pada bukti Nomor 2 di atas adalah karena **cara pembuktian ketakbiasannya berbeda** (`demidenko-2013`, Bab 3 Bagian 3.6.1, PDF hlm. 168, Lemma 16 dan Theorem 17):

1. **Mengapa Sifat 3 tidak lagi berlaku langsung untuk EGLS?**
   Jika $\hat{\mathbf{V}}$ dihitung dari data $\mathbf{y}$, maka matriks $\hat{\mathbf{A}} = (\mathbf{X}^\top \hat{\mathbf{V}}^{-1} \mathbf{X})^{-1}\mathbf{X}^\top \hat{\mathbf{V}}^{-1}$ bukan lagi matriks konstanta, melainkan ikut bersifat acak (bergantung pada $\boldsymbol{\epsilon}$). Karena itu, $\hat{\mathbf{A}}$ tidak boleh ditarik keluar dari $\mathbb{E}[\hat{\mathbf{A}}\boldsymbol{\epsilon}]$ memakai Sifat 3.

2. **Apakah $\hat{\boldsymbol{\beta}}_{\text{EGLS}}$ menjadi bias?**
   Tidak. Berdasarkan **Lemma 16** dan **Theorem 17** pada `demidenko-2013` (Bab 3 Bagian 3.6.1, PDF hlm. 168 sampai 169), pada LMM dengan galat berdistribusi simetris (seperti normal), $\hat{\boldsymbol{\beta}}_{\text{EGLS}}$ (termasuk $\hat{\boldsymbol{\beta}}_{\text{ML}}$ dan $\hat{\boldsymbol{\beta}}_{\text{REML}}$) **tetap tak bias bahkan pada sampel kecil**. Pembuktiannya memakai sifat fungsi genap dan fungsi ganjil:
   - Misalkan distribusi galat $\boldsymbol{\epsilon}$ simetris di sekitar $\mathbf{0}$, yaitu $f(-\boldsymbol{\epsilon}) = f(\boldsymbol{\epsilon})$ (fungsi genap).
   - Karena $\hat{\mathbf{V}}$ diestimasi dari bentuk kuadratik residual, maka $\hat{\mathbf{V}}(-\boldsymbol{\epsilon}) = \hat{\mathbf{V}}(\boldsymbol{\epsilon})$ (fungsi genap dari $\boldsymbol{\epsilon}$).
   - Akibatnya, vektor galat estimasi $\mathbf{p}(\boldsymbol{\epsilon}) = \hat{\boldsymbol{\beta}}_{\text{EGLS}} - \boldsymbol{\beta} = (\mathbf{X}^\top \hat{\mathbf{V}}^{-1} \mathbf{X})^{-1}\mathbf{X}^\top \hat{\mathbf{V}}^{-1}\boldsymbol{\epsilon}$ merupakan **fungsi ganjil** dari $\boldsymbol{\epsilon}$, karena jika tanda $\boldsymbol{\epsilon}$ dibalik menjadi $-\boldsymbol{\epsilon}$ maka $\mathbf{p}(-\boldsymbol{\epsilon}) = -\mathbf{p}(\boldsymbol{\epsilon})$.
   - Hasil kali fungsi ganjil $\mathbf{p}(\boldsymbol{\epsilon})$ dengan fungsi genap $f(\boldsymbol{\epsilon})$ adalah fungsi ganjil, sehingga integral nilai harapannya selalu tepat nol:
     $$
     \mathbb{E}[\hat{\boldsymbol{\beta}}_{\text{EGLS}} - \boldsymbol{\beta}] = \int \mathbf{p}(\boldsymbol{\epsilon}) f(\boldsymbol{\epsilon}) \, d\boldsymbol{\epsilon} = \mathbf{0} \implies \mathbb{E}[\hat{\boldsymbol{\beta}}_{\text{EGLS}}] = \boldsymbol{\beta}
     $$

3. **Catatan pada sampel kecil:** meskipun $\hat{\boldsymbol{\beta}}_{\text{EGLS}}$ tetap tak bias, ragam sejati dari $\hat{\boldsymbol{\beta}}_{\text{EGLS}}$ pada sampel kecil sedikit lebih besar daripada $(\mathbf{X}^\top \mathbf{V}^{-1} \mathbf{X})^{-1}$ karena adanya ketidakpastian tambahan dari pengestimasian $\hat{\mathbf{V}}$ (`demidenko-2013`, Bab 3 Bagian 3.6.1, PDF hlm. 168, merujuk Kackar & Harville, 1984 dan Kenward & Roger, 1997).
