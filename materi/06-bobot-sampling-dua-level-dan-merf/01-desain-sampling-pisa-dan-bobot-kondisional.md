# Modul 6.1: Desain Sampling PISA dan Bobot Kondisional

## Subtopik 6.1: *Multistage Stratified Cluster Sampling* (PPS), Bobot Sekolah, Bobot Siswa, dan Bobot Kondisional

**Sumber primer utama:** `pfeffermann-1998` (Bagian 1 sampai 2, PDF hlm. 1 sampai 3), `rabe-hesketh-2006` (Bagian 2 sampai 3.1, PDF hlm. 3 sampai 5), dan `mang-2021` (Bagian *Methods: PISA sampling design and weights*, PDF hlm. 4 sampai 5).
**Sumber pendamping operasional:** `nguyen-kelley-2018` (Bagian *Adjusting Weights*, PDF hlm. 2 sampai 3) dan `../Analisis/scie/DECISIONS.md` (Bagian 1 dan 4).

---

### 1. Konteks: Inferensi Survei Kompleks dan Mengapa *Multilevel Models* Berbeda

Pada survei berskala besar seperti *Programme for International Student Assessment* (PISA), sampel tidak ditarik melalui *simple random sampling* (SRS), melainkan melalui desain bertingkat (*multistage sampling*) dengan peluang inklusi yang tidak sama antar-unit. Dalam teori survei, tujuan analisis dibedakan menjadi dua (`rabe-hesketh-2006`, Bagian 2.1 sampai 2.2, PDF hlm. 3 sampai 4):

1. **Inferensi deskriptif (*design-based inference*):** bertujuan mengestimasi besaran populasi terhingga (*finite population*), seperti rata-rata skor sains nasional. Nilai $y_{ij}$ diperlakukan tetap pada populasi terhingga, dan ketidaksamaan peluang inklusi dikoreksi memakai penduga Horvitz-Thompson (HT) dengan bobot kebalikan peluang inklusi (*inverse probability weights*) $w = 1/\pi$ (`rabe-hesketh-2006`, Bagian 2.1, PDF hlm. 3, `mang-2021`, PDF hlm. 7).
2. **Inferensi analitik (*model-based* / pendekatan hibrida):** bertujuan mengestimasi parameter model superpopulasi $\boldsymbol{\theta} = (\boldsymbol{\beta}, \mathbf{D}, \sigma^2)$ dari *linear mixed models* (LMM) atau komponen model pada *mixed-effects random forest* (MERF). Jika peluang inklusi berkaitan dengan variabel respon $y_{ij}$ bahkan setelah mengondisikan pada seluruh variabel penjelas di dalam model, maka mekanisme sampling disebut **informatif** (*informative sampling*). Pada kondisi ini, distribusi sampel berbeda dari distribusi populasi sehingga penduga konvensional tanpa bobot menjadi bias secara asimtotik (`pfeffermann-1998`, Bagian 1 dan 2, PDF hlm. 2 sampai 3, `rabe-hesketh-2006`, Bagian 2.2, PDF hlm. 4).

Untuk regresi satu level, pendekatan *pseudo-maximum likelihood* (PML) cukup mengalikan kontribusi *log-likelihood* tiap amatan dengan satu bobot total $w_{ij} = 1/\pi_{ij}$ karena amatan diasumsikan independen. Namun, `pfeffermann-1998` (Bagian 1, PDF hlm. 2) menegaskan **dua alasan fundamental** mengapa pembobotan pada *multilevel models* bukan sekadar perluasan trivial dari regresi satu level:

1. **Amatan dalam populasi terhingga tidak independen:** karena siswa berkelompok di dalam sekolah, *census log-likelihood* bukan lagi penjumlahan sederhana antar-siswa, melainkan melibatkan struktur klaster dua level sehingga tidak dapat diestimasi secara konsisten hanya dengan memboboti tiap amatan siswa memakai satu bobot tunggal.
2. **Peluang inklusi total tidak memuat informasi yang cukup:** peluang inklusi tanpa syarat $\pi_{ij}$ mencampurkan peluang pemilihan sekolah (tahap 1) dan peluang pemilihan siswa di dalam sekolah (tahap 2). Untuk mengoreksi bias parameter pada model dua level (khususnya komponen ragam $\mathbf{D}$ dan $\sigma^2$), kita wajib memisahkan bobot level-2 (sekolah) dan bobot kondisional level-1 (siswa di dalam sekolah).

> **Padanan Notasi Indeks:** Artikel `pfeffermann-1998` (Bagian 2, PDF hlm. 3) dan `rabe-hesketh-2006` (Bagian 3.1, PDF hlm. 4 sampai 5) memakai indeks $j$ untuk klaster/sekolah (level 2) dan indeks $i$ untuk siswa/unit elementer (level 1). Sementara itu, `mang-2021` (PDF hlm. 4 sampai 5) serta seluruh Modul 1 sampai 4 kita (`demidenko-2013`, `hajjem-2014`) memakai indeks $i$ untuk klaster/sekolah ($i = 1, \dots, m$) dan indeks $j$ untuk siswa di dalam sekolah ($j = 1, \dots, n_i$). Agar konsisten penuh dengan Modul 1 sampai 4, seluruh Modul 6 tetap memakai konvensi **$i$ = sekolah (level 2)** dan **$j$ = siswa dalam sekolah $i$ (level 1)**.

---

### 2. Desain *Two-Stage Stratified Cluster Sampling* (PPS) pada PISA

Menurut `mang-2021` (Bagian *Methods: PISA sampling design and weights*, PDF hlm. 4 sampai 5), populasi target PISA adalah seluruh siswa berusia 15 tahun di tiap negara peserta. Pengambilan sampel dilakukan melalui **desain klaster berstrata dua tahap** (*two-stage stratified cluster sampling*):

1. **Stratifikasi kerangka sampel sekolah:** seluruh sekolah yang memiliki siswa berusia 15 tahun didaftar dalam kerangka sampel nasional lalu dibagi ke dalam strata untuk menekan galat baku. PISA menerapkan dua jenis stratifikasi:
   - **Stratifikasi eksplisit:** membagi kerangka sampel menjadi kelompok sekolah yang terpisah (misalnya wilayah atau provinsi), kemudian sampel ditarik secara independen dari tiap stratum eksplisit (memungkinkan alokasi sampel yang tidak proporsional).
   - **Stratifikasi implisit:** mengurutkan daftar sekolah di dalam tiap stratum eksplisit berdasarkan variabel tertentu (misalnya jenis sekolah atau urbanisasi) sebelum penarikan sistematis agar alokasi sampel mendekati proporsional.
2. **Tahap 1 (pemilihan sekolah dengan PPS):** di dalam tiap stratum eksplisit, sebanyak $m$ sekolah (*primary sampling units*, PSU) dipilih dari $M$ sekolah populasi dengan mekanisme *probability proportional to size* (PPS), dengan ukuran $S_i$ menyatakan jumlah siswa berusia 15 tahun yang memenuhi syarat di sekolah ke-$i$. Sekolah yang lebih besar memiliki peluang terpilih lebih tinggi (`rabe-hesketh-2006`, Bagian 3.1, PDF hlm. 5):
   $$\pi_i^{(2)} = \frac{m \, S_i}{\sum_{h=1}^{M} S_h}, \qquad i = 1, \dots, M$$
   Daftar simbol dan dimensi:
   - $\pi_i^{(2)} \in (0, 1]$: peluang inklusi tahap 1 (level 2) untuk sekolah ke-$i$ (skalar).
   - $m \in \mathbb{N}$: banyaknya sekolah yang dipilih dalam stratum tersebut (skalar).
   - $M \in \mathbb{N}$: banyaknya seluruh sekolah populasi dalam stratum tersebut (skalar).
   - $S_i > 0$: ukuran sekolah ke-$i$, yaitu jumlah siswa usia 15 tahun pada kerangka sampel (skalar).
   - $S = \sum_{h=1}^{M} S_h$: total seluruh siswa usia 15 tahun dalam stratum populasi (skalar).
3. **Tahap 2 (pemilihan siswa di dalam sekolah terpilih):** di dalam tiap sekolah ke-$i$ yang terpilih, sebanyak $n_i$ siswa dipilih secara acak dengan peluang yang sama (*equal probability sampling*). Pada PISA 2025 (*PISA 2025 Technical Report Draft*, Bab 7, PDF hlm. 3 dan 5), ditetapkan target ukuran klaster (*target cluster size*, TCS) baku sebesar $n^{(1)} = 42$ siswa untuk *computer-based assessment* (CBA) dan $35$ siswa untuk *paper-based assessment* (PBA), dengan batas minimum $25$ siswa per sekolah khusus untuk menjamin akurasi estimasi komponen ragam dalam dan antar-sekolah (kecuali jika sekolah memiliki kurang dari target sehingga seluruh siswanya diambil). Peluang inklusi **bersyarat** (*conditional inclusion probability*) siswa ke-$j$ apabila sekolah ke-$i$ sudah terpilih adalah (`rabe-hesketh-2006`, Bagian 3.1, PDF hlm. 5):
   $$\pi_{j|i}^{(1)} = \frac{n_i}{S_i}, \qquad j = 1, \dots, n_i$$
   Daftar simbol dan dimensi:
   - $\pi_{j|i}^{(1)} \in (0, 1]$: peluang inklusi bersyarat tahap 2 (level 1) siswa ke-$j$ di dalam sekolah ke-$i$ (skalar).
   - $n_i \in \mathbb{N}$: banyaknya siswa yang terpilih pada sekolah ke-$i$ (skalar).

---

### 3. Penurunan Hubungan Peluang Inklusi, Paradoks *Self-Weighting*, dan Bobot Kondisional

#### 3.1. Hubungan Peluang Inklusi dan Bobot Dasar Dua Tahap

Misalkan $A_i$ adalah kejadian "sekolah ke-$i$ terpilih pada tahap 1" dan $B_{ij}$ adalah kejadian "siswa ke-$j$ di sekolah ke-$i$ terpilih pada tahap 2". Karena siswa hanya mungkin terpilih apabila sekolahnya terpilih terlebih dahulu, peluang inklusi total (tanpa syarat) $\pi_{ij}$ diturunkan menggunakan hukum perkalian peluang (`pfeffermann-1998`, Bagian 2, PDF hlm. 3, `rabe-hesketh-2006`, Bagian 3.1, PDF hlm. 5):

$$
\begin{aligned}
\pi_{ij} &= P(A_i \cap B_{ij}) \\
         &= P(B_{ij} \mid A_i) \, P(A_i) && \text{\footnotesize[Sifat: hukum perkalian peluang } P(A \cap B) = P(B \mid A)P(A)\text{\footnotesize]} \\
         &= \pi_{j|i}^{(1)} \, \pi_i^{(2)}
\end{aligned}
$$

Bobot dasar (*base weight*) pada tiap tahap didefinisikan sebagai kebalikan peluang inklusinya (`pfeffermann-1998`, Bagian 3, PDF hlm. 5, `rabe-hesketh-2006`, Bagian 4.2, PDF hlm. 7):

$$w_i^{(2)} = \frac{1}{\pi_i^{(2)}}, \qquad w_{j|i}^{(1)} = \frac{1}{\pi_{j|i}^{(1)}}, \qquad w_{ij} = \frac{1}{\pi_{ij}}$$

Dengan menyubstitusikan $\pi_{ij} = \pi_{j|i}^{(1)} \pi_i^{(2)}$ ke definisi $w_{ij}$, diperoleh hubungan perkalian bobot dasar:

$$
\begin{aligned}
w_{ij} &= \frac{1}{\pi_{j|i}^{(1)} \, \pi_i^{(2)}} \\
       &= \frac{1}{\pi_i^{(2)}} \cdot \frac{1}{\pi_{j|i}^{(1)}} && \text{\footnotesize[Sifat: invers perkalian skalar } (ab)^{-1} = a^{-1} b^{-1} \text{ untuk } a, b > 0\text{\footnotesize]} \\
       &= w_i^{(2)} \, w_{j|i}^{(1)}
\end{aligned}
$$

#### 3.2. Paradoks Desain *Self-Weighting* pada PPS

Substitusikan rumus PPS tahap 1 dan penarikan konstan $n_i = n^{(1)}$ tahap 2 ke dalam persamaan $\pi_{ij}$ (`rabe-hesketh-2006`, Bagian 3.1, PDF hlm. 5):

$$
\begin{aligned}
\pi_{ij} &= \pi_{j|i}^{(1)} \, \pi_i^{(2)} \\
         &= \left(\frac{n^{(1)}}{S_i}\right) \left(\frac{m \, S_i}{\sum_{h=1}^{M} S_h}\right) && \text{\footnotesize[Substitusi rumus tahap 1 dan tahap 2]} \\
         &= \frac{m \, n^{(1)}}{\sum_{h=1}^{M} S_h} && \text{\footnotesize[Sifat: pembatalan faktor } S_i > 0 \text{ pada pembilang dan penyebut]}
\end{aligned}
$$

Hasil ini menunjukkan sifat yang sangat penting:

1. Secara **keseluruhan** (satu level), ukuran sekolah $S_i$ saling meniadakan sehingga setiap siswa di stratum tersebut memiliki peluang inklusi total $\pi_{ij}$ dan bobot dasar total $w_{ij}$ yang **identik** (*self-weighting design*).
2. Namun secara **per level** (dua level), sifat *self-weighting* tersebut **hilang sepenuhnya** (`rabe-hesketh-2006`, Bagian 3.1 dan 4.2, PDF hlm. 5 dan 7). Sekolah besar ($S_i$ besar) memiliki bobot sekolah $w_i^{(2)}$ yang **kecil** dan bobot kondisional siswa $w_{j|i}^{(1)}$ yang **besar**. Sebaliknya, sekolah kecil ($S_i$ kecil) memiliki bobot sekolah $w_i^{(2)}$ yang **besar** dan bobot kondisional siswa $w_{j|i}^{(1)}$ yang **kecil**. Oleh karena itu, pada pemodelan multilevel dua level, kita tetap wajib menggunakan bobot terpisah di level 1 dan level 2 meskipun bobot total $w_{ij}$ terlihat seragam.

#### 3.3. Faktor Penyesuaian *Non-Response* dan Pemulihan Bobot Kondisional PISA

Pada data lapangan PISA, tidak semua sekolah dan siswa terpilih berpartisipasi. Oleh karena itu, `mang-2021` (Bagian *Methods: PISA sampling design and weights*, PDF hlm. 4 sampai 5) menuliskan struktur bobot siswa final PISA sebagai hasil kali empat komponen utama (di samping faktor pemangkasan/*trimming* $t_{1i}, t_{2ij}$ yang bernilai $1$ bagi mayoritas unit pada *PISA 2022 Technical Report*, Bab 10 Formula 10.1, PDF hlm. 191):

$$w_{ij}^{\text{final}} = w_i^{\text{base}} \cdot f_{1i} \cdot w_{j|i}^{\text{base}} \cdot f_{2ij}$$

Daftar simbol dan dimensi:
- $w_{ij}^{\text{final}} > 0$: bobot siswa final (tanpa syarat) untuk siswa ke-$j$ di sekolah ke-$i$ (di file PISA 2025 bernama `W_FSTUWT`).
- $w_i^{\text{base}} = 1 / \pi_i^{(2)}$: bobot dasar sekolah ke-$i$.
- $f_{1i} \ge 1$: faktor penyesuaian *non-response* tingkat sekolah ke-$i$.
- $w_{j|i}^{\text{base}} = 1 / \pi_{j|i}^{(1)}$: bobot dasar bersyarat siswa ke-$j$ di dalam sekolah ke-$i$.
- $f_{2ij} \ge 1$: faktor penyesuaian *non-response* tingkat siswa (dibentuk berdasarkan sel penyesuaian stratum, sekolah, tingkat kelas, dan jenis kelamin, `mang-2021`, PDF hlm. 5).

Definisikan bobot sekolah final (yang sudah disesuaikan *non-response* sekolah) sebagai:

$$w_i^{\text{sch}} = w_i^{\text{base}} \cdot f_{1i}$$

File publik PISA menyediakan $w_{ij}^{\text{final}}$ dan $w_i^{\text{sch}}$, bukan $w_{j|i}^{\text{base}} f_{2ij}$ secara terpisah. Untuk memperoleh bobot kondisional siswa level-1 $w_{j|i}^{\text{kond}}$ yang dibutuhkan oleh model multilevel, kita membagi bobot siswa final dengan bobot sekolah final:

$$
\begin{aligned}
w_{j|i}^{\text{kond}} &= \frac{w_{ij}^{\text{final}}}{w_i^{\text{sch}}} \\
                      &= \frac{\left(w_i^{\text{base}} \cdot f_{1i}\right) \cdot \left(w_{j|i}^{\text{base}} \cdot f_{2ij}\right)}{w_i^{\text{base}} \cdot f_{1i}} && \text{\footnotesize[Sifat: asosiatif perkalian skalar]} \\
                      &= w_{j|i}^{\text{base}} \cdot f_{2ij} && \text{\footnotesize[Sifat: pembatalan faktor } w_i^{\text{base}} f_{1i} > 0\text{\footnotesize]}
\end{aligned}
$$

Perhatikan bahwa adanya $f_{2ij}$ membuat $w_{j|i}^{\text{kond}}$ dapat sedikit bervariasi antar-siswa di dalam sekolah yang sama (bergantung pada kelas dan jenis kelamin yang memiliki tingkat *non-response* berbeda).

---

### 4. Representasi Matriks, Vektor Bobot, dan Asal-Usul Sifat Matriks

Untuk menghubungkan bobot survei ke notasi matriks LMM dan MERF (yang akan dipakai pada Subtopik 6.3 dan 6.4), kita susun bobot dua level dalam bentuk vektor dan matriks eksplisit.

Misalkan terdapat $m = 2$ sekolah terpilih, dengan sekolah ke-$1$ memiliki $n_1 = 4$ siswa.

1. **Vektor bobot level-2 (sekolah)** $\mathbf{w}^{(2)} \in \mathbb{R}^{m \times 1}$:
   $$\mathbf{w}^{(2)} = \begin{bmatrix} w_1^{\text{sch}} \\ w_2^{\text{sch}} \end{bmatrix}$$
2. **Vektor bobot final siswa sekolah ke-$1$** $\mathbf{w}_1^{\text{final}} \in \mathbb{R}^{n_1 \times 1}$:
   $$\mathbf{w}_1^{\text{final}} = \begin{bmatrix} w_{11}^{\text{final}} \\ w_{12}^{\text{final}} \\ w_{13}^{\text{final}} \\ w_{14}^{\text{final}} \end{bmatrix}$$
3. **Matriks bobot diagonal level-1 kondisional sekolah ke-$1$** $\mathbf{W}_1^{(1)} = \operatorname{diag}\!\left(w_{1|1}^{\text{kond}}, w_{2|1}^{\text{kond}}, w_{3|1}^{\text{kond}}, w_{4|1}^{\text{kond}}\right) \in \mathbb{R}^{4 \times 4}$:
   $$\mathbf{W}_1^{(1)} = \begin{bmatrix} w_{1|1}^{\text{kond}} & 0 & 0 & 0 \\ 0 & w_{2|1}^{\text{kond}} & 0 & 0 \\ 0 & 0 & w_{3|1}^{\text{kond}} & 0 \\ 0 & 0 & 0 & w_{4|1}^{\text{kond}} \end{bmatrix}$$

**Asal-usul sifat matriks $\mathbf{W}_i^{(1)}$:**

1. **Simetris ($\left(\mathbf{W}_i^{(1)}\right)^\top = \mathbf{W}_i^{(1)}$):** setiap entri luar diagonal bernilai $0$, sehingga menukar baris dan kolom tidak mengubah matriks.
2. **Definit positif ($\mathbf{v}^\top \mathbf{W}_i^{(1)} \mathbf{v} > 0$ untuk setiap $\mathbf{v} \neq \mathbf{0}$):** karena peluang inklusi berada pada selang $(0, 1]$ dan faktor *non-response* $f_{2ij} \ge 1$, setiap entri diagonal memenuhi $w_{j|i}^{\text{kond}} = (1/\pi_{j|i}^{(1)}) f_{2ij} \ge 1 > 0$. Akibatnya, untuk sembarang vektor tak nol $\mathbf{v} = (v_1, \dots, v_{n_i})^\top \in \mathbb{R}^{n_i \times 1}$:
   $$\mathbf{v}^\top \mathbf{W}_i^{(1)} \mathbf{v} = \sum_{j=1}^{n_i} w_{j|i}^{\text{kond}} v_j^2 > 0$$
3. **Keberadaan invers dan akar matriks:** karena seluruh entri diagonal positif penuh, determinannya $\det\!\left(\mathbf{W}_i^{(1)}\right) = \prod_{j=1}^{n_i} w_{j|i}^{\text{kond}} > 0$. Oleh karena itu, invers $\left(\mathbf{W}_i^{(1)}\right)^{-1} = \operatorname{diag}\!\left(1 / w_{j|i}^{\text{kond}}\right)$ dan akar matriks $\left(\mathbf{W}_i^{(1)}\right)^{1/2} = \operatorname{diag}\!\left(\sqrt{w_{j|i}^{\text{kond}}}\right)$ dijamin selalu ada dan terdefinisi dengan baik. Sifat ini sangat penting pada transformasi PWIGLS (`pfeffermann-1998`, Bagian 3, PDF hlm. 5) dan *pseudo-ML* pada Subtopik 6.3.

#### Efek Desain Akibat Keragaman Bobot (*Kish's Design Effect*)

Selain efek desain klaster $\text{DEFF}_{\text{klaster}} = 1 + (\bar{n} - 1)\text{ICC}$ dari Modul 1.2, keragaman bobot antar-siswa juga meningkatkan ragam penduga melalui *Kish's design effect* ($\text{DEFF}_w$):

$$\text{DEFF}_w = \frac{N \sum_{i=1}^{m} \sum_{j=1}^{n_i} \left(w_{ij}^{\text{final}}\right)^2}{\left(\sum_{i=1}^{m} \sum_{j=1}^{n_i} w_{ij}^{\text{final}}\right)^2} = 1 + \text{CV}_w^2$$

Daftar simbol dan dimensi:
- $N = \sum_{i=1}^{m} n_i$: total siswa dalam sampel (skalar).
- $\text{CV}_w = s_w / \bar{w}$: koefisien keragaman bobot final (skalar).

Jika seluruh bobot sama, maka $\text{CV}_w = 0$ sehingga $\text{DEFF}_w = 1$. Semakin timpang bobot antar-siswa, semakin besar $\text{DEFF}_w$, dan efek desain gabungan didekati oleh $\text{DEFF}_{\text{total}} \approx \text{DEFF}_w \times \text{DEFF}_{\text{klaster}}$.

---

### 5. Contoh Numerik Mini Terverifikasi

Misalkan satu stratum populasi memiliki $M = 4$ sekolah dengan jumlah siswa usia 15 tahun berturut-turut $S_1 = 200$, $S_2 = 150$, $S_3 = 100$, dan $S_4 = 50$, sehingga total populasi stratum adalah:

$$S = \sum_{h=1}^{4} S_h = 200 + 150 + 100 + 50 = 500$$

Pada tahap 1, dipilih $m = 2$ sekolah secara PPS, dan misalkan **Sekolah 1** ($S_1 = 200$) serta **Sekolah 4** ($S_4 = 50$) terpilih. Pada tahap 2, dari tiap sekolah terpilih diambil target ukuran klaster konstan $n_1 = n_4 = 4$ siswa (total sampel $N = 8$ siswa).

#### Langkah 1: Hitung peluang inklusi dan bobot dasar (tanpa *non-response*)

1. **Rumus simbolik umum:**
   $$\pi_i^{(2)} = \frac{m \, S_i}{S}, \quad w_i^{\text{base}} = \frac{1}{\pi_i^{(2)}}, \quad \pi_{j|i}^{(1)} = \frac{n_i}{S_i}, \quad w_{j|i}^{\text{base}} = \frac{1}{\pi_{j|i}^{(1)}}, \quad w_{ij}^{\text{base}} = w_i^{\text{base}} \, w_{j|i}^{\text{base}}$$
2. **Pemetaan simbol dan substitusi untuk Sekolah 1 ($m = 2$, $S_1 = 200$, $S = 500$, $n_1 = 4$):**
   $$
   \begin{aligned}
   \pi_1^{(2)} &= \frac{2 \times 200}{500} = 0,80 \implies w_1^{\text{base}} = \frac{1}{0,80} = 1,25 \\
   \pi_{j|1}^{(1)} &= \frac{4}{200} = 0,02 \implies w_{j|1}^{\text{base}} = \frac{1}{0,02} = 50,00 \\
   \pi_{1j} &= 0,02 \times 0,80 = 0,016 \implies w_{1j}^{\text{base}} = 1,25 \times 50,00 = 62,50
   \end{aligned}
   $$
3. **Pemetaan simbol dan substitusi untuk Sekolah 4 ($m = 2$, $S_4 = 50$, $S = 500$, $n_4 = 4$):**
   $$
   \begin{aligned}
   \pi_4^{(2)} &= \frac{2 \times 50}{500} = 0,20 \implies w_4^{\text{base}} = \frac{1}{0,20} = 5,00 \\
   \pi_{j|4}^{(1)} &= \frac{4}{50} = 0,08 \implies w_{j|4}^{\text{base}} = \frac{1}{0,08} = 12,50 \\
   \pi_{4j} &= 0,08 \times 0,20 = 0,016 \implies w_{4j}^{\text{base}} = 5,00 \times 12,50 = 62,50
   \end{aligned}
   $$

**Verifikasi dua sifat penting:**
- Total penduga Horvitz-Thompson jumlah siswa populasi: $\hat{S} = \sum_{i \in \{1, 4\}} \sum_{j=1}^{4} w_{ij}^{\text{base}} = (4 \times 62,50) + (4 \times 62,50) = 500,00 = S$.
- **Paradoks *self-weighting* terlihat eksplisit:** bobot dasar total $w_{1j}^{\text{base}} = w_{4j}^{\text{base}} = 62,50$ sama persis di kedua sekolah, tetapi bobot sekolah berbeda $4$ kali lipat ($1,25$ vs $5,00$) dan bobot kondisional siswa berbeda $4$ kali lipat ke arah berlawanan ($50,00$ vs $12,50$).

#### Langkah 2: Masukkan faktor *non-response* dan pulihkan bobot kondisional

Misalkan faktor *non-response* sekolah adalah $f_{1,1} = 1,00$ (Sekolah 1) dan $f_{1,4} = 1,10$ (Sekolah 4). Faktor *non-response* siswa untuk 4 siswa di Sekolah 1 adalah $(1,00, 1,00, 1,25, 1,25)$ dan untuk 4 siswa di Sekolah 4 adalah $(1,00, 1,00, 1,00, 1,20)$.

1. **Bobot sekolah final ($w_i^{\text{sch}} = w_i^{\text{base}} \cdot f_{1i}$):**
   - Sekolah 1: $w_1^{\text{sch}} = 1,25 \times 1,00 = 1,25$.
   - Sekolah 4: $w_4^{\text{sch}} = 5,00 \times 1,10 = 5,50$.
   - Vektor bobot level-2: $\mathbf{w}^{(2)} = \begin{bmatrix} 1,25 \\ 5,50 \end{bmatrix}$.
2. **Bobot siswa final ($w_{ij}^{\text{final}} = w_i^{\text{sch}} \cdot w_{j|i}^{\text{base}} \cdot f_{2ij}$):**
   - Sekolah 1:
     - $j = 1, 2$: $w_{1j}^{\text{final}} = 1,25 \times 50,00 \times 1,00 = 62,50$.
     - $j = 3, 4$: $w_{1j}^{\text{final}} = 1,25 \times 50,00 \times 1,25 = 78,125$.
   - Sekolah 4:
     - $j = 1, 2, 3$: $w_{4j}^{\text{final}} = 5,50 \times 12,50 \times 1,00 = 68,75$.
     - $j = 4$: $w_{44}^{\text{final}} = 5,50 \times 12,50 \times 1,20 = 82,50$.
3. **Pemulihan bobot kondisional ($w_{j|i}^{\text{kond}} = w_{ij}^{\text{final}} / w_i^{\text{sch}}$):**
   - Sekolah 1: $62,50 / 1,25 = 50,00$ (untuk $j = 1, 2$) dan $78,125 / 1,25 = 62,50$ (untuk $j = 3, 4$).
   - Sekolah 4: $68,75 / 5,50 = 12,50$ (untuk $j = 1, 2, 3$) dan $82,50 / 5,50 = 15,00$ (untuk $j = 4$).

Matriks bobot kondisional eksplisit untuk Sekolah 1 dan Sekolah 4 adalah:

$$
\mathbf{W}_1^{(1)} = \begin{bmatrix} 50,00 & 0 & 0 & 0 \\ 0 & 50,00 & 0 & 0 \\ 0 & 0 & 62,50 & 0 \\ 0 & 0 & 0 & 62,50 \end{bmatrix}, \qquad
\mathbf{W}_4^{(1)} = \begin{bmatrix} 12,50 & 0 & 0 & 0 \\ 0 & 12,50 & 0 & 0 \\ 0 & 0 & 12,50 & 0 \\ 0 & 0 & 0 & 15,00 \end{bmatrix}
$$

4. **Verifikasi $\text{DEFF}_w$ (Kish) atas $N = 8$ bobot final:**
   - Rumus simbolik: $\text{DEFF}_w = \frac{N \sum w_{ij}^2}{\left(\sum w_{ij}\right)^2}$.
   - Pemetaan dan substitusi:
     - $\sum w_{ij}^{\text{final}} = 62,50 + 62,50 + 78,125 + 78,125 + 68,75 + 68,75 + 68,75 + 82,50 = 570,00$.
     - $\sum \left(w_{ij}^{\text{final}}\right)^2 = 2(62,50)^2 + 2(78,125)^2 + 3(68,75)^2 + (82,50)^2 = 41.005,46875$.
     - $\text{DEFF}_w = \frac{8 \times 41.005,46875}{570,00^2} = \frac{328.043,75}{324.900,00} \approx 1,0097$.

---

### 6. Koneksi Langsung ke Skripsi PISA 2025

1. **Nama variabel bobot aktual PISA 2025 (`../Analisis/scie/DECISIONS.md`, Bagian 2 dan 4):**
   - Bobot siswa final ($w_{ij}^{\text{final}}$) adalah **`W_FSTUWT`** (berlaku seragam untuk seluruh domain kognitif, termasuk sains).
   - Bobot sekolah final ($w_i^{\text{sch}}$) adalah **`W_NRASCHBWT`** (variabel `W_SCHGRNRABWT` tidak tersedia pada berkas PISA 2025).
2. **Konvensi `WeMix::mix()` di R (`../Analisis/scie/DECISIONS.md`, Bagian 4):**
   - Saat memanggil `WeMix::mix(..., weights = c("W_FSTUWT", "W_NRASCHBWT"), cWeights = FALSE)`, argumen `cWeights = FALSE` memberi tahu paket bahwa bobot yang dimasukkan adalah bobot **penuh** per level, bukan bobot kondisional. Secara internal (`getWgts0`, `getWgtsC`), `WeMix` otomatis menghitung bobot kondisional $w_{j|i}^{\text{kond}} = \text{W\_FSTUWT} / \text{W\_NRASCHBWT}$ **tanpa penskalaan per klaster**.
   - Sebaliknya, pada `EdSurvey` (`nguyen-kelley-2018`, PDF hlm. 2), baku untuk PISA adalah menerapkan penskalaan *Method A* (*Cluster*) pada bobot level-1 dan tanpa penskalaan pada level-2. Perbedaan apakah bobot kondisional perlu diskalakan ke $n_i$ (atau ukuran klaster efektif) inilah yang akan kita bedah tuntas pada **Subtopik 6.2**.
3. **Pelaporan $\text{DEFF}_w$ pada Tahap 1:**
   - Pada Tahap 1 analisis cabang sains (`../Analisis/scie/DECISIONS.md`, Bagian 1), $\text{DEFF}_w$ (Kish) dihitung dari `W_FSTUWT` dan disandingkan dengan $\text{DEFF}_{\text{klaster}}$ untuk memperlihatkan dekomposisi efek desain gabungan $\text{DEFF}_{\text{total}} \approx \text{DEFF}_w \times \text{DEFF}_{\text{klaster}}$.

---

### Latihan Cek Pemahaman

1. **Konseptual (*Self-Weighting*):** Misalkan pada suatu survei pendidikan dua tahap dengan PPS sekolah dan $n_i = 25$ siswa per sekolah, tidak ada *non-response* sama sekali sehingga bobot siswa final $w_{ij}^{\text{final}} = 40$ identik untuk seluruh siswa dalam sampel. Seorang rekan berpendapat: *"Karena $w_{ij}^{\text{final}}$ sama untuk semua siswa, berarti model LMM dua level tidak perlu memakai bobot sama sekali."* Berdasarkan penurunan di Bagian 3.2 dan argumen `pfeffermann-1998` serta `rabe-hesketh-2006`, apakah pendapat itu benar atau salah? Jelaskan alasannya secara singkat.
2. **Hitung Mini:** Pada sebuah sekolah terpilih di PISA 2025, tercatat `W_NRASCHBWT` $= 4,00$. Untuk seorang siswa di sekolah tersebut, tercatat `W_FSTUWT` $= 120,00$ dan faktor *non-response* siswa $f_{2ij} = 1,20$.
   - (a) Berapakah bobot kondisional siswa $w_{j|i}^{\text{kond}}$ yang dihitung secara internal oleh `WeMix` (`cWeights = FALSE`)?
   - (b) Berapakah bobot dasar bersyarat $w_{j|i}^{\text{base}}$ siswa tersebut sebelum penyesuaian *non-response* siswa, dan jika $n_i = 20$ siswa dipilih dari sekolah itu, berapakah dugaan ukuran sekolah $S_i$?

---

#### Pembahasan Latihan (Subtopik 6.1)

1. **Pendapat tersebut salah.** Meskipun bobot total siswa $w_{ij}^{\text{final}} = 40$ seragam untuk seluruh siswa (desain *self-weighting*), pada *multilevel models* dua level peluang inklusi total $\pi_{ij}$ tidak memuat informasi yang cukup untuk mengoreksi bias estimasi komponen ragam (`pfeffermann-1998`, Bagian 1, PDF hlm. 2). Sifat *self-weighting* hilang pada pemodelan dua level (`rabe-hesketh-2006`, Bagian 3.1 dan 4.2, PDF hlm. 5 dan 7) karena bobot tahap 1 (sekolah, $w_i^{(2)}$) dan bobot bersyarat tahap 2 (siswa dalam sekolah, $w_{j|i}^{(1)}$) tetap sangat timpang antara sekolah besar dan sekolah kecil. Keduanya harus dimasukkan secara terpisah ke level masing-masing.
2. **Perhitungan mini:**
   - **(a) Bobot kondisional siswa ($w_{j|i}^{\text{kond}}$):**
     - Rumus simbolik: $w_{j|i}^{\text{kond}} = \dfrac{w_{ij}^{\text{final}}}{w_i^{\text{sch}}}$.
     - Pemetaan simbol: $w_{ij}^{\text{final}} = \text{W\_FSTUWT} = 120,00$ dan $w_i^{\text{sch}} = \text{W\_NRASCHBWT} = 4,00$.
     - Substitusi:
       $$w_{j|i}^{\text{kond}} = \frac{120,00}{4,00} = 30,00$$
   - **(b) Bobot dasar bersyarat ($w_{j|i}^{\text{base}}$) dan dugaan ukuran sekolah ($S_i$):**
     - Dari definisi $w_{j|i}^{\text{kond}} = w_{j|i}^{\text{base}} \cdot f_{2ij}$ dengan $w_{j|i}^{\text{kond}} = 30,00$ dan $f_{2ij} = 1,20$:
       $$w_{j|i}^{\text{base}} = \frac{w_{j|i}^{\text{kond}}}{f_{2ij}} = \frac{30,00}{1,20} = 25,00$$
     - Dari peluang inklusi bersyarat tahap 2 $\pi_{j|i}^{(1)} = \dfrac{n_i}{S_i}$, diperoleh $w_{j|i}^{\text{base}} = \dfrac{1}{\pi_{j|i}^{(1)}} = \dfrac{S_i}{n_i}$, sehingga rumus ukuran sekolah adalah $S_i = n_i \cdot w_{j|i}^{\text{base}}$. Dengan $n_i = 20$ dan $w_{j|i}^{\text{base}} = 25,00$:
       $$S_i = 20 \times 25,00 = 500 \text{ siswa}$$
     - Perhatikan bahwa $w_i^{\text{sch}} = 4,00$ adalah bobot level sekolah (sekolah tersebut mewakili $4$ sekolah serupa di populasi), bukan pengali untuk mencari jumlah siswa di dalam sekolah.

<div style="page-break-before: always;"></div>

#### Catatan Tambahan Hasil Diskusi (Subtopik 6.1)

1. **Mengapa `W_FSTUWT` pada data PISA asli tidak seragam:** Sifat *self-weighting* pada Bagian 3.2 merupakan kasus ideal PPS di dalam satu stratum tanpa *non-response*. Pada data PISA aktual (termasuk PISA 2025 Indonesia dengan rentang `W_FSTUWT` dari `6,9` sampai `2.359`), `W_FSTUWT` bervariasi lebar karena empat hal (`mang-2021`, PDF hlm. 4 sampai 5): (a) alokasi sampel tidak proporsional antar-stratum eksplisit, (b) sekolah kecil dengan $S_i < n^{(1)}$ yang seluruh siswanya diambil sehingga $\pi_{j|i}^{(1)} = 1$, (c) penyesuaian *non-response* sekolah ($f_{1i}$) dan siswa ($f_{2ij}$), serta (d) faktor koreksi perubahan ukuran sekolah antara kerangka sampel dan hari pengumpulan data.
2. **Mekanisme faktor penyesuaian *non-response* (*weighting class adjustment*):** Pada PISA, sel penyesuaian dibentuk berdasarkan stratum, sekolah, tingkat kelas, dan jenis kelamin (`mang-2021`, PDF hlm. 5). Jika dalam satu sel terpilih $n_{c,\text{terpilih}}$ siswa tetapi hanya $n_{c,\text{respon}}$ yang hadir, maka pengali $f_{2ij} = n_{c,\text{terpilih}} / n_{c,\text{respon}} \ge 1$ memindahkan beban representasi siswa yang absen ke responden satu selnya agar total representasi populasi tetap utuh. Prinsip yang sama berlaku pada $f_{1i} \ge 1$ di level sekolah.
3. **Konvensi argumen `cWeights` pada `WeMix::mix()`:** Argumen `cWeights` (*conditional weights*) menyatakan apakah input bobot level-1 yang diberikan pengguna **sudah** berbentuk bobot kondisional atau belum (`../Analisis/scie/DECISIONS.md`, Bagian 4). Dengan `cWeights = FALSE`, pengguna memasukkan bobot penuh `W_FSTUWT` dan `W_NRASCHBWT`, lalu `WeMix` otomatis menghitung $w_{j|i}^{\text{kond}} = \text{W\_FSTUWT} / \text{W\_NRASCHBWT}$. Sebaliknya, `cWeights = TRUE` dipakai apabila pengguna sudah menghitung (atau menskalakan) sendiri bobot kondisional level-1 di luar fungsi.

