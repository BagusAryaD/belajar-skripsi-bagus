# Modul 5.2: Bias Satu PV, Rata-rata PV, dan EAP

## Subtopik 5.2: Mengapa Memakai Satu PV, Rata-rata 10 PV, atau EAP Salah untuk Inferensi Populasi

**Sumber primer utama:** `von-davier-2009` (file lokal: `IERI_Monograph_Volume_02_Chapter_01.pdf`, PDF hlm. 17 sampai 24, tercetak hlm. 25 sampai 32) dan `oecd-2024-pisa2022-tr` (Bab 11, PDF hlm. 225 sampai 228, tercetak hlm. 223 sampai 226).
**Sumber pendamping:** `huang-2024-pv` (PDF hlm. 4 sampai 5) dan `rubin-1987` (file lokal: `Donald B. Rubin_1987.pdf`, Bab 3 Bagian 3.1, PDF hlm. 102 sampai 103).

---

### 1. Tiga Kekeliruan Umum Saat Menganalisis *Plausible Values*

Dalam praktik analisis data PISA, peneliti sering tergoda menyederhanakan sepuluh kolom *plausible values* (PV) menjadi satu kolom skor respon agar dapat langsung dimasukkan ke perangkat lunak regresi, *linear mixed models* (LMM), atau *machine learning*. Menurut `huang-2024-pv` (PDF hlm. 5), `oecd-2024-pisa2022-tr` (Bab 11, PDF hlm. 227 sampai 228), dan `von-davier-2009` (PDF hlm. 21 sampai 24), terdapat **tiga kekeliruan utama** yang masing-masing menimbulkan bias sistematis:

1. **Menggunakan satu PV saja** (misalnya hanya `PV1SCIE`): nilai rata-rata dan estimasi titik secara harapan memang masih tidak bias pada sampel besar, namun **ketidakpastian pengukuran antar-PV** ($B_m$) diabaikan seluruhnya sehingga galat baku (*standard error*) dilaporkan terlalu rendah.
2. **Merata-ratakan sepuluh PV per siswa terlebih dahulu** ($\overline{\text{PV}}_v = \frac{1}{M}\sum_{l=1}^{M} \text{PV}_{v}^{(l)}$, disebut metode `PV-W` oleh `von-davier-2009`, PDF hlm. 22): rata-rata antar-tarikan menghilangkan ragam posterior dalam diri siswa. Hasilnya menyerupai skor *expected a posteriori* (EAP), yaitu ragam distribusi kemampuan populasi menyusut secara keliru, ekor distribusi terpotong (persentase siswa di atas atau di bawah ambang kemahiran menjadi bias), dan galat baku model lanjutan menjadi terlalu rendah.
3. **Menggunakan penduga skor titik individu** seperti *weighted maximum likelihood* (WML) atau EAP untuk analisis populasi (`von-davier-2009`, PDF hlm. 22 sampai 23):
   - **EAP** menyusutkan ragam populasi (dan bila dibentuk tanpa informasi subkelompok `ESCS`, rata-rata subkelompok ikut bias ke arah rata-rata keseluruhan).
   - **WML** justru **melebih-lebihkan ragam populasi** karena setiap dugaan titik individu $\hat{\theta}_v^{\text{WML}} = \theta_v + e_v$ masih memuat ragam galat pengukuran tambahan $\operatorname{Var}(e_v)$.

---

### 2. Bukti Matematis Melalui Hukum Ragam Total (*Law of Total Variance*)

Untuk membuktikan secara formal mengapa skor rata-rata posterior (EAP maupun pendekatan $\overline{\text{PV}}_v$) selalu menghasilkan ragam yang lebih kecil daripada ragam kemampuan laten $\theta_v$, kita menggunakan **hukum ragam total**. Misalkan data lengkap pengamatan siswa terdiri atas $\mathbf{z}_v = (\mathbf{x}_v, \mathbf{y}_v)$ (respon butir dan kovariat latar belakang).

Definisikan skor EAP siswa ke-$v$ sebagai rataan posterior:
$$\hat{\theta}_v^{\text{EAP}} = \mathbb{E}[\theta_v \mid \mathbf{z}_v]$$

Terapkan hukum ragam total pada variabel acak laten $\theta_v$:

$$\begin{aligned}
\operatorname{Var}(\theta_v) &= \operatorname{Var}\!\left(\mathbb{E}[\theta_v \mid \mathbf{z}_v]\right) + \mathbb{E}\!\left[\operatorname{Var}(\theta_v \mid \mathbf{z}_v)\right] \\
&\quad \text{[sifat: hukum ragam total, } \operatorname{Var}(A) = \operatorname{Var}(\mathbb{E}[A \mid B]) + \mathbb{E}[\operatorname{Var}(A \mid B)]\text{]} \\
&= \operatorname{Var}\!\left(\hat{\theta}_v^{\text{EAP}}\right) + \mathbb{E}\!\left[\operatorname{Var}(\theta_v \mid \mathbf{z}_v)\right]
\end{aligned}$$

Karena ragam bersyarat $\operatorname{Var}(\theta_v \mid \mathbf{z}_v) > 0$ untuk setiap siswa yang hanya mengerjakan sejumlah berhingga butir soal, diperoleh ketaksamaan ketat:

$$\operatorname{Var}\!\left(\hat{\theta}_v^{\text{EAP}}\right) = \operatorname{Var}(\theta_v) - \mathbb{E}\!\left[\operatorname{Var}(\theta_v \mid \mathbf{z}_v)\right] < \operatorname{Var}(\theta_v)$$

**Konsekuensi untuk metode `PV-W` (rata-rata $M$ PV per siswa):** setiap tarikan $\theta_v^{(l)}$ ditarik secara acak dari distribusi posterior $p(\theta_v \mid \mathbf{z}_v)$, sehingga secara rata-rata pada $M$ besar:

$$\overline{\text{PV}}_v = \frac{1}{M} \sum_{l=1}^{M} \theta_v^{(l)} \xrightarrow{p} \mathbb{E}[\theta_v \mid \mathbf{z}_v] = \hat{\theta}_v^{\text{EAP}}$$

Dengan demikian, menghitung ragam dari rata-rata PV (`PV-W`) memiliki batas bawah bias yang persis sama dengan EAP, yaitu kehilangan porsi ragam pengukuran $\frac{M-1}{M}\mathbb{E}[\operatorname{Var}(\theta_v \mid \mathbf{z}_v)]$. Sebaliknya, pada metode yang benar (`PV-R`, yaitu menghitung statistik $\hat{t}(\boldsymbol{\theta}^{(l)}, \mathbf{y})$ pada tiap set PV ke-$l$ terlebih dahulu lalu merata-ratakannya), untuk statistik rata-rata dan ragam berlaku (`oecd-2024-pisa2022-tr`, Bab 11, `Formula 11.10`, PDF hlm. 227):

$$t^*(\mathbf{X}, \mathbf{Y}) = \mathbb{E}\!\left[t(\boldsymbol{\theta}, \mathbf{Y}) \mid \mathbf{X}, \mathbf{Y}\right] = \int t(\boldsymbol{\theta}, \mathbf{Y}) \, p(\boldsymbol{\theta} \mid \mathbf{X}, \mathbf{Y}) \, d\boldsymbol{\theta} \approx \frac{1}{M} \sum_{l=1}^{M} t\!\left(\boldsymbol{\theta}^{(l)}, \mathbf{Y}\right)$$

Daftar simbol:
- $t(\boldsymbol{\theta}, \mathbf{Y})$: statistik populasi target (misalnya rata-rata, ragam, proporsi di atas ambang kemahiran, atau koefisien regresi) jika kemampuan laten $\boldsymbol{\theta}$ benar-benar teramati.
- $p(\boldsymbol{\theta} \mid \mathbf{X}, \mathbf{Y})$: distribusi posterior kemampuan laten seluruh siswa.
- $\boldsymbol{\theta}^{(l)} \in \mathbb{R}^{N \times 1}$: vektor *plausible values* ke-$l$ untuk seluruh $N$ siswa.

Persamaan inilah yang membuktikan mengapa **urutan operasi tidak boleh dibalik**: untuk setiap fungsi nonlinear $t(\cdot)$ (ragam, kuantil, proporsi ambang, koefisien regresi, maupun galat baku), berlaku ketaksamaan $\mathbb{E}[t(\boldsymbol{\theta}) \mid \mathbf{X}, \mathbf{Y}] \neq t(\mathbb{E}[\boldsymbol{\theta} \mid \mathbf{X}, \mathbf{Y}])$. Khusus untuk rata-rata sampel yang bersifat linear, kebetulan berlaku $\frac{1}{M}\sum_{l}\bar{\theta}^{(l)} = \frac{1}{N}\sum_{v}\overline{\text{PV}}_v$, namun hal tersebut **tidak berlaku** untuk ragam, proporsi ambang, maupun galat baku (`von-davier-2009`, PDF hlm. 22 dan 24).

**Bukti kebalikan untuk skor WML ($\hat{\theta}_v^{\text{WML}}$):** anggap galat pengukuran individu $e_v = \hat{\theta}_v^{\text{WML}} - \theta_v$ tidak berkorelasi dengan kemampuan sejati $\theta_v$. Maka:

$$\begin{aligned}
\operatorname{Var}\!\left(\hat{\theta}_v^{\text{WML}}\right) &= \operatorname{Var}(\theta_v + e_v) \\
&= \operatorname{Var}(\theta_v) + \operatorname{Var}(e_v) > \operatorname{Var}(\theta_v) \\
&\quad \text{[sifat: ragam penjumlahan dua variabel tak berkorelasi, } \operatorname{Var}(A + B) = \operatorname{Var}(A) + \operatorname{Var}(B)\text{]}
\end{aligned}$$

Jadi ketiga pendekatan skor tunggal gagal menangkap ragam populasi dengan arah bias yang berlawanan: EAP dan `PV-W` terlalu kecil, sedangkan WML terlalu besar.

---

### 3. Bukti Simulasi Terverifikasi dari Sumber Hulu (`von-davier-2009`)

Pada studi simulasi dalam `von-davier-2009` (PDF hlm. 22 sampai 23, tercetak hlm. 30 sampai 31, `Table 13` dan `Table 15`), dibandingkan enam cara estimasi pada panjang tes $24$, $16$, dan $8$ butir: nilai sejati (`Truth`), `EAP` (prior tunggal), `EAP-(MG)` (prior multi-kelompok), `WML`, `PV-W` (rata-rata 5 PV per siswa), dan `PV-R` (5 PV dianalisis terpisah lalu digabung).

#### 3.1. Rata-rata dan Simpangan Baku Keseluruhan (`von-davier-2009`, `Table 13`, PDF hlm. 22)

| Jumlah butir | Metode | Rata-rata (Target `-0,01`) | Simpangan baku (Target `0,99`) | Pola bias simpangan baku |
| :---: | :--- | :---: | :---: | :--- |
| 24 | `EAP` | `0,01` | `0,96` | terlalu rendah |
| 24 | `EAP-(MG)` | `0,01` | `0,95` | terlalu rendah |
| 24 | `WML` | `0,01` | `1,05` | terlalu tinggi |
| 24 | `PV-W` (rata-rata PV) | `0,01` | `0,95` | terlalu rendah |
| 24 | **`PV-R` (pooling benar)** | **`0,01`** | **`0,99`** | **tepat** |
| 8 | `EAP` | `0,00` | `0,87` | terlalu rendah tajam (`-0,12`) |
| 8 | `EAP-(MG)` | `0,01` | `0,87` | terlalu rendah tajam (`-0,12`) |
| 8 | `WML` | `0,00` | `1,02` | terlalu tinggi |
| 8 | `PV-W` (rata-rata PV) | `0,00` | `0,88` | terlalu rendah tajam (`-0,11`) |
| 8 | **`PV-R` (pooling benar)** | **`0,00`** | **`0,97`** | **paling dekat ke target** |

#### 3.2. Rata-rata dan Simpangan Baku Subkelompok SES Tinggi (`H`) dan Rendah (`L`) pada Tes 8 Butir (`von-davier-2009`, `Table 15`, PDF hlm. 23)

| Subkelompok SES | Metode | Rata-rata | Simpangan baku | Catatan utama |
| :---: | :--- | :---: | :---: | :--- |
| `H` | `Truth` | `0,69` | `0,72` | acuan sejati |
| `H` | `EAP` | `0,56` | `0,66` | rata-rata menyusut ke `0` dan SD turun |
| `H` | `EAP-(MG)` | `0,69` | `0,53` | rata-rata tepat, tetapi SD anjlok |
| `H` | `WML` | `0,64` | `0,80` | rata-rata bias dan SD terlalu tinggi |
| `H` | `PV-W` (rata-rata PV) | `0,68` | `0,56` | rata-rata dekat, tetapi SD anjlok |
| `H` | **`PV-R` (pooling benar)** | **`0,68`** | **`0,69`** | **rata-rata dan SD konsisten** |
| `L` | `Truth` | `-0,71` | `0,70` | acuan sejati |
| `L` | `EAP` | `-0,55` | `0,67` | rata-rata menyusut ke `0` dan SD turun |
| `L` | `EAP-(MG)` | `-0,68` | `0,54` | rata-rata dekat, tetapi SD anjlok |
| `L` | `WML` | `-0,63` | `0,80` | rata-rata bias dan SD terlalu tinggi |
| `L` | `PV-W` (rata-rata PV) | `-0,67` | `0,57` | rata-rata dekat, tetapi SD anjlok |
| `L` | **`PV-R` (pooling benar)** | **`-0,67`** | **`0,69`** | **rata-rata dan SD konsisten** |

*Temuan penting:* semakin sedikit butir yang dikerjakan tiap siswa (kondisi nyata desain matriks renggang PISA), semakin parah penyusutan ragam pada `EAP`, `EAP-(MG)`, dan `PV-W`. Hanya prosedur **`PV-R`** yang memulihkan rata-rata **dan** simpangan baku subkelompok secara konsisten (`von-davier-2009`, PDF hlm. 23).

---

### 4. Contoh Numerik Mini: Matriks $4 \times 4$ `PV-W` vs `PV-R` (Terverifikasi `latihan/verify_modul5.py`)

Misalkan terdapat $N = 4$ siswa dengan skor `ESCS` yaitu $\mathbf{x}_{\text{ESCS}} = (-1{,}0, \, -0{,}5, \, 0{,}5, \, 1{,}0)^\top$ dan $M = 4$ *plausible values* pada skala PISA. Bentuk eksplisit matriks PV berukuran $4 \times 4$ (baris = siswa, kolom = tarikan PV):

$$\mathbf{PV} = \begin{bmatrix} 360 & 480 & 360 & 480 \\ 420 & 540 & 540 & 420 \\ 460 & 580 & 460 & 580 \\ 520 & 640 & 640 & 520 \end{bmatrix} \in \mathbb{R}^{4 \times 4}$$

Setiap siswa dirancang memiliki simpangan $\pm 60$ poin di sekitar rata-rata posteriornya.

**Langkah 1: bandingkan rata-rata keseluruhan**

Rumus simbolik:
$$\overline{\text{PV}}_v = \frac{1}{M}\sum_{l=1}^{M} \text{PV}_{vl}, \qquad \bar{y}_{\text{PV-W}} = \frac{1}{N}\sum_{v=1}^{N} \overline{\text{PV}}_v, \qquad \bar{y}_{\text{PV-R}} = \frac{1}{M}\sum_{l=1}^{M} \bar{y}^{(l)}$$

Pemetaan dan substitusi angka:
- Rata-rata per siswa (`PV-W`): $\overline{\text{PV}}_1 = (360+480+360+480)/4 = 420$, $\overline{\text{PV}}_2 = 480$, $\overline{\text{PV}}_3 = 520$, $\overline{\text{PV}}_4 = 580$.
- $\bar{y}_{\text{PV-W}} = (420 + 480 + 520 + 580) / 4 = 500{,}00$.
- Rata-rata per kolom PV: $\bar{y}^{(1)} = 440{,}00$, $\bar{y}^{(2)} = 560{,}00$, $\bar{y}^{(3)} = 500{,}00$, $\bar{y}^{(4)} = 500{,}00$.
- $\bar{y}_{\text{PV-R}} = (440 + 560 + 500 + 500) / 4 = 500{,}00$.

Terbukti untuk statistik linear rata-rata, `PV-W` dan `PV-R` selalu bernilai identik ($500{,}00$).

**Langkah 2: bandingkan ragam populasi (sampel dengan pembagi $N - 1$)**

Rumus simbolik:
$$s^2_{\text{PV-W}} = \frac{1}{N - 1}\sum_{v=1}^{N} \left(\overline{\text{PV}}_v - \bar{y}_{\text{PV-W}}\right)^2, \qquad s^2_{\text{PV-R}} = \frac{1}{M}\sum_{l=1}^{M} \left[\frac{1}{N - 1}\sum_{v=1}^{N} \left(\text{PV}_{vl} - \bar{y}^{(l)}\right)^2\right]$$

Substitusi angka untuk `PV-W` ($N = 4$, $\bar{y}_{\text{PV-W}} = 500$):
$$\begin{aligned}
s^2_{\text{PV-W}} &= \frac{(420 - 500)^2 + (480 - 500)^2 + (520 - 500)^2 + (580 - 500)^2}{4 - 1} \\
&= \frac{6.400 + 400 + 400 + 6.400}{3} = \frac{13.600}{3} = 4.533{,}33, \qquad s_{\text{PV-W}} = 67{,}33
\end{aligned}$$

Substitusi angka untuk tiap kolom PV:
- $s^2_{(1)} = 4.533{,}33$, $s^2_{(2)} = 4.533{,}33$, $s^2_{(3)} = \frac{(360-500)^2 + (540-500)^2 + (460-500)^2 + (640-500)^2}{3} = \frac{42.400}{3} = 14.133{,}33$, $s^2_{(4)} = 4.533{,}33$.
- Rata-rata ragam `PV-R`:
  $$s^2_{\text{PV-R}} = \frac{4.533{,}33 + 4.533{,}33 + 14.133{,}33 + 4.533{,}33}{4} = 6.933{,}33, \qquad s_{\text{PV-R}} = 83{,}27$$

**Langkah 3: bandingkan proporsi siswa di atas ambang kemahiran $c = 600$**

- Pada `PV-W` = $(420, 480, 520, 580)^\top$, tidak ada satu pun siswa mencapai $600$, sehingga $\hat{p}_{\text{PV-W}} = 0 / 4 = 0{,}000$ ($0\%$).
- Pada tiap tarikan PV: $\hat{p}^{(1)} = 0{,}00$, $\hat{p}^{(2)} = 0{,}25$ (siswa 4 bernilai $640$), $\hat{p}^{(3)} = 0{,}25$, $\hat{p}^{(4)} = 0{,}00$.
- Rata-rata `PV-R`: $\hat{p}_{\text{PV-R}} = (0 + 0{,}25 + 0{,}25 + 0)/4 = 0{,}125$ ($12{,}5\%$).

**Langkah 4: dampak pada kemiringan dan galat baku regresi OLS terhadap `ESCS`**

Pada `PV-W`, regresi terhadap `ESCS` menghasilkan intersep $500{,}00$, koefisien kemiringan $72{,}00$, dan galat baku residual $s_{\text{res}} = \sqrt{320{,}0} = 17{,}89$ sehingga $\text{SE}(\hat{\beta}_1) = 11{,}31$. Sebaliknya, ketika diestimasi pada masing-masing PV:
- `PV1`: intersep $440{,}00$, kemiringan $72{,}00$, $\text{SE} = 11{,}31$
- `PV2`: intersep $560{,}00$, kemiringan $72{,}00$, $\text{SE} = 11{,}31$
- `PV3`: intersep $500{,}00$, kemiringan $96{,}00$, $\text{SE} = 62{,}23$
- `PV4`: intersep $500{,}00$, kemiringan $48{,}00$, $\text{SE} = 39{,}60$

Terlihat jelas dua sumber ketidakpastian yang hilang jika memakai `PV-W` atau hanya `PV1`: baik **rata-rata galat baku dalam imputasi** (karena ragam residual per PV lebih besar) maupun **keragaman koefisien antar-PV** (intersep bergerak antara $440$ dan $560$, kemiringan bergerak antara $48$ dan $96$). Penggabungan formal keduanya dibedah pada Subtopik 5.3.

---

### 5. Koneksi ke Skripsi PISA 2025

1. **Mengapa Tahap 1 dan Tahap 2 boleh memakai `PV1SCIE` sementara Tahap 3 dan 4 wajib 10 PV:** pada `../Analisis/scie/DECISIONS.md` (Bagian 1 dan 6), `PV1SCIE` hanya dipakai sebagai diagnostik awal struktur klaster dan uji bentuk nonlinear, bukan sebagai hasil inferensi populasi. Seluruh estimasi inferensial dan pemodelan utama (Tahap 3 HLM dan Tahap 4 MERF) wajib dijalankan terpisah pada seluruh sepuluh kolom `PV1SCIE` sampai `PV10SCIE` lalu digabung.
2. **Dampak bagi *machine learning* dan klasifikasi:** pada studi literatur PISA Indonesia, mereduksi PV ke satu nilai atau rata-rata dapat menyembunyikan perpindahan kategori siswa antar-PV serta menyembunyikan batas atas ketepatan prediktif (*measurement error ceiling*) akibat sifat laten skor PISA. Untuk analisis regresi MERF, keragaman RMSE dan $R^2$ antar-PV ikut dilaporkan agar pembaca dapat membedakan galat model dari ketidakpastian pengukuran tes.
3. **Catatan kehati-hatian pustaka:** bila merujuk studi empiris seperti `tat-2019` (PDF hlm. 5 sampai 7), perhatikan bahwa penulisnya membandingkan `1 PV tanpa bobot` dengan `10 PV berbobot`, sehingga efek jumlah PV dan efek pembobotan tidak dapat dipisahkan. Karena itu, dasar argumen mengapa 1 PV atau rata-rata PV salah dalam skripsi wajib merujuk ke `von-davier-2009`, `huang-2024-pv`, dan `oecd-2024-pisa2022-tr`.

---

### Latihan Cek Pemahaman

1. **Konseptual:** seorang peneliti mengambil rata-rata dari sepuluh *plausible values* sains siswa ($\overline{\text{PV}}_v$), lalu menghitung rata-rata nasional dan persentase siswa di bawah ambang kompetensi minimum (misalnya $< 410$ poin). Berdasarkan bukti hukum ragam total dan `Table 13`–`15` `von-davier-2009`, statistik mana yang tetap benar dan statistik mana yang bias (serta ke arah mana biasnya)?
2. **Hitung kecil:** pada suatu negara simulasi, diketahui ragam kemampuan sejati $\operatorname{Var}(\theta_v) = 1{,}00$ dan rata-rata ragam pengukuran posterior siswa $\mathbb{E}[\operatorname{Var}(\theta_v \mid \mathbf{x}_v, \mathbf{y}_v)] = 0{,}28$. Hitunglah $\operatorname{Var}(\hat{\theta}_v^{\text{EAP}})$ dan simpangan bakunya, lalu hitung pula persentase penyusutan ragam apabila peneliti memakai skor EAP (atau `PV-W` dengan $M$ besar) dibandingkan ragam kemampuan sejati!
