# Modul 4.3: Prediksi Klaster Teramati vs Klaster Baru

## Tiga Skenario Prediksi *Out-of-Sample*, Batas Bawah MSE, dan Implikasi Validasi Silang

**Sumber utama:** `hajjem-2014` (*Mixed-effects random forest for clustered data*, Journal of Statistical Computation and Simulation 84(6), 1313–1328), Bagian 2, hlm. PDF 4 (hlm. artikel 1315), serta Bagian 3.1 sampai 3.2, Tabel 2 dan Tabel 3, hlm. PDF 5 sampai 7 dan hlm. PDF 10 sampai 11 (hlm. artikel 1316 sampai 1318 dan 1321 sampai 1322), didampingi `sela-2012` (*RE-EM trees: a data mining approach for longitudinal and clustered data*), Bagian 3.3, hlm. PDF 8 sampai 9 (hlm. artikel 176 sampai 177).

---

### 1. Definisi Formal Tiga Skenario Prediksi *Out-of-Sample*

Setelah algoritma *Mixed-Effects Random Forest* (MERF) konvergen pada data latih yang terdiri atas $n$ klaster ($\mathcal{I}_{\text{train}} = \{1, \dots, n\}$), kita memperoleh tiga keluaran akhir:
1. Hutan *Random Forest* (RF) terlatih $\hat{f}(\cdot)$ berisi $B$ pohon regresi.
2. Vektor dugaan *random effects* untuk setiap klaster latih $\hat{\mathbf{b}}_1, \dots, \hat{\mathbf{b}}_n \in \mathbb{R}^{q \times 1}$.
3. Dugaan komponen ragam $\hat{\mathbf{D}} \in \mathbb{R}^{q \times q}$ dan $\hat{\sigma}^2 > 0$.

Perlu ditegaskan satu perbedaan penting antara tahap pelatihan dan tahap prediksi *out-of-sample*: saat memprediksi amatan baru $(\mathbf{x}_{ij^*}, \mathbf{z}_{ij^*})$ yang **tidak berada di data latih**, dugaan komponen *fixed effects* $\hat{f}(\mathbf{x}_{ij^*})$ dihitung sebagai rata-rata **seluruh $B$ pohon** di dalam hutan akhir (bukan *out-of-bag*, karena amatan baru tersebut tidak pernah masuk ke sampel *bootstrap* pohon mana pun):

$$
\hat{f}(\mathbf{x}_{ij^*}) = \frac{1}{B} \sum_{b=1}^{B} T_b(\mathbf{x}_{ij^*})
$$

Berdasarkan status keanggotaan klaster dari amatan baru tersebut, terdapat tiga skenario prediksi *out-of-sample* (`hajjem-2014`, Bagian 2, hlm. PDF 4, dan `sela-2012`, Bagian 3.3, hlm. PDF 8 sampai 9):

#### 1.1. Kasus 1: Klaster Teramati (*Known Clusters*, $i \in \mathcal{I}_{\text{train}}$)

Amatan baru $j^*$ berasal dari klaster $i$ yang sudah termasuk dalam data latih (misalnya siswa baru yang bersekolah di sekolah yang sama dengan sekolah sampel latih). Karena $\hat{\mathbf{b}}_i$ sudah diperoleh saat pelatihan, prediksi menggabungkan komponen tingkat populasi dan komponen spesifik klaster (`hajjem-2014`, Bagian 2, hlm. PDF 4):

$$
\hat{y}_{ij^*} = \hat{f}(\mathbf{x}_{ij^*}) + \mathbf{z}_{ij^*}^\top \hat{\mathbf{b}}_i
$$

dengan arti simbol dan dimensi:
- $\mathbf{x}_{ij^*} \in \mathbb{R}^{p \times 1}$: vektor variabel penjelas *fixed effects* untuk amatan baru $j^*$ di klaster $i$.
- $\mathbf{z}_{ij^*} \in \mathbb{R}^{q \times 1}$: vektor desain *random effects* untuk amatan baru $j^*$ (untuk *random intercept*, $q = 1$ dan $\mathbf{z}_{ij^*} = [1]$).
- $\hat{\mathbf{b}}_i \in \mathbb{R}^{q \times 1}$: *Best Linear Unbiased Predictor* (BLUP) klaster ke-$i$ hasil pelatihan MERF.

#### 1.2. Kasus 2: Klaster Baru Tanpa Data Respon (*New Clusters*, $i^* \notin \mathcal{I}_{\text{train}}$)

Amatan baru $j^*$ berasal dari klaster baru $i^*$ yang sama sekali tidak ada pada data latih dan belum memiliki satu pun amatan respon teramati. Karena tidak ada informasi respon dari klaster $i^*$ untuk mengestimasi $\mathbf{b}_{i^*}$, nilai $\mathbf{b}_{i^*}$ diganti dengan nilai harapannya $\mathbb{E}[\mathbf{b}_{i^*}] = \mathbf{0}$, sehingga prediksi hanya menggunakan bagian *fixed effects* (`hajjem-2014`, Bagian 2, hlm. PDF 4, dan `sela-2012`, Bagian 3.3, hlm. PDF 8):

$$
\hat{y}_{i^* j^*} = \hat{f}(\mathbf{x}_{i^* j^*}) + \mathbf{z}_{i^* j^*}^\top \mathbf{0} = \hat{f}(\mathbf{x}_{i^* j^*})
$$

#### 1.3. Kasus 3: Klaster Baru dengan Sebagian Respon Teramati (*New Clusters with Partial Observations*)

`sela-2012` (Bagian 3.3, hlm. PDF 8 sampai 9) merumuskan kasus ketiga yang sering dijumpai pada data longitudinal maupun survei bertahap: klaster baru $i^* \notin \mathcal{I}_{\text{train}}$ tidak ikut pelatihan awal, tetapi tersedia $m \ge 1$ amatan awal dari klaster tersebut yang responnya sudah teramati, yaitu $\mathbf{y}_{i^*,\text{obs}} \in \mathbb{R}^{m \times 1}$, $\mathbf{X}_{i^*,\text{obs}} \in \mathbb{R}^{m \times p}$, dan $\mathbf{Z}_{i^*,\text{obs}} \in \mathbb{R}^{m \times q}$. Tanpa perlu melatih ulang hutan RF, kita dapat menduga $\hat{\mathbf{b}}_{i^*}$ secara langsung menggunakan rumus BLUP memakai $\hat{\mathbf{D}}$ dan $\hat{\mathbf{R}}_{i^*,\text{obs}} = \hat{\sigma}^2 \mathbf{I}_m$ dari model terlatih:

$$
\hat{\mathbf{b}}_{i^*} = \hat{\mathbf{D}} \mathbf{Z}_{i^*,\text{obs}}^\top \hat{\mathbf{V}}_{i^*,\text{obs}}^{-1} \left(\mathbf{y}_{i^*,\text{obs}} - \hat{f}(\mathbf{X}_{i^*,\text{obs}})\right), \qquad
\hat{\mathbf{V}}_{i^*,\text{obs}} = \mathbf{Z}_{i^*,\text{obs}} \hat{\mathbf{D}} \mathbf{Z}_{i^*,\text{obs}}^\top + \hat{\sigma}^2 \mathbf{I}_m
$$

Setelah $\hat{\mathbf{b}}_{i^*}$ diperoleh, prediksi untuk amatan baru $j^*$ di klaster $i^*$ dihitung seperti Kasus 1: $\hat{y}_{i^* j^*} = \hat{f}(\mathbf{x}_{i^* j^*}) + \mathbf{z}_{i^* j^*}^\top \hat{\mathbf{b}}_{i^*}$.

#### Ilustrasi Eksplisit Matriks pada Kasus 3 ($m = 2$, *Random Intercept*)

Untuk klaster baru $i^*$ dengan $m = 2$ siswa yang skornya sudah teramati dan model *random intercept* ($q = 1$, $\hat{\mathbf{D}} = \hat{\tau}^2$, $\hat{\mathbf{R}}_{i^*,\text{obs}} = \hat{\sigma}^2 \mathbf{I}_2$), struktur vektor dan matriksnya berbentuk:

$$
\mathbf{Z}_{i^*,\text{obs}} = \begin{bmatrix} 1 \\ 1 \end{bmatrix}_{2 \times 1}, \qquad
\hat{\mathbf{V}}_{i^*,\text{obs}} = \begin{bmatrix} \hat{\tau}^2 + \hat{\sigma}^2 & \hat{\tau}^2 \\ \hat{\tau}^2 & \hat{\tau}^2 + \hat{\sigma}^2 \end{bmatrix}_{2 \times 2}, \qquad
\mathbf{y}_{i^*,\text{obs}} - \hat{f}(\mathbf{X}_{i^*,\text{obs}}) = \begin{bmatrix} y_{i^* 1} - \hat{f}(\mathbf{x}_{i^* 1}) \\ y_{i^* 2} - \hat{f}(\mathbf{x}_{i^* 2}) \end{bmatrix}_{2 \times 1}
$$

Mengapa $\hat{\mathbf{V}}_{i^*,\text{obs}}^{-1}$ dijamin ada? Karena $\hat{\tau}^2 \mathbf{Z}_{i^*,\text{obs}} \mathbf{Z}_{i^*,\text{obs}}^\top$ simetris semidefinit positif dan $\hat{\sigma}^2 \mathbf{I}_m$ dengan $\hat{\sigma}^2 > 0$ simetris definit positif, sehingga jumlah keduanya bersifat simetris definit positif dengan determinan positif.

---

### 2. Penurunan Matematis Batas Bawah MSE: Klaster Teramati vs Klaster Baru

Untuk memahami secara eksak mengapa performa MERF jauh lebih kuat pada klaster teramati dibandingkan klaster baru, tinjau model *random intercept* ($q = 1$):

$$
y_{ij^*} = f(\mathbf{x}_{ij^*}) + b_i + \epsilon_{ij^*}, \qquad b_i \sim \mathcal{N}(0, \tau^2), \qquad \epsilon_{ij^*} \sim \mathcal{N}(0, \sigma^2)
$$

dengan $b_i \perp \epsilon_{ij^*}$ serta galat amatan baru $\epsilon_{ij^*}$ independen dari seluruh data latih $\mathcal{D}_{\text{train}}$. Untuk menyederhanakan analisis batas bawah (*irreducible error*), asumsikan bagian *fixed effects* telah diestimasi dengan sangat akurat sehingga $\hat{f}(\mathbf{x}) \approx f(\mathbf{x})$.

#### 2.1. Batas Bawah MSE pada Klaster Baru (Kasus 2)

Pada klaster baru $i^*$, prediksi adalah $\hat{y}_{i^* j^*} = \hat{f}(\mathbf{x}_{i^* j^*}) \approx f(\mathbf{x}_{i^* j^*})$, sehingga galat prediksinya adalah $e_{\text{new}} = y_{i^* j^*} - \hat{y}_{i^* j^*} = b_{i^*} + \epsilon_{i^* j^*}$. Hitung nilai harapan kuadrat galat:

$$
\begin{aligned}
\operatorname{MSE}_{\text{new}} &= \mathbb{E}\!\left[(b_{i^*} + \epsilon_{i^* j^*})^2\right] \\
&= \operatorname{Var}(b_{i^*} + \epsilon_{i^* j^*}) + \left(\mathbb{E}[b_{i^*} + \epsilon_{i^* j^*}]\right)^2 && \text{(sifat ragam } \mathbb{E}[W^2] = \operatorname{Var}(W) + (\mathbb{E}[W])^2 \text{)} \\
&= \operatorname{Var}(b_{i^*}) + \operatorname{Var}(\epsilon_{i^* j^*}) + 2\operatorname{Cov}(b_{i^*}, \epsilon_{i^* j^*}) + 0 && \text{(linearitas ekspektasi dan ragam jumlah)} \\
&= \tau^2 + \sigma^2 && \text{(independensi } b_{i^*} \perp \epsilon_{i^* j^*} \implies \operatorname{Cov} = 0 \text{)}
\end{aligned}
$$

Artinya, pada klaster baru, **seluruh ragam antarklaster $\tau^2$ tidak dapat diprediksi** dan melebur ke dalam galat tak tereduksi bersama $\sigma^2$.

#### 2.2. Batas Bawah MSE pada Klaster Teramati (Kasus 1)

Pada klaster teramati $i$ dengan $n_i$ amatan latih, prediksi adalah $\hat{y}_{ij^*} = \hat{f}(\mathbf{x}_{ij^*}) + \hat{b}_i$, sehingga galat prediksinya adalah $e_{\text{known}} = (b_i - \hat{b}_i) + \epsilon_{ij^*}$. Karena $\epsilon_{ij^*}$ milik amatan baru independen terhadap $(b_i - \hat{b}_i)$ (yang hanya bergantung pada $b_i$ dan data latih $\mathbf{y}_i$), serta $\mathbb{E}[b_i - \hat{b}_i] = 0$ (sifat tak bias BLUP):

$$
\begin{aligned}
\operatorname{MSE}_{\text{known}} &= \mathbb{E}\!\left[\left((b_i - \hat{b}_i) + \epsilon_{ij^*}\right)^2\right] \\
&= \operatorname{Var}(b_i - \hat{b}_i) + \operatorname{Var}(\epsilon_{ij^*}) && \text{(independensi } (b_i - \hat{b}_i) \perp \epsilon_{ij^*} \text{)} \\
&= \operatorname{Var}(b_i \mid \mathbf{y}_i) + \sigma^2 && \text{(ragam galat BLUP sama dengan ragam bersyarat)}
\end{aligned}
$$

Dari Modul 1 dan Modul 2 untuk *random intercept* dengan $n_i$ amatan, $\mathbf{Z}_i = \mathbf{1}_{n_i}$ dan $\mathbf{V}_i = \tau^2 \mathbf{J}_{n_i} + \sigma^2 \mathbf{I}_{n_i}$. Dengan sifat invers matriks *compound symmetry* (Sherman-Morrison, $\mathbf{1}_{n_i}^\top \mathbf{V}_i^{-1} \mathbf{1}_{n_i} = \frac{n_i}{n_i \tau^2 + \sigma^2}$):

$$
\begin{aligned}
\operatorname{Var}(b_i \mid \mathbf{y}_i) &= \tau^2 - \tau^2 \left(\mathbf{1}_{n_i}^\top \mathbf{V}_i^{-1} \mathbf{1}_{n_i}\right) \tau^2 \\
&= \tau^2 - \frac{n_i \tau^4}{n_i \tau^2 + \sigma^2} = \frac{\tau^2(n_i \tau^2 + \sigma^2) - n_i \tau^4}{n_i \tau^2 + \sigma^2} = \frac{\tau^2 \sigma^2}{n_i \tau^2 + \sigma^2}
\end{aligned}
$$

Substitusikan kembali sehingga diperoleh batas bawah MSE pada klaster teramati:

$$
\operatorname{MSE}_{\text{known}} = \frac{\tau^2 \sigma^2}{n_i \tau^2 + \sigma^2} + \sigma^2
$$

Selisih pengurangan MSE antara klaster baru dan klaster teramati adalah:

$$
\Delta \operatorname{MSE} = \operatorname{MSE}_{\text{new}} - \operatorname{MSE}_{\text{known}} = \tau^2 - \frac{\tau^2 \sigma^2}{n_i \tau^2 + \sigma^2} = \frac{n_i \tau^4}{n_i \tau^2 + \sigma^2} > 0
$$

Rumus ini menjelaskan dua hukum penting:
1. Semakin besar $\tau^2$ (atau semakin tinggi *Intraclass Correlation Coefficient* (ICC)) dan semakin besar ukuran klaster latih $n_i$, semakin besar keunggulan prediksi pada klaster teramati karena $\operatorname{Var}(b_i \mid \mathbf{y}_i) \to 0$ saat $n_i \to \infty$.
2. Pada klaster baru, MERF tidak memiliki $\hat{b}_{i^*}$. Meski demikian, hasil simulasi `hajjem-2014` (Bagian 3.2, Tabel 2 dan Tabel 3, hlm. PDF 6 sampai 7 dan hlm. PDF 10 sampai 11) membuktikan temuan menarik:
   - **Klaster teramati (Tabel 2):** median reduksi relatif *Predictive Mean Squared Error* (PMSE) MERF atas RF melonjak hingga **$62{,}94\%$** pada DGP 9 ($\text{ICC} = 81{,}8\%$, PMSE MERF $2{,}49$ vs RF $6{,}81$).
   - **Klaster baru (Tabel 3):** MERF tetap sedikit mengungguli RF pada sebagian besar DGP dengan reduksi relatif rata-rata hingga **$3{,}55\%$** (median $3{,}51\%$) pada DGP 3 (PMSE MERF $7{,}23$ vs RF $7{,}50$). Alasannya dijelaskan pada `hajjem-2014` (hlm. PDF 11): karena *random effects* dikurangkan selama pelatihan ($\mathbf{y}_i^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_i$), struktur *split* pohon pada hutan MERF menjadi lebih bersih dari gangguan antarklaster dibandingkan hutan RF biasa. Namun ketika porsi ragam acak sangat kecil ($\text{PREV} = 10\%$, DGP 1, 4, 7, dan 10), MERF pada klaster baru bisa setara atau sedikit lebih tinggi PMSE-nya dibandingkan RF ($-0{,}18\%$ sampai $-1{,}13\%$).

---

### 3. Prosedur Algoritmik Prediksi *Out-of-Sample* MERF

Diberikan amatan baru dengan prediktor $(\mathbf{x}_{\text{new}}, \mathbf{z}_{\text{new}})$ dan identitas klaster $i_{\text{new}}$, beserta keluaran MERF terlatih $(\hat{f}, \{\hat{\mathbf{b}}_i\}_{i \in \mathcal{I}_{\text{train}}}, \hat{\mathbf{D}}, \hat{\sigma}^2)$:

1. Hitung prediksi *fixed effects* tingkat populasi memakai seluruh $B$ pohon hutan akhir: $\hat{f}(\mathbf{x}_{\text{new}}) = \frac{1}{B}\sum_{b=1}^{B} T_b(\mathbf{x}_{\text{new}})$.
2. Periksa status klaster $i_{\text{new}}$:
   - **Jika $i_{\text{new}} \in \mathcal{I}_{\text{train}}$ (klaster teramati):** ambil $\hat{\mathbf{b}}_{i_{\text{new}}}$ hasil pelatihan, lalu kembalikan $\hat{y}_{\text{new}} = \hat{f}(\mathbf{x}_{\text{new}}) + \mathbf{z}_{\text{new}}^\top \hat{\mathbf{b}}_{i_{\text{new}}}$.
   - **Jika $i_{\text{new}} \notin \mathcal{I}_{\text{train}}$ dan belum ada respon teramati (klaster baru):** tetapkan $\hat{\mathbf{b}}_{i_{\text{new}}} = \mathbf{0}$, lalu kembalikan $\hat{y}_{\text{new}} = \hat{f}(\mathbf{x}_{\text{new}})$.
   - **Jika $i_{\text{new}} \notin \mathcal{I}_{\text{train}}$ tetapi tersedia $m$ respon awal $(\mathbf{y}_{\text{obs}}, \mathbf{X}_{\text{obs}}, \mathbf{Z}_{\text{obs}})$:** hitung $\hat{\mathbf{b}}_{i_{\text{new}}} = \hat{\mathbf{D}} \mathbf{Z}_{\text{obs}}^\top (\mathbf{Z}_{\text{obs}} \hat{\mathbf{D}} \mathbf{Z}_{\text{obs}}^\top + \hat{\sigma}^2 \mathbf{I}_m)^{-1} (\mathbf{y}_{\text{obs}} - \hat{f}(\mathbf{X}_{\text{obs}}))$, lalu kembalikan $\hat{y}_{\text{new}} = \hat{f}(\mathbf{x}_{\text{new}}) + \mathbf{z}_{\text{new}}^\top \hat{\mathbf{b}}_{i_{\text{new}}}$.

---

### 4. Contoh Numerik Mini: Tiga Skenario Prediksi dan Perbandingan Batas Bawah MSE

Misalkan model MERF *random intercept* ($q = 1$) telah dilatih pada data pendidikan dengan hasil $\hat{\tau}^2 = 120$, $\hat{\sigma}^2 = 40$ (sehingga $\widehat{\text{ICC}} = \frac{120}{120 + 40} = 0{,}75$), dan untuk Sekolah 1 (klaster teramati dengan $n_1 = 5$ siswa latih) diperoleh $\hat{b}_1 = +12$. Kita ingin memprediksi skor sains seorang siswa baru dengan prediktor $\mathbf{x}_{\text{new}}$ yang menghasilkan prediksi hutan RF $\hat{f}(\mathbf{x}_{\text{new}}) = 480$.

1. **Kasus 1 (Siswa baru berasal dari Sekolah 1, klaster teramati):**
   Rumus umum: $\hat{y}_{1j^*} = \hat{f}(\mathbf{x}_{\text{new}}) + z_{1j^*} \hat{b}_1$.
   Pemetaan simbol: $\hat{f}(\mathbf{x}_{\text{new}}) = 480$, $z_{1j^*} = 1$, $\hat{b}_1 = 12$.
   Substitusi: $\hat{y}_{1j^*} = 480 + (1)(12) = 492$.

2. **Kasus 2 (Siswa baru berasal dari Sekolah 3, klaster baru tanpa respon teramati):**
   Rumus umum: $\hat{y}_{3j^*} = \hat{f}(\mathbf{x}_{\text{new}}) + z_{3j^*}(0)$.
   Pemetaan simbol: $\hat{f}(\mathbf{x}_{\text{new}}) = 480$, $z_{3j^*} = 1$.
   Substitusi: $\hat{y}_{3j^*} = 480 + 0 = 480$.

3. **Kasus 3 (Sekolah 3 baru, tetapi sudah ada $m = 2$ siswa teramati di Sekolah 3):**
   Diketahui $\mathbf{y}_{3,\text{obs}} = [450, 496]^\top$ dan prediksi hutan RF untuk kedua siswa tersebut adalah $\hat{f}(\mathbf{X}_{3,\text{obs}}) = [430, 460]^\top$.
   Rumus umum skalar BLUP *random intercept* untuk $m$ amatan (setara dengan $\hat{\tau}^2 \mathbf{1}_m^\top \hat{\mathbf{V}}_{3,\text{obs}}^{-1} \mathbf{r}_{3,\text{obs}}$):
   $$
   \hat{b}_3 = \frac{\hat{\tau}^2}{m \hat{\tau}^2 + \hat{\sigma}^2} \sum_{k=1}^{m} \left(y_{3k} - \hat{f}(\mathbf{x}_{3k})\right)
   $$
   Pemetaan simbol: $\hat{\tau}^2 = 120$, $\hat{\sigma}^2 = 40$, $m = 2$, $r_{31} = 450 - 430 = 20$, $r_{32} = 496 - 460 = 36$.
   Substitusi:
   $$
   \hat{b}_3 = \frac{120}{2(120) + 40}(20 + 36) = \frac{120}{280}(56) = \frac{3}{7}(56) = 24
   $$
   Sehingga prediksi untuk siswa baru di Sekolah 3 menjadi $\hat{y}_{3j^*} = 480 + (1)(24) = 504$.

4. **Perbandingan batas bawah MSE ($n_1 = 5$, $\tau^2 = 120$, $\sigma^2 = 40$):**
   - Klaster baru: $\operatorname{MSE}_{\text{new}} = \tau^2 + \sigma^2 = 120 + 40 = 160{,}0$.
   - Klaster teramati:
     $$
     \operatorname{MSE}_{\text{known}} = \frac{\tau^2 \sigma^2}{n_1 \tau^2 + \sigma^2} + \sigma^2 = \frac{120(40)}{5(120) + 40} + 40 = \frac{4.800}{640} + 40 = 7{,}5 + 40 = 47{,}5
     $$
   Pengurangan batas bawah MSE mencapai $\frac{160{,}0 - 47{,}5}{160{,}0} \times 100\% = 70{,}31\%$ hanya dari tersedianya $5$ amatan latih pada sekolah yang sama.

---

### 5. Koneksi ke Skripsi (Desain Evaluasi Validasi Silang pada PISA 2025)

1. **Dampak pilihan skema *cross-validation* (CV) terhadap perbandingan MERF vs RF:**
   - Pada ***K-fold* CV tingkat siswa** (siswa diacak ke *fold* sehingga setiap sekolah hadir di data latih maupun data uji), evaluasi mengukur performa pada **klaster teramati (*known clusters*)**. Pada skenario inilah MERF memanfaatkan $\hat{b}_i$ dan menghasilkan penurunan RMSE yang besar atas RF standar.
   - Pada ***GroupKFold* CV tingkat sekolah** (seluruh siswa dari sekolah uji dipisahkan keluar dari data latih berdasarkan `CNTSCHID`), evaluasi mengukur performa pada **klaster baru (*new clusters*)**. Pada skenario ini MERF hanya memakai $\hat{f}(\mathbf{x})$, sehingga selisih akurasinya atas RF jauh lebih kecil (meski struktur pohonnya lebih bersih saat ICC tinggi).
2. **Keselarasan narasi Bab 3 dan Bab 4 skripsi:** melaporkan kedua skema evaluasi (atau menjelaskan secara eksplisit skema mana yang digunakan dan skenario prediksi apa yang sedang diuji) mencegah salah tafsir di hadapan penguji sidang apabila selisih RMSE MERF vs RF tampak berbeda drastis antara CV tingkat siswa dan CV tingkat sekolah.

---

## Latihan Cek Pemahaman

1. **Mengapa MERF masih bisa mengungguli RF pada klaster baru:** Pada klaster baru (*new clusters*), MERF tidak memakai $\hat{\mathbf{b}}_i$ dan hanya mengeluarkan prediksi hutan $\hat{f}(\mathbf{x}_{i^* j^*})$ seperti RF standar. Namun pada Tabel 3 `hajjem-2014`, MERF masih sedikit lebih unggul daripada RF saat ragam acak besar (misalnya DGP 3). Jelaskan secara singkat mengapa hal ini bisa terjadi.
2. **Pilihan skema CV di skripsi PISA 2025:** Anda menguji MERF dan RF pada data PISA 2025 menggunakan *5-fold GroupKFold* berdasarkan ID sekolah (`CNTSCHID`), lalu melihat RMSE MERF hanya lebih rendah $1\%$ sampai $2\%$ dibandingkan RF, padahal ICC sekolah sangat tinggi ($\approx 0{,}45$). Apakah hasil tersebut menandakan implementasi MERF gagal? Jelaskan dengan merujuk rumus batas bawah MSE di subtopik ini.

---

#### Pembahasan Latihan (Subtopik 4.3)

1. **Mengapa MERF masih bisa mengungguli RF pada klaster baru:**
   - Meskipun pada klaster baru MERF menetapkan $\hat{\mathbf{b}}_{i^*} = \mathbf{0}$ sehingga prediksi hanya memakai komponen hutan $\hat{f}(\mathbf{x}_{i^* j^*})$, proses pelatihan hutan $\hat{f}$ pada MERF berbeda dengan RF standar (`hajjem-2014`, Bagian 3.2, hlm. PDF 11).
   - Selama pelatihan MERF, respon yang dipakai membangun pohon adalah respon terkoreksi $\mathbf{y}_i^* = \mathbf{y}_i - \mathbf{Z}_i \hat{\mathbf{b}}_i$, bukan respon mentah $\mathbf{y}_i$. Ketika ragam *random effects* besar, pengurangan $\mathbf{Z}_i \hat{\mathbf{b}}_i$ membersihkan variasi antarklaster yang mengganggu pemilihan *split* pohon, sehingga struktur pohon MERF menangkap fungsi $f(\mathbf{X})$ secara lebih bersih dibandingkan RF standar yang memaksakan pohon menyerap efek klaster.

2. **Interpretasi hasil *5-fold GroupKFold* pada PISA 2025:**
   - Hasil tersebut **bukan** tanda bahwa implementasi MERF gagal, melainkan konsekuensi matematis langsung dari skenario evaluasi yang dipilih.
   - *GroupKFold* berdasarkan `CNTSCHID` memisahkan seluruh siswa dari sekolah uji keluar dari data latih, sehingga yang sedang diuji adalah **skenario klaster baru (*new clusters*)**. Pada skenario ini, $\hat{b}_{i^*}$ tidak tersedia dan seluruh ragam antarsekolah $\tau^2$ masuk ke batas bawah galat tak tereduksi ($\operatorname{MSE}_{\text{new}} = \tau^2 + \sigma^2$). Oleh karena itu, penurunan RMSE sebesar $1\%$ sampai $2\%$ sudah sangat konsisten dengan temuan Tabel 3 `hajjem-2014` (hlm. PDF 7 dan 11) yang menunjukkan keunggulan MERF atas RF pada klaster baru bersifat moderat (maksimum sekitar $3{,}55\%$). Keunggulan besar MERF atas RF baru tampak pada evaluasi klaster teramati ($\operatorname{MSE}_{\text{known}} = \frac{\tau^2 \sigma^2}{n_i \tau^2 + \sigma^2} + \sigma^2$).

<div style="page-break-before: always;"></div>

#### Catatan Tambahan Hasil Diskusi (Subtopik 4.3)

1. **Arti *Data Generating Process* (DGP):** DGP adalah rumus matematis dan pengaturan parameter kebenaran dasar (*ground truth*) yang ditetapkan peneliti dalam studi simulasi untuk membangkitkan data buatan $(X, Z, b_i, \epsilon_i, y)$ agar performa model dapat diukur secara objektif. Pada `hajjem-2014` (Tabel 1, hlm. PDF 5), dirancang $12$ DGP dengan memvariasikan korelasi antarprediktor $\rho \in \{0, 0{,}4\}$, proporsi ragam total yang dijelaskan model (*PTEV*) $\in \{60\%, 90\%\}$, dan proporsi ragam *random effects* (*PREV*) $\in \{10\%, 30\%, 50\%\}$.
2. **Perbedaan peran OOB dan *cross-validation* (CV) / *hold-out test set* pada MERF:** prediksi OOB pada Step 1(iii) MERF hanya mencegah *overfitting* komponen *fixed effects* $\hat{f}(\mathbf{X}_i)$ selama pelatihan, tetapi seluruh respon latih $y_{ij}$ tetap ikut digunakan untuk mengestimasi $\hat{\mathbf{b}}_i$, $\hat{\mathbf{D}}$, dan $\hat{\sigma}^2$. Oleh karena itu, galat $\mathbf{y}_i - (\hat{f}_{\text{OOB}}(\mathbf{X}_i) + \mathbf{Z}_i \hat{\mathbf{b}}_i)$ pada data latih tidak murni *out-of-sample*. Untuk membandingkan akurasi akhir MERF, RF, dan LMM secara adil, evaluasi eksternal lewat *hold-out test set* atau CV tetap diperlukan.
3. **Skema validasi yang dipakai pada literatur primer:** `hajjem-2014` tidak memakai *K-fold* CV, melainkan *hold-out train-test split*. Pada studi simulasi (`hajjem-2014`, Bagian 3.1, hlm. PDF 5), dipakai dua data uji terpisah agar kedua skenario teruji sekaligus: $4.500$ amatan pada $100$ klaster teramati (setara CV tingkat siswa) dan $4.500$ amatan pada $100$ klaster baru (setara *GroupKFold* tingkat sekolah). Pada aplikasi data nyata *box office* (`hajjem-2014`, Bagian 4, Tabel 4, hlm. PDF 14), digunakan *hold-out* tingkat amatan ($30.018$ layar latih vs $30.157$ layar uji dalam klaster film teramati). Sebagai pembanding, `sela-2012` (Bagian 4.1, hlm. PDF 9) menggunakan dua jenis *leave-one-out* CV (tingkat amatan dan tingkat objek).

