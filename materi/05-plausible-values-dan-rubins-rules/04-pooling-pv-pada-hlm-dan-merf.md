# Modul 5.4: Pooling 10 PV pada HLM dan MERF

## Subtopik 5.4: Penerapan *Pooling* 10 PV pada HLM (`mixPV` vs Manual) dan MERF (Opsi A Tanpa BRR-Fay)

**Sumber primer utama:** `huang-2024-pv` (PDF hlm. 6 sampai 8), `oecd-2026-pisa2025-tr-draft` (Bab 14, PDF hlm. 71 sampai 72), dan `nguyen-kelley-2018` (PDF hlm. 2 sampai 4).
**Sumber acuan skripsi:** `../Analisis/scie/DECISIONS.md` (Bagian 1, 4, dan 6) serta `ref/SCOPE.md` (bagian keputusan bobot dan Opsi A).

---

### 1. Ragam Total Resmi PISA 2025 (`Var_BRR + MVar`) vs Opsi A Skripsi

Pada pelaporan resmi PISA 2025 (`oecd-2026-pisa2025-tr-draft`, Bab 14, PDF hlm. 71 sampai 72, tercetak `Equation 144.10` sampai `144.14`), ragam total suatu statistik skor profisiensi $r$ dihitung sebagai penjumlahan dua sumber ketidakpastian:

$$\operatorname{Var}_{\text{total}}(r) = \operatorname{Var}_{\text{BRR}}(r) + \operatorname{MVar}(r)$$

Daftar simbol dan dimensi:
- $\operatorname{Var}_{\text{BRR}}(r) \ge 0$: ragam sampling berbasis desain yang diestimasi menggunakan $80$ bobot replikasi *balanced repeated replication* (BRR) metode Fay (`W_FSTURWT1` sampai `W_FSTURWT80`, faktor Fay $0{,}05$ sebagaimana dirujuk pada `oecd-2024-pisa2022-tr`, Bab 10, PDF hlm. 198 sampai 200).
- $\operatorname{MVar}(r) \ge 0$: ragam imputasi (*measurement variance*), yaitu suku $(1 + m^{-1}) B_m$ dari $m = 10$ *plausible values* (PV) (`rubin-1987`, `eq. 3.1.5`, PDF hlm. 103).

Pada `oecd-2026-pisa2025-tr-draft` (Bab 14, PDF hlm. 72), rasio komponen ragam tersebut menghasilkan lima ukuran *design effect* (`Deff_1` sampai `Deff_5`). Yang paling relevan terhadap Modul 5 adalah **`Deff_4`** (`Equation 144.13`, PDF hlm. 72):

$$\text{Deff}_4(r) = \frac{\operatorname{Var}_{\text{BRR}}(r) + \operatorname{MVar}(r)}{\operatorname{Var}_{\text{BRR}}(r)} = 1 + \frac{\operatorname{MVar}(r)}{\operatorname{Var}_{\text{BRR}}(r)}$$

yang mengukur faktor inflasi ragam total akibat ketidakpastian pengukuran PV di atas ragam sampling kompleks.

*Catatan penting mengenai kode persamaan:* pada berkas draft `oecd-2026-pisa2025-tr-draft` (PDF hlm. 71 sampai 72), label tercetak menulis `Equation 144.8` sampai `144.14` (merujuk pada rangkaian `14.8` sampai `14.14` di Bab 14).

#### Perbandingan Tiga Skema Ragam Total

| Skema | Sumber $\bar{U}_m$ (ragam dalam PV) | Sumber $(1 + m^{-1}) B_m$ (ragam antar-PV) | Klaim SE berbasis desain? |
| :--- | :--- | :--- | :---: |
| **Resmi OECD PISA 2025** (`IDB Analyser` / 80 BRR-Fay) | $\operatorname{Var}_{\text{BRR}}$ (80 replikasi × 10 PV) | $\operatorname{MVar} = (1 + \frac{1}{10}) B_{10}$ | Ya |
| **HLM di R (skripsi, Opsi A)** (`WeMix` / `lmer`) | $\bar{U}_{10}$ berbasis model atau *sandwich estimator* (`nguyen-kelley-2018`) | $(1 + \frac{1}{10}) B_{10}$ dari 10 model HLM | **Tidak** |
| **MERF (skripsi, Opsi A)** (`merf.py` / *patch* Python) | Tidak tersedia ($\hat{\boldsymbol{\beta}}$ parametrik tidak ada) | $B_{10}$ (ragam antar-PV untuk prediksi, metrik, dan komponen ragam) + variasi antar *school-grouped split* | **Tidak** |

**Mengapa skripsi memilih Opsi A (`ref/SCOPE.md`)?** Satu kali *fit* MERF (300 pohon, 20 iterasi, $14.168$ siswa $\times$ sekitar $60$ prediktor pada $8$ *core* CPU) memakan waktu sekitar $3$ menit. Jika digabungkan dengan $10$ PV dan $81$ bobot ($1$ bobot utama + $80$ replikasi BRR-Fay), dibutuhkan sekitar $40$ jam untuk satu spesifikasi bobot, atau sekitar $200$ jam untuk seluruh lima spesifikasi bobot (`W0` sampai `W4`). Karena batas komputasi tersebut, Opsi A meniadakan BRR-Fay pada MERF maupun HLM pembanding, sehingga skripsi **tidak mengklaim galat baku berbasis desain** (`ref/SCOPE.md`).

---

### 2. *Pooling* 10 PV pada HLM: `mixPV` vs *Pooling* Manual pada `WeMix` 4.0.3

Pada literatur tutorial R, `huang-2024-pv` (PDF hlm. 6 sampai 8) memperkenalkan fungsi pembungkus (*wrapper*) **`mixPV`** (dimuat via `source()` dari repositori GitHub penulis, **bukan** fungsi bawaan paket CRAN `WeMix`). Contoh sintaks `mixPV` (`huang-2024-pv`, PDF hlm. 8):

```r
# Memuat skrip eksternal tutorial Huang (2024) di atas WeMix::mix
source("https://raw.githubusercontent.com/flh3/pubdata/main/mixPV/mixPV.R")
m0 <- mixPV(pv1math + pv2math + pv3math + pv4math + pv5math ~
              st29q03 + sc14q02 + st04q01 + escs + (1 | schoolid),
            weights = c("w_fstuwt", "w_fschwt"),
            data = pisa2012)
```

Fungsi pendampingnya mencakup `summary` (hasil *pooling* Rubin), `summary_all` (hasil tiap PV), `lrtPV` (uji $D_2$), dan `glance` (`huang-2024-pv`, PDF hlm. 7). Sementara itu, pada paket R lain yaitu `EdSurvey`, fungsi `mixed.sdf` menggabungkan $K$ PV menggunakan persamaan yang sejajar dengan *Rubin's rules* (`nguyen-kelley-2018`, PDF hlm. 3, Persamaan 6 sampai 8), yaitu rata-rata $\hat{\beta}$ dan rata-rata *intraclass correlation coefficient* (ICC), dengan ragam sampling dihitung dari *sandwich estimator* dan tanpa rumus derajat kebebasan $\nu$ eksplisit.

**Temuan teknis penting pada proyek skripsi (`../Analisis/scie/DECISIONS.md`, Bagian 4 dan Temuan Teknis):**
1. Paket **`WeMix` versi 4.0.3 tidak mengekspor `mixPV`**. Oleh sebab itu, *pooling* 10 PV di R dikerjakan secara manual melalui *loop* $l = 1, \dots, 10$ dan penerapan langsung rumus `rubin-1987` (`eq. 3.1.2` sampai `3.1.10`) dari Subtopik 5.3.
2. Pada `WeMix::mix()`, parameter default `cWeights = FALSE` mengharuskan pengguna memberikan bobot **penuh** per level sehingga paket membentuk sendiri bobot kondisional $w_{ij} / w_i$ **tanpa penskalaan ke $n_i$** (`../Analisis/scie/DECISIONS.md`, Bagian 4). Jika bobot kondisional terskala (*Scaled Weights: Cluster*) ingin dipakai pada `WeMix::mix()`, pengguna wajib menghitungnya lebih dahulu lalu menyetel `cWeights = TRUE` (`huang-2024-pv`, catatan kaki 10, PDF hlm. 7).
3. Sebagai pembanding yang tidak menggunakan `WeMix`, skrip Tahap 3 juga menjalankan *pooling* 10 PV pada `lme4::lmer` dengan vektor bobot ternormalisasi (`../Analisis/scie/DECISIONS.md`, Bagian 6), namun perlu dicatat secara eksplisit bahwa `lmer` hanya menerima satu vektor bobot hasil kali, bukan estimasi *pseudo-maximum likelihood* (PML) dua level penuh (`ref/SCOPE.md`).

---

### 3. Prosedur Algoritmik *Pooling* 10 PV pada HLM (Manual) dan MERF (Opsi A)

#### 3.1. Alur *Pooling* Manual 10 PV pada HLM di R

```r
# Skema konseptual pooling manual 10 PV memakai rumus Rubin (1987)
pool_rubin_hlm <- function(b_mat, se_mat) {
  # b_mat, se_mat: matriks berukuran m x p (baris = PV ke-l, kolom = parameter ke-j)
  m <- nrow(b_mat)
  q_bar <- colMeans(b_mat)
  u_bar <- colMeans(se_mat^2)
  b_var <- apply(b_mat, 2, var)           # pembagi (m - 1)
  t_var <- u_bar + (1 + 1 / m) * b_var
  se_tot <- sqrt(t_var)
  r_m <- (1 + 1 / m) * b_var / u_bar
  nu <- (m - 1) * (1 + 1 / r_m)^2
  t_stat <- q_bar / se_tot
  data.frame(est = q_bar, se = se_tot, u_bar = u_bar,
             b_var = b_var, r_m = r_m, df = nu, t = t_stat)
}

# Contoh pemanggilan menggunakan 5 PV dari Subtopik 5.3
b_contoh <- matrix(c(28.40, 29.80, 27.60, 30.20, 29.00), ncol = 1)
se_contoh <- matrix(c(1.80, 1.85, 1.75, 1.90, 1.80), ncol = 1)
colnames(b_contoh) <- colnames(se_contoh) <- "ESCS"
hasil_pool <- pool_rubin_hlm(b_contoh, se_contoh)
print(hasil_pool)
```

*(Catatan: pada contoh Subtopik 5.3 dengan $m = 5$, fungsi ini mengembalikan `est = 29,00`, `se = 2,1529`, `u_bar = 3,3150`, `b_var = 1,1000`, `r_m = 0,3982`, `df = 49,32`, dan `t = 13,4702`.)*

#### 3.2. Alur *Pooling* 10 PV pada MERF (Opsi A, Berurutan dengan *School-Grouped Split*)

Pada MERF, *random forest* (RF) bersifat nonparametrik dan tidak menghasilkan vektor koefisien $\hat{\boldsymbol{\beta}}$ maupun matriks kovarians analitik $\mathbf{U}_{*l}$ untuk setiap tarikan PV. Karena itu, ***pooling* 10 PV pada MERF tidak dilakukan dengan menggabungkan $\mathbf{y}$ sebelum *training*** (itu akan mengulang kekeliruan `PV-W` pada Subtopik 5.2!), melainkan sebagai berikut:

1. **Siapkan partisi validasi silang berbasis sekolah (*school-grouped K-fold*):** seluruh sepuluh PV untuk satu sekolah ke-$i$ berada pada lipatan (*fold*) yang **sama** agar tidak terjadi kebocoran informasi antar-sekolah dan agar perbandingan antar-PV adil.
2. **Latih satu model MERF terpisah untuk setiap PV ($l = 1, \dots, 10$):** di dalam iterasi EM MERF ke-$l$ (`Step 0` sampai `Step 3`, Modul 4.2 dan Modul 6.4), variabel responnya adalah $\mathbf{y}^{(l)} = \text{PV}^{(l)}\text{SCIE}$. **Jangan** mencampur atau mengganti PV di tengah iterasi EM.
3. **Simpan seluruh keluaran dari tiap model MERF ke-$l$:**
   - Prediksi *out-of-sample* $\hat{y}_{ij}^{(l)}$ pada tiap sekolah uji.
   - Metrik kinerja $\text{RMSE}^{(l)}$, $\text{MAE}^{(l)}$, dan $R^{2(l)}$.
   - Komponen ragam $\hat{\mathbf{D}}^{(l)}$, $\hat{\sigma}^{2(l)}$, dan $\text{ICC}^{(l)}$ = $\hat{\tau}^{2(l)} / (\hat{\tau}^{2(l)} + \hat{\sigma}^{2(l)})$.
   - Prediksi *random effects* BLUP $\hat{\mathbf{b}}_i^{(l)}$ dan skor *variable importance* $\text{VI}_j^{(l)}$.
4. **Gabungkan (*pool*) keluaran lintas 10 PV secara terpisah dari variasi *split*:**
   - **Estimasi titik gabungan:** hitung rata-rata lintas 10 PV ($\bar{Q}_{10} = \frac{1}{10}\sum_{l=1}^{10} Q^{(l)}$) untuk prediksi $\bar{\hat{y}}_{ij}$, komponen ragam $\bar{\hat{\mathbf{D}}}, \bar{\hat{\sigma}}^2$, ICC, metrik evaluasi, dan *variable importance* (sehingga peringkat prediktor pun dapat diperiksa kestabilannya lintas 10 PV).
   - **Pelaporan ketidakpastian (Opsi A):** laporkan dua komponen variabilitas secara transparan, yaitu (a) **keragaman antar-PV** ($B_{10}$ dan $\sqrt{(1 + \frac{1}{10}) B_{10}}$ atau simpangan baku antar-PV serta rentang min–maks) sebagai ukuran ketidakpastian pengukuran laten, dan (b) **variasi antar *school-grouped split*** (simpangan baku atau rentang lintas lipatan) sebagai ukuran ketidakpastian prediksi terhadap sekolah baru.
   - **Perbandingan terhadap HLM:** selisih $\Delta\text{MAE}$, $\Delta\text{RMSE}$, dan $\Delta R^2$ dilaporkan secara **deskriptif**, bukan melalui uji signifikansi formal ($t$ atau $D_2$), karena ketiadaan BRR-Fay (`ref/SCOPE.md`).

---

### 4. Contoh Numerik Mini (Terverifikasi `latihan/verify_modul5.py`)

**Bagian A: dekomposisi $\operatorname{Var}_{\text{BRR}} + \operatorname{MVar}$ dan $\text{Deff}_4$ pada skema resmi PISA 2025**

Misalkan suatu statistik populasi pada skala sains memiliki ragam sampling kompleks $\operatorname{Var}_{\text{BRR}}(r) = 12{,}50$ dan ragam imputasi $\operatorname{MVar}(r) = (1 + 1/10) B_{10} = 1{,}80$.

Rumus simbolik umum (`oecd-2026-pisa2025-tr-draft`, Bab 14, PDF hlm. 71 sampai 72):
$$\operatorname{Var}_{\text{total}}(r) = \operatorname{Var}_{\text{BRR}}(r) + \operatorname{MVar}(r), \qquad \text{Deff}_4(r) = \frac{\operatorname{Var}_{\text{total}}(r)}{\operatorname{Var}_{\text{BRR}}(r)}$$

Substitusi angka:
$$\operatorname{Var}_{\text{total}}(r) = 12{,}50 + 1{,}80 = 14{,}30, \qquad \text{SE}_{\text{total}}(r) = \sqrt{14{,}30} = 3{,}7815$$
$$\text{Deff}_4(r) = \frac{14{,}30}{12{,}50} = 1{,}1440$$

Artinya, ragam imputasi PV menyumbang $1{,}80 / 14{,}30 = 12{,}59\%$ dari total ragam (dan memperbesar ragam total sebesar `14,40%` dibandingkan seandainya skor dianggap tanpa galat pengukuran).

**Bagian B: *pooling* 10 PV pada metrik `RMSE` dan `ICC` model MERF (Opsi A)**

Misalkan 10 model MERF terpisah (satu per `PV1SCIE`–`PV10SCIE`) menghasilkan nilai berikut:

- $\text{RMSE}^{(l)}$: `(58,2; 59,1; 58,6; 59,4; 58,0; 58,9; 59,0; 58,4; 58,7; 58,7)`
- $\text{ICC}^{(l)}$: `(0,198; 0,205; 0,201; 0,209; 0,196; 0,204; 0,203; 0,200; 0,202; 0,202)`

*(Di sini tanda titik koma pada deret angka di atas hanya pemisah elemen vektor agar tidak tertukar dengan koma desimal Indonesia.)*

Rumus simbolik umum untuk rata-rata dan ragam antar-PV ($m = 10$):
$$\bar{Q}_{10} = \frac{1}{10}\sum_{l=1}^{10} Q^{(l)}, \qquad B_{10} = \frac{1}{10 - 1}\sum_{l=1}^{10} \left(Q^{(l)} - \bar{Q}_{10}\right)^2$$

Hasil terverifikasi:
- **RMSE:** rata-rata gabungan $\overline{\text{RMSE}} = 58{,}700$ poin, simpangan baku antar-PV $\sqrt{B_{10}} = 0{,}424$ poin ($B_{10} = 0{,}1800$, $(1 + \frac{1}{10}) B_{10} = 0{,}1980$, rentang `58,0` sampai `59,4` poin).
- **ICC:** rata-rata gabungan $\overline{\text{ICC}} = 0{,}2020$, simpangan baku antar-PV $\sqrt{B_{10}} = 0{,}0037$ (rentang `0,196` sampai `0,209`).

Dengan pelaporan seperti ini, apabila kelak selisih RMSE antara dua spesifikasi model (misalnya `W0` vs `W3`, atau MERF vs HLM) hanya `0,18` poin sementara simpangan baku antar-PV sudah `0,424` poin, pembaca langsung melihat bahwa selisih tersebut lebih kecil daripada ketidakpastian pengukuran PV sendiri!

---

### 5. Koneksi ke Skripsi PISA 2025

1. **Integrasi penuh lintas modul (Modul 4 + 5 + 6):** pada Tahap 4 skripsi, satu analisis lengkap pada satu spesifikasi bobot (misalnya `W3`: *Scaled Weights: Cluster* pada level 1 dan `W_NRASCHBWT` pada level 2) dijalankan sebanyak $10$ kali secara independen (`PV1SCIE` sampai `PV10SCIE`). Masing-masing model menjalankan algoritma EM berbobot (Modul 6.4) sampai kriteria $\text{GLL}_w$ konvergen, lalu seluruh prediksi, metrik, komponen ragam, dan *variable importance* digabung lintas $10$ PV dengan prinsip Modul 5.
2. **Kejujuran batas klaim pada Bab 1, Bab 3, dan sidang:** tulis dengan tegas bahwa integrasi *pooling* 10 PV dan bobot dua level ditujukan pada **tahap estimasi titik** MERF (fixed part, BLUP, dan komponen ragam) serta kuantifikasi ragam antar-PV dan antar *split*, **bukan** galat baku berbasis desain (`80 BRR-Fay` tidak dijalankan sesuai Opsi A).
3. **Catatan kehati-hatian terhadap `nguyen-kelley-2018`:** bila mengutip `nguyen-kelley-2018` (PDF hlm. 2 sampai 4) untuk membandingkan `WeMix` dengan `EdSurvey`, perhatikan bahwa Tabel 1 (PDF hlm. 4) memuat salah cetak `"Method A for level 2; no scaling for level 2"`, sedangkan uraian metodenya di PDF hlm. 2 benar: *Method A* untuk bobot level-1 dan tanpa penskalaan untuk level lebih tinggi.

---

### Latihan Cek Pemahaman

1. **Konseptual:** seorang penguji bertanya saat sidang: *"Mengapa Anda tidak menggabungkan sepuluh `PV1SCIE`–`PV10SCIE` dengan menghitung rata-ratanya dulu supaya waktu komputasi MERF Anda turun 10 kali lipat?"* Susun jawaban singkat namun tajam dalam 3 kalimat memakai argumen Modul 5.2, 5.3, dan 5.4!
2. **Hitung kecil:** pada suatu pemodelan dengan 10 PV dan 80 BRR-Fay di PISA 2025, diperoleh $\operatorname{Var}_{\text{BRR}} = 8{,}00$ dan ragam antar-PV $B_{10} = 2{,}00$. Hitunglah $\operatorname{MVar} = (1 + 1/10) B_{10}$, ragam total $\operatorname{Var}_{\text{total}}$, galat baku total, dan nilai $\text{Deff}_4$!
