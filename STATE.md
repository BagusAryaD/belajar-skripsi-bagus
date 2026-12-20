# STATE.md: Progres Belajar Metodologi MERF / PISA 2025

## Setup awal

- [x] Folder `Belajar/` berada di `D:\Documents\Kuliah\00. Skripsi\Belajar\`.
- [x] Junction `ref/` terverifikasi aktif menunjuk ke `D:\Documents\Kuliah\00. Skripsi\Referensi\`.
- [x] Skrip `init-ref.ps1` sudah dihapus setelah junction `ref/` terverifikasi aktif.

## Progres modul

| Modul | Topik | Status | Sumber utama | Catatan |
|---|---|---|---|---|
| 0 | Penyegaran Fondasi (OLS/GLS, Normal Multivariat, MLE) | tuntas (Subtopik 0.1 dan 0.2 selesai beserta pembahasan latihan) | `demidenko-2013` (pendamping) | Ditambahkan sesuai hasil asesmen baseline |
| 1 | LMM, Komponen Ragam, dan BLUP | tuntas (Subtopik 1.1–1.4 selesai beserta pembahasan latihan) | `demidenko-2013` | Selesai utuh dengan `demidenko-2013`; terminologi ICC & *design effect* di 1.2 didampingi `snijders-2012` |
| 2 | Algoritma EM pada LMM | sedang berjalan (Subtopik 2.1 tuntas; lanjut ke Subtopik 2.2) | `demidenko-2013` (+ `hajjem-2011`, `wu-2010`) | Keputusan sumber hulu: lanjut memakai `demidenko-2013` (Bab 2 Bagian 2.12) sebagai sumber utama, didampingi `hajjem-2011` dan `wu-2010` |
| 3 | CART, *Random Forest*, OOB, `sample_weight` | belum dimulai | `breiman-2001` (+ `hastie-2009`) | Bedakan kriteria regresi (MSE) vs klasifikasi (Gini), kenalkan OOB dari nol, konfirmasi sumber hulu CART (Breiman et al. 1984) sebelum mulai |
| 4 | MERT, RE-EM *Tree*, dan MERF | belum dimulai | `hajjem-2014` (`hajjem-2011`, `sela-2012`) | Sumber primer lengkap di `ref/` |
| 5 | *Plausible Values* dan *Rubin's Rules* | belum dimulai | sementara `huang-2024-pv` | Konfirmasi sumber hulu (Rubin 1987 / von Davier et al. 2009) sebelum mulai |
| 6 | Bobot Sampling Dua Level & MERF | belum dimulai | sementara `mang-2021`, `nguyen-kelley-2018` | Konfirmasi sumber hulu (Pfeffermann et al. 1998 / Rabe-Hesketh & Skrondal 2006) sebelum mulai |

## Hasil asesmen baseline (awal sesi)

- **Sudah ada:** R base prosedural (`r-style-bagus`), aljabar dasar OLS $\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}$, intuisi *bootstrap*, intuisi sifat laten PV, dan intuisi *sampling weights*.
- **Perlu dibangun/disegarkan:** akibat korelasi galat pada OLS vs GLS, distribusi normal multivariat dan MLE, beda *fixed effects* (dummy) vs *random effects*, algoritma EM (dari nol), kriteria *split* CART regresi dan OOB (dari nol).

## Pertanyaan terbuka / konsep yang perlu diperdalam

- Beda memodelkan sekolah sebagai *fixed effects* (variabel dummy) vs *random effects* (sudah terjawab tuntas di Modul 1 Subtopik 1.1).

## Langkah berikutnya

1. Mulai **Modul 2, Subtopik 2.2**: penurunan lengkap E-step, yaitu ekspektasi bersyarat $\mathbb{E}[\mathbf{b}_i \mid \mathbf{y}_i]$, kovarians bersyarat $\operatorname{Cov}(\mathbf{b}_i \mid \mathbf{y}_i)$, dan ekspektasi bentuk kuadratik $\mathbb{E}[\mathbf{b}_i\mathbf{b}_i^\top \mid \mathbf{y}_i]$ serta $\mathbb{E}[\boldsymbol{\epsilon}_i^\top \boldsymbol{\epsilon}_i \mid \mathbf{y}_i]$.
2. Setelah Subtopik 2.2 tuntas, lanjut ke **Subtopik 2.3** (penurunan M-step dan arti suku koreksi *trace* pada $\hat{\sigma}^2_{(r)}$ dan $\hat{\mathbf{D}}_{(r)}$).
