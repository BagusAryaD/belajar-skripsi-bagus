# STATE.md: Progres Belajar Metodologi MERF / PISA 2025

## Setup awal

- [x] Folder `Belajar/` berada di `D:\Documents\Kuliah\00. Skripsi\Belajar\`.
- [x] Junction `ref/` terverifikasi aktif menunjuk ke `D:\Documents\Kuliah\00. Skripsi\Referensi\`.
- [x] Skrip `init-ref.ps1` sudah dihapus setelah junction `ref/` terverifikasi aktif.

## Progres modul

| Modul | Topik | Status | Sumber utama | Catatan |
|---|---|---|---|---|
| 0 | Penyegaran Fondasi (OLS/GLS, Normal Multivariat, MLE) | tuntas (Subtopik 0.1–0.2 + rangkuman `99-rangkuman-modul-0`) | `demidenko-2013` (pendamping) | Ditambahkan sesuai hasil asesmen baseline |
| 1 | LMM, Komponen Ragam, dan BLUP | tuntas (Subtopik 1.1–1.4 + rangkuman `99-rangkuman-modul-1`) | `demidenko-2013` | Selesai utuh dengan `demidenko-2013`; terminologi ICC & *design effect* di 1.2 didampingi `snijders-2012` |
| 2 | Algoritma EM pada LMM | tuntas (Subtopik 2.1–2.4 + rangkuman `99-rangkuman-modul-2`) | `demidenko-2013` (+ `hajjem-2011`, `wu-2010`) | Selesai utuh dengan `demidenko-2013` (Bab 2 Bagian 2.12 & 2.15.5), didampingi `hajjem-2011`, `hajjem-2014`, dan `wu-2010` |
| 3 | CART, *Random Forest*, OOB, `sample_weight` | tuntas (Subtopik 3.1–3.4 + rangkuman `99-rangkuman-modul-3`) | `breiman-2001` (+ `hastie-2009`) | Keputusan sumber hulu: langsung lanjut memakai `hastie-2009` (CART regresi) + `breiman-2001` (RF) tanpa menambah Breiman et al. (1984) |
| 4 | MERT, RE-EM *Tree*, dan MERF | tuntas (Subtopik 4.1–4.4 + rangkuman `99-rangkuman-modul-4`) | `hajjem-2014` (`hajjem-2011`, `sela-2012`) | Selesai utuh dari 100% sumber primer di `ref/`, termasuk audit `hajjem-2014` OOB vs `manifoldai/merf` |
| 5 | *Plausible Values* dan *Rubin's Rules* | belum dimulai | sementara `huang-2024-pv` | Konfirmasi sumber hulu (Rubin 1987 / von Davier et al. 2009) sebelum mulai |
| 6 | Bobot Sampling Dua Level & MERF | sedang berjalan (Subtopik 6.1 tuntas; Subtopik 6.2 disusun, menunggu jawaban latihan) | `pfeffermann-1998`, `rabe-hesketh-2006` (+ `mang-2021`, `nguyen-kelley-2018`) | Modul 6 didahulukan sebelum Modul 5; sumber hulu 100% lengkap di `ref/` |

## Hasil asesmen baseline (awal sesi)

- **Sudah ada:** R base prosedural (`r-style-bagus`), aljabar dasar OLS $\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}$, intuisi *bootstrap*, intuisi sifat laten PV, dan intuisi *sampling weights*.
- **Perlu dibangun/disegarkan:** akibat korelasi galat pada OLS vs GLS, distribusi normal multivariat dan MLE, beda *fixed effects* (dummy) vs *random effects*, algoritma EM (dari nol), kriteria *split* CART regresi dan OOB (dari nol).

## Pertanyaan terbuka / konsep yang perlu diperdalam

- Beda memodelkan sekolah sebagai *fixed effects* (variabel dummy) vs *random effects* (sudah terjawab tuntas di Modul 1 Subtopik 1.1).

## Langkah berikutnya

1. Mulai **Subtopik 6.2**: mengapa `W_FSTUWT` mentah salah pada model multilevel dua level, ukuran klaster semu (*apparent cluster size*), serta penskalaan bobot *Scaled Weights: Cluster* (Metode 1) vs *ECluster* (Metode 2) dari `pfeffermann-1998`, `rabe-hesketh-2006`, dan `mang-2021`.
2. Setelah Modul 6 tuntas, lanjut ke **Modul 5** (*Plausible Values* dan *Rubin's Rules*) diawali konfirmasi sumber hulu (Rubin 1987, Mislevy 1991, von Davier dkk. 2009).
