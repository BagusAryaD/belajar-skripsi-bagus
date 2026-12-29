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
| 5 | *Plausible Values* dan *Rubin's Rules* | sedang berjalan (5.1–5.4 disusun, menunggu diskusi & latihan) | `rubin-1987`, `von-davier-2009`, `oecd-2024-pisa2022-tr` (+ `huang-2024-pv`, `oecd-2026-pisa2025-tr-draft`, `nguyen-kelley-2018`) | Sumber hulu Rubin (1987) & von Davier dkk. (2009) tersedia di root sementara (`Donald B. Rubin_1987.pdf`, `IERI_Monograph_Volume_02_Chapter_01.pdf`, akan dipindah user ke `Referensi/`) |
| 6 | Bobot Sampling Dua Level & MERF | ditunda sementara (Subtopik 6.1 tuntas; 6.2–6.5 disusun, menunggu diskusi & latihan) | `pfeffermann-1998`, `rabe-hesketh-2006` (+ `mang-2021`, `nguyen-kelley-2018`) | Modul 6 diparkir sementara atas permintaan pengguna agar fokus menuntaskan Modul 5 terlebih dahulu |

## Hasil asesmen baseline (awal sesi)

- **Sudah ada:** R base prosedural (`r-style-bagus`), aljabar dasar OLS $\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}$, intuisi *bootstrap*, intuisi sifat laten PV, dan intuisi *sampling weights*.
- **Perlu dibangun/disegarkan:** akibat korelasi galat pada OLS vs GLS, distribusi normal multivariat dan MLE, beda *fixed effects* (dummy) vs *random effects*, algoritma EM (dari nol), kriteria *split* CART regresi dan OOB (dari nol).

## Pertanyaan terbuka / konsep yang perlu diperdalam

- Beda memodelkan sekolah sebagai *fixed effects* (variabel dummy) vs *random effects* (sudah terjawab tuntas di Modul 1 Subtopik 1.1).

## Langkah berikutnya

1. Diskusi dan cek pemahaman **Subtopik 5.1, 5.2, 5.3, dan 5.4**, lalu tutup Modul 5 dengan `99-rangkuman-modul-5.md` & `.pdf`.
2. Catatan sumber hulu Modul 5: pindahkan `Donald B. Rubin_1987.pdf` dan `IERI_Monograph_Volume_02_Chapter_01.pdf` ke `Referensi/` (lalu rebuild peta pustaka bila ingin diindeks sebagai `rubin-1987` dan `von-davier-2009`).
3. Setelah Modul 5 tuntas, lanjutkan kembali diskusi **Subtopik 6.2, 6.3, 6.4, dan 6.5** lalu tutup Modul 6 dengan `99-rangkuman-modul-6.md` & `.pdf`.
