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
| 3 | CART, *Random Forest*, OOB, `sample_weight` | berjalan (Subtopik 3.1–3.3 tuntas, 3.4 ditulis menunggu latihan) | `breiman-2001` (+ `hastie-2009`) | Keputusan sumber hulu: langsung lanjut memakai `hastie-2009` (CART regresi) + `breiman-2001` (RF) tanpa menambah Breiman et al. (1984) |
| 4 | MERT, RE-EM *Tree*, dan MERF | belum dimulai | `hajjem-2014` (`hajjem-2011`, `sela-2012`) | Sumber primer lengkap di `ref/` |
| 5 | *Plausible Values* dan *Rubin's Rules* | belum dimulai | sementara `huang-2024-pv` | Konfirmasi sumber hulu (Rubin 1987 / von Davier et al. 2009) sebelum mulai |
| 6 | Bobot Sampling Dua Level & MERF | belum dimulai | sementara `mang-2021`, `nguyen-kelley-2018` | Konfirmasi sumber hulu (Pfeffermann et al. 1998 / Rabe-Hesketh & Skrondal 2006) sebelum mulai |

## Hasil asesmen baseline (awal sesi)

- **Sudah ada:** R base prosedural (`r-style-bagus`), aljabar dasar OLS $\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top \mathbf{y}$, intuisi *bootstrap*, intuisi sifat laten PV, dan intuisi *sampling weights*.
- **Perlu dibangun/disegarkan:** akibat korelasi galat pada OLS vs GLS, distribusi normal multivariat dan MLE, beda *fixed effects* (dummy) vs *random effects*, algoritma EM (dari nol), kriteria *split* CART regresi dan OOB (dari nol).

## Pertanyaan terbuka / konsep yang perlu diperdalam

- Beda memodelkan sekolah sebagai *fixed effects* (variabel dummy) vs *random effects* (sudah terjawab tuntas di Modul 1 Subtopik 1.1).

## Langkah berikutnya

1. Bahas jawaban latihan **Modul 3, Subtopik 3.4** (`materi/03-cart-rf-oob-sample-weight/04-variable-importance-dan-sample-weight.md`) dan arsipkan pembahasannya ke file materi.
2. Buat rangkuman *Key Takeaways* penutup Modul 3 (`materi/03-cart-rf-oob-sample-weight/99-rangkuman-modul-3.md` dan `.pdf`), lalu lanjut ke **Modul 4** (MERT, RE-EM *Tree*, dan MERF dari `hajjem-2011`, `sela-2012`, `hajjem-2014`).
