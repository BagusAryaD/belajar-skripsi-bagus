# Modul 5.3: Penurunan Matematis Rubin's Rules

## Subtopik 5.3: Penurunan $\bar{Q}_m$, $\bar{U}_m$, $B_m$, Faktor $(1 + m^{-1})$, $T_m$, dan Derajat Kebebasan $\nu$

**Sumber primer utama:** `rubin-1987` (file lokal: `Donald B. Rubin_1987.pdf`, Bab 3 Bagian 3.1 dan 3.3, PDF hlm. 102 sampai 104 dan 111 sampai 120, tercetak hlm. 75 sampai 77 dan 84 sampai 93).
**Sumber pendamping:** `oecd-2024-pisa2022-tr` (Bab 11, `Formula 11.11` sampai `11.12`, PDF hlm. 228, tercetak hlm. 226), `huang-2024-pv` (PDF hlm. 5 sampai 6), dan `wu-2010` (Bagian 3.5, PDF hlm. 131 sampai 132).

---

### 1. Notasi dan Definisi Formal *Rubin's Rules*

Misalkan $Q$ adalah parameter populasi yang ingin diestimasi (misalnya koefisien kemiringan `ESCS`, intersep sekolah, atau rata-rata skor sains nasional). Berdasarkan `rubin-1987` (Bab 3 Bagian 3.1, PDF hlm. 102 sampai 103, tercetak hlm. 75 sampai 76), dari $m$ set data lengkap hasil imputasi (*plausible values* $l = 1, \dots, m$), analisis yang sama dijalankan sebanyak $m$ kali untuk memperoleh pasangan dugaan titik dan ragam dalam imputasi:

$$\left(\hat{Q}_{*1}, U_{*1}\right), \, \left(\hat{Q}_{*2}, U_{*2}\right), \, \dots, \, \left(\hat{Q}_{*m}, U_{*m}\right)$$

*(Pada analisis PISA, $m = 10$ karena tersedia sepuluh kolom PV. Kita memakai simbol $m$ mengikuti notasi asli `rubin-1987`, sedangkan di konteks jumlah sekolah pada Modul 1 sampai 4 dan 6 kita membedakannya lewat konteks atau simbol $M$.)*

Kelima rumus utama *Rubin's rules* menurut `rubin-1987` (`eq. 3.1.2` sampai `3.1.5`, PDF hlm. 103) adalah:

1. **Rata-rata dugaan titik (*pooled estimate*):**
   $$\bar{Q}_m = \frac{1}{m} \sum_{l=1}^{m} \hat{Q}_{*l}$$
2. **Ragam dalam imputasi (*within-imputation variance*):**
   $$\bar{U}_m = \frac{1}{m} \sum_{l=1}^{m} U_{*l}$$
3. **Ragam antar-imputasi (*between-imputation variance*):**
   - Bentuk skalar ($Q \in \mathbb{R}$):
     $$B_m = \frac{1}{m - 1} \sum_{l=1}^{m} \left(\hat{Q}_{*l} - \bar{Q}_m\right)^2$$
   - Bentuk vektor kolom ($\hat{Q}_{*l}, \bar{Q}_m \in \mathbb{R}^{p \times 1}$):
     $$\mathbf{B}_m = \frac{1}{m - 1} \sum_{l=1}^{m} \left(\hat{\mathbf{Q}}_{*l} - \bar{\mathbf{Q}}_m\right)\left(\hat{\mathbf{Q}}_{*l} - \bar{\mathbf{Q}}_m\right)^\top \in \mathbb{R}^{p \times p}$$
     *(Catatan notasi: pada `rubin-1987`, `eq. 3.1.4`, vektor $\hat{Q}_{*l}$ ditulis sebagai vektor baris sehingga urutan transposnya tampak terbalik, yaitu $(\hat{Q}_{*l} - \bar{Q}_m)^\top (\hat{Q}_{*l} - \bar{Q}_m)$. Mengikuti konvensi vektor kolom di seluruh modul ini, outer product yang menghasilkan matriks kovarians $p \times p$ ditulis $\mathbf{d}_l \mathbf{d}_l^\top$.)*
4. **Ragam total (*total variance*):**
   $$T_m = \bar{U}_m + \left(1 + m^{-1}\right) B_m = \bar{U}_m + B_m + \frac{1}{m} B_m$$
   sehingga galat baku gabungan adalah $\text{SE}_m = \sqrt{T_m}$.
5. **Besaran turunan untuk inferensi skalar (`rubin-1987`, `eq. 3.1.6` sampai `3.1.10`, PDF hlm. 104):**
   - Kenaikan ragam relatif akibat informasi hilang (*relative increase in variance*, $r_m$):
     $$r_m = \frac{(1 + m^{-1}) B_m}{\bar{U}_m}$$
   - Derajat kebebasan distribusi referensi $t_\nu$ (*degrees of freedom*, $\nu$):
     $$\nu = (m - 1)\left(1 + r_m^{-1}\right)^2 = (m - 1)\left(1 + \frac{m \bar{U}_m}{(m + 1) B_m}\right)^2$$
   - Selang kepercayaan $100(1 - \alpha)\%$ dan statistik uji $H_0: Q = Q_0$:
     $$\bar{Q}_m \pm t_\nu(\alpha / 2) \, T_m^{1/2}, \qquad F_{1,\nu} \sim \frac{(Q_0 - \bar{Q}_m)^2}{T_m} = t_\nu^2$$
   - Fraksi informasi yang hilang (*fraction of missing information*, $\gamma_m$):
     $$\gamma_m = \frac{r_m + 2 / (\nu + 3)}{r_m + 1}$$

#### Ilustrasi Eksplisit Bentuk Vektor dan Matriks ($\hat{\mathbf{Q}}_{*l}$ dan $\mathbf{B}_m$)

Misalkan kita menggabungkan $p = 2$ parameter LMM secara serentak (intersep $\beta_0$ dan koefisien `ESCS` $\beta_1$) dari $m = 3$ set PV:

$$\hat{\mathbf{Q}}_{*1} = \begin{bmatrix} 400 \\ 28 \end{bmatrix}, \quad \hat{\mathbf{Q}}_{*2} = \begin{bmatrix} 403 \\ 30 \end{bmatrix}, \quad \hat{\mathbf{Q}}_{*3} = \begin{bmatrix} 397 \\ 29 \end{bmatrix}, \qquad \bar{\mathbf{Q}}_3 = \begin{bmatrix} 400 \\ 29 \end{bmatrix} \in \mathbb{R}^{2 \times 1}$$

Vektor simpangan $\mathbf{d}_l = \hat{\mathbf{Q}}_{*l} - \bar{\mathbf{Q}}_3$ adalah $\mathbf{d}_1 = (0, -1)^\top$, $\mathbf{d}_2 = (3, 1)^\top$, dan $\mathbf{d}_3 = (-3, 0)^\top$. Maka matriks $\mathbf{B}_3$ berukuran $2 \times 2$ adalah:

$$\begin{aligned}
\mathbf{B}_3 &= \frac{1}{3 - 1}\left( \begin{bmatrix} 0 \\ -1 \end{bmatrix}\begin{bmatrix} 0 & -1 \end{bmatrix} + \begin{bmatrix} 3 \\ 1 \end{bmatrix}\begin{bmatrix} 3 & 1 \end{bmatrix} + \begin{bmatrix} -3 \\ 0 \end{bmatrix}\begin{bmatrix} -3 & 0 \end{bmatrix} \right) \\
&= \frac{1}{2}\left( \begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix} + \begin{bmatrix} 9 & 3 \\ 3 & 1 \end{bmatrix} + \begin{bmatrix} 9 & 0 \\ 0 & 0 \end{bmatrix} \right) = \frac{1}{2}\begin{bmatrix} 18 & 3 \\ 3 & 2 \end{bmatrix} = \begin{bmatrix} 9{,}0 & 1{,}5 \\ 1{,}5 & 1{,}0 \end{bmatrix}
\end{aligned}$$

**Asal-usul sifat matriks $\mathbf{B}_m$:** setiap suku $\mathbf{d}_l \mathbf{d}_l^\top$ simetris karena $(\mathbf{d}_l \mathbf{d}_l^\top)^\top = (\mathbf{d}_l^\top)^\top \mathbf{d}_l^\top = \mathbf{d}_l \mathbf{d}_l^\top$, dan untuk setiap vektor $\mathbf{c} \in \mathbb{R}^{p \times 1}$ berlaku $\mathbf{c}^\top \mathbf{d}_l \mathbf{d}_l^\top \mathbf{c} = (\mathbf{c}^\top \mathbf{d}_l)^2 \ge 0$. Oleh sebab itu, $\mathbf{B}_m$ selalu **simetris semi-definit positif** (bisa tidak berperingkat penuh jika $m - 1 < p$, namun kedua nilai eigen contoh di atas positif, yaitu $0{,}728$ dan $9{,}272$). Ketika dijumlahkan dengan $\bar{\mathbf{U}}_m$ yang definit positif, matriks ragam total $\mathbf{T}_m = \bar{\mathbf{U}}_m + (1 + m^{-1})\mathbf{B}_m$ dijamin **simetris definit positif** sehingga $\mathbf{T}_m^{-1}$ selalu ada.

---

### 2. Penurunan Matematis Bagian 1: Mengapa Muncul Faktor $(1 + m^{-1})$?

Misalkan data teramati dilambangkan $Y_{\text{obs}} = (\mathbf{X}, \mathbf{Y})$ dan data yang hilang (kemampuan laten $\boldsymbol{\theta}$) dilambangkan $Y_{\text{mis}}$. Bayangkan kita memiliki jumlah imputasi tak terhingga ($m \to \infty$), sehingga dari distribusi posterior $p(Y_{\text{mis}} \mid Y_{\text{obs}})$ diperoleh:

$$\bar{Q}_\infty = \mathbb{E}\!\left[\hat{Q} \mid Y_{\text{obs}}\right], \qquad \bar{U}_\infty = \mathbb{E}\!\left[U \mid Y_{\text{obs}}\right], \qquad B_\infty = \operatorname{Var}\!\left(\hat{Q} \mid Y_{\text{obs}}\right)$$

#### Langkah 1: distribusi posterior $Q$ jika $m = \infty$ (`rubin-1987`, Bab 3 Bagian 3.2, PDF hlm. 111 sampai 112)

Dengan memakai hukum ekspektasi total (*law of iterated expectation*) dan hukum ragam total (*law of total variance*), dengan kondisi lengkap $(Y_{\text{obs}}, Y_{\text{mis}})$ menghasilkan $\mathbb{E}[Q \mid Y_{\text{obs}}, Y_{\text{mis}}] = \hat{Q}$ dan $\operatorname{Var}(Q \mid Y_{\text{obs}}, Y_{\text{mis}}) = U$:

$$\begin{aligned}
\mathbb{E}[Q \mid Y_{\text{obs}}] &= \mathbb{E}\!\left[\mathbb{E}[Q \mid Y_{\text{obs}}, Y_{\text{mis}}] \mid Y_{\text{obs}}\right] = \mathbb{E}[\hat{Q} \mid Y_{\text{obs}}] = \bar{Q}_\infty \\
&\quad \text{[sifat: hukum ekspektasi total, } \mathbb{E}[A \mid C] = \mathbb{E}[\mathbb{E}[A \mid B, C] \mid C]\text{]}
\end{aligned}$$

$$\begin{aligned}
\operatorname{Var}(Q \mid Y_{\text{obs}}) &= \mathbb{E}\!\left[\operatorname{Var}(Q \mid Y_{\text{obs}}, Y_{\text{mis}}) \mid Y_{\text{obs}}\right] + \operatorname{Var}\!\left(\mathbb{E}[Q \mid Y_{\text{obs}}, Y_{\text{mis}}] \mid Y_{\text{obs}}\right) \\
&\quad \text{[sifat: hukum ragam total bersyarat pada } Y_{\text{obs}}\text{]} \\
&= \mathbb{E}[U \mid Y_{\text{obs}}] + \operatorname{Var}(\hat{Q} \mid Y_{\text{obs}}) = \bar{U}_\infty + B_\infty
\end{aligned}$$

Dengan aproksimasi normal asimtotik, diperoleh $(Q \mid Y_{\text{obs}}) \sim N(\bar{Q}_\infty, \, \bar{U}_\infty + B_\infty)$.

#### Langkah 2: koreksi akibat jumlah imputasi berhingga $m$ (`rubin-1987`, Bab 3 Bagian 3.3, `eq. 3.3.6`–`3.3.7`, PDF hlm. 117)

Pada praktik nyata, kita tidak mengetahui $\bar{Q}_\infty$, melainkan hanya memiliki rata-rata sampel $\bar{Q}_m = \frac{1}{m}\sum_{l=1}^{m} \hat{Q}_{*l}$ dari $m$ tarikan *independent and identically distributed* (i.i.d.) dengan rataan $\bar{Q}_\infty$ dan ragam $B_\infty$. Secara bersyarat pada $(\bar{Q}_\infty, B_\infty)$, distribusi sampel $\bar{Q}_m$ adalah:

$$\bar{Q}_m \mid (\bar{Q}_\infty, B_\infty) \sim N\!\left(\bar{Q}_\infty, \, \frac{B_\infty}{m}\right)$$

Dengan prior datar (*flat prior*) pada $\bar{Q}_\infty$, distribusi posterior $\bar{Q}_\infty$ bersyarat pada kumpulan hasil imputasi $\mathbf{S}_m = \{(\hat{Q}_{*l}, U_{*l})\}_{l=1}^{m}$ dan $B_\infty$ bersifat simetris:

$$\bar{Q}_\infty \mid (\mathbf{S}_m, B_\infty) \sim N\!\left(\bar{Q}_m, \, \frac{B_\infty}{m}\right)$$

Sekarang dekomposisikan selisih $(Q - \bar{Q}_m)$ menjadi dua suku:

$$Q - \bar{Q}_m = \underbrace{(Q - \bar{Q}_\infty)}_{\text{ketidakpastian saat } m = \infty} + \underbrace{(\bar{Q}_\infty - \bar{Q}_m)}_{\text{galat Monte Carlo akibat } m \text{ berhingga}}$$

Karena $Q$ hanya bergantung pada $(\bar{Q}_\infty, \bar{U}_\infty, B_\infty)$ dan tidak lagi bergantung pada realisasi acak imputasi $\mathbf{S}_m$ setelah $\bar{Q}_\infty$ diketahui, kedua suku di atas **saling independen bersyarat** pada $(\mathbf{S}_m, B_\infty)$. Oleh sebab itu, ragamnya langsung dijumlahkan:

$$\begin{aligned}
\operatorname{Var}(Q \mid \mathbf{S}_m, B_\infty) &= \operatorname{Var}(Q - \bar{Q}_\infty \mid \bar{Q}_\infty, \bar{U}_m, B_\infty) + \operatorname{Var}(\bar{Q}_\infty - \bar{Q}_m \mid \mathbf{S}_m, B_\infty) \\
&\quad \text{[sifat: ragam penjumlahan dua variabel independen, } \operatorname{Var}(A + B) = \operatorname{Var}(A) + \operatorname{Var}(B)\text{]} \\
&= \left(\bar{U}_m + B_\infty\right) + \frac{B_\infty}{m} \\
&= \bar{U}_m + \left(1 + m^{-1}\right) B_\infty
\end{aligned}$$

*(Dengan mengganti $\bar{U}_\infty$ oleh $\bar{U}_m$ karena keragaman $U_{*l}$ antar-tarikan biasanya sangat kecil dibanding $B_\infty$.)* Persamaan inilah yang tercetak sebagai `eq. (3.3.7)` di `rubin-1987` (PDF hlm. 117, tercetak hlm. 90). Faktor $\mathbf{m^{-1} B_\infty}$ secara harfiah adalah **ragam Monte Carlo tambahan** karena kita hanya menarik $m$ buah PV, bukan tak terhingga buah PV.

---

### 3. Penurunan Matematis Bagian 2: Aproksimasi Derajat Kebebasan $\nu$ (`Approximation 3.1`)

Karena $B_\infty$ juga tidak diketahui, kita harus menggantinya dengan penduga tak bias sampel $B_m = \frac{1}{m-1}\sum_{l=1}^m (\hat{Q}_{*l} - \bar{Q}_m)^2$. Pada `rubin-1987` (`eq. 3.3.8`, PDF hlm. 117), dengan prior $\log(B_\infty) \propto \text{konstan}$, distribusi posterior $B_\infty$ bersyarat pada $\mathbf{S}_m$ memenuhi:

$$X \equiv \frac{(m - 1) B_m}{B_\infty} \,\Big|\, \mathbf{S}_m \sim \chi^2_{m - 1}$$

sehingga $\mathbb{E}[X] = m - 1$ dan $\operatorname{Var}(X) = 2(m - 1)$.

Variabel acak ragam bersyaratnya menjadi:
$$W(X) = \bar{U}_m + (1 + m^{-1}) B_\infty = \bar{U}_m + \frac{(m - 1)(1 + m^{-1}) B_m}{X}$$

Jumlah sebuah konstanta ($\bar{U}_m$) dengan sebuah invers *chi-square* tidak berdistribusi invers *chi-square*, sehingga distribusi posterior marginal $Q \mid \mathbf{S}_m$ berbentuk Behrens-Fisher (`rubin-1987`, PDF hlm. 117). Untuk memperoleh aproksimasi distribusi $t_\nu$ yang praktis, `rubin-1987` (`Approximation 3.1`, PDF hlm. 118 sampai 119, tercetak hlm. 91 sampai 92) mendekati distribusi $W^{-1}$ dengan distribusi berskala $T_m^{-1} \chi^2_\nu / \nu$ dengan cara **mencocokkan dua momen pertama** dari $W^{-1}$:

1. **Identitas momen untuk variabel acak $Y = c \chi^2_\nu$:**
   $$\mathbb{E}[Y] = c\nu, \qquad \operatorname{Var}(Y) = 2c^2\nu \implies \frac{2\left(\mathbb{E}[Y]\right)^2}{\operatorname{Var}(Y)} = \frac{2c^2\nu^2}{2c^2\nu} = \nu$$
2. **Ekspansi Taylor orde pertama (*delta method*) dari $g(X) = [W(X)]^{-1}$ di sekitar $X_0 = \mathbb{E}[X] = m - 1$:**
   - Pada $X_0 = m - 1$, nilai $W(X_0) = \bar{U}_m + (1 + m^{-1}) B_m = T_m$, sehingga $g(X_0) = T_m^{-1}$.
   - Turunan pertama terhadap $X$:
     $$\begin{aligned}
     g'(X) &= -\frac{1}{[W(X)]^2} \cdot \frac{dW}{dX} \\
     &\quad \text{[sifat: aturan rantai, } \frac{d}{dX}(W^{-1}) = -W^{-2} W'\text{]} \\
     &= -\frac{1}{[W(X)]^2} \cdot \left(-\frac{(m - 1)(1 + m^{-1}) B_m}{X^2}\right) \\
     &\quad \text{[sifat: turunan } \frac{d}{dX}(a X^{-1}) = -a X^{-2}\text{]} \\
     &= \frac{(m - 1)(1 + m^{-1}) B_m}{[W(X)]^2 \, X^2}
     \end{aligned}$$
   - Evaluasi di $X_0 = m - 1$ (tempat $W(X_0) = T_m$):
     $$g'(m - 1) = \frac{(m - 1)(1 + m^{-1}) B_m}{T_m^2 (m - 1)^2} = \frac{(1 + m^{-1}) B_m}{(m - 1) T_m^2}$$
3. **Substitusi ekspektasi dan ragam orde pertama ke rumus $\nu$:**
   $$\mathbb{E}[W^{-1}] \approx g(m - 1) = \frac{1}{T_m}$$
   $$\begin{aligned}
   \operatorname{Var}(W^{-1}) &\approx [g'(m - 1)]^2 \operatorname{Var}(X) \\
   &\quad \text{[sifat: } \operatorname{Var}(a + bX) = b^2 \operatorname{Var}(X)\text{]} \\
   &= \frac{\big[(1 + m^{-1}) B_m\big]^2}{(m - 1)^2 T_m^4} \cdot 2(m - 1) = \frac{2\big[(1 + m^{-1}) B_m\big]^2}{(m - 1) T_m^4}
   \end{aligned}$$
   Oleh sebab itu:
   $$\begin{aligned}
   \nu &= \frac{2 \left(\mathbb{E}[W^{-1}]\right)^2}{\operatorname{Var}(W^{-1})} = \frac{2 / T_m^2}{\dfrac{2\big[(1 + m^{-1}) B_m\big]^2}{(m - 1) T_m^4}} \\
   &= (m - 1) \left(\frac{T_m}{(1 + m^{-1}) B_m}\right)^2 = (m - 1) \left(\frac{\bar{U}_m + (1 + m^{-1}) B_m}{(1 + m^{-1}) B_m}\right)^2 \\
   &= (m - 1)\left(1 + \frac{\bar{U}_m}{(1 + m^{-1}) B_m}\right)^2 = (m - 1)\left(1 + r_m^{-1}\right)^2
   \end{aligned}$$

*Perilaku batas:* jika tidak ada keragaman antar-PV ($B_m \to 0$), maka $r_m \to 0$ sehingga $\nu \to \infty$ dan distribusi $t_\nu$ menyusut menjadi distribusi normal baku $N(0, 1)$. Sebaliknya, jika seluruh ketidakpastian berasal dari imputasi ($\bar{U}_m \ll B_m$), maka $r_m \to \infty$ sehingga $\nu \to m - 1$ (hanya $9$ untuk $10$ PV).

> **Peringatan Verifikasi Pustaka dan Catatan Sampel Kecil:**
> 1. Bila membaca `wu-2010` (PDF hlm. 131, `Eq. 3.13`), berhati-hatilah karena teks tercetak menulis $(1 - m^{-1})B$ alih-alih $(1 + m^{-1})B$ (baris di bawahnya benar: $r = (1 + m^{-1})B/W$). Bentuk yang benar terverifikasi langsung pada `rubin-1987` (`eq. 3.1.6`–`3.1.7`, PDF hlm. 104) dan `huang-2024-pv` (PDF hlm. 5). Demikian pula, pada `huang-2024-pv` PDF hlm. 5 simbol $\sum$ terlewat dalam rumus $B_b$.
> 2. Penyesuaian derajat kebebasan sampel kecil (Barnard & Rubin, 1999) digunakan ketika ukuran sampel komplet $\nu_{\text{com}}$ kecil (sehingga $\nu_{\text{adj}} < \nu$). Pada data PISA 2025 Indonesia ($n = 13.250$, $419$ sekolah), nilai $\nu_{\text{com}}$ besar sehingga koreksi sampel kecil hampir tidak mengubah $\nu$ dibandingkan rumus klasik di atas.

---

### 4. Efisiensi Relatif Jumlah PV ($m = 5$ vs $m = 10$)

Rasio ragam total pada $m$ imputasi berhingga terhadap ragam ideal $m = \infty$ ($T_\infty = \bar{U}_\infty + B_\infty$), dengan fraksi informasi hilang sejati $\gamma = B_\infty / T_\infty$, adalah:

$$\frac{T_m}{T_\infty} = \frac{\bar{U}_\infty + B_\infty + m^{-1} B_\infty}{\bar{U}_\infty + B_\infty} = 1 + \frac{\gamma}{m} \implies \text{RE}_{\text{SE}} = \left(1 + \frac{\gamma}{m}\right)^{-1/2}$$

Nilai efisiensi relatif skala galat baku (dalam persen, terverifikasi `latihan/verify_modul5.py`):

| Fraksi informasi hilang ($\gamma$) | $m = 3$ | $m = 5$ | **$m = 10$ (PISA)** | $m = 20$ |
| :---: | :---: | :---: | :---: | :---: |
| `0,10` | `98,37%` | `99,01%` | **`99,50%`** | `99,75%` |
| `0,20` | `96,82%` | `98,06%` | **`99,01%`** | `99,50%` |
| `0,30` | `95,35%` | `97,13%` | **`98,53%`** | `99,26%` |
| `0,50` | `92,58%` | `95,35%` | **`97,59%`** | `98,77%` |
| `0,70` | `90,05%` | `93,66%` | **`96,67%`** | `98,29%` |

Inilah alasan praktis mengapa sejak PISA 2015 digunakan $m = 10$ PV: bahkan ketika fraksi ketidakpastian pengukuran mencapai $\gamma = 0{,}50$, sepuluh PV sudah mencapai efisiensi relatif galat baku `97,59%` dibandingkan tak terhingga PV.

---

### 5. Ringkasan Singkat: Uji *Likelihood Ratio Test* (LRT) Terpadu $D_2$

Untuk membandingkan dua model *nested* parametrik (misalnya LMM *random intercept* vs *random slope*) pada $m$ PV, `huang-2024-pv` (PDF hlm. 5 sampai 6) merangkum statistik **$D_2$** (dari Li dkk., 1991, dikutip melalui Schafer, 1997, dan juga tercantum di `wu-2010`, `Eq. 3.14`, PDF hlm. 132). Jika $\Delta d_l = -2\text{LL}_{\text{reduced}, l} - (-2\text{LL}_{\text{full}, l})$ adalah statistik *deviance* LRT dari PV ke-$l$ dengan selisih $k$ parameter:

$$\bar{d} = \frac{1}{m}\sum_{l=1}^{m} \Delta d_l, \qquad r_m^{(D_2)} = \left(1 + \frac{1}{m}\right)\frac{\sum_{l=1}^{m}\left(\sqrt{\Delta d_l} - \overline{\sqrt{d}}\right)^2}{m - 1}$$

$$D_2 = \frac{\dfrac{\bar{d}}{k} - \dfrac{m + 1}{m - 1} r_m^{(D_2)}}{1 + r_m^{(D_2)}} \sim F_{k, \, \nu_2}, \qquad \nu_2 = k^{-3/m}(m - 1)\left(1 + \frac{1}{r_m^{(D_2)}}\right)^2$$

**Mengapa $D_2$ hanya dibahas ringkas di modul ini?** Statistik $D_2$ membutuhkan dua model parametrik *nested* dengan *log-likelihood* klasik. Pada skripsi ini, perbandingan MERF terhadap HLM bersifat deskriptif ($\Delta\text{MAE}$, $\Delta R^2$, variasi antar-*split*) dan MERF tidak memiliki uji LRT parametrik klasik, sehingga $D_2$ hanya relevan apabila menguji parameter tambahan pada HLM pembanding lintas 10 PV.

---

### 6. Contoh Numerik Mini Penuh (Terverifikasi `latihan/verify_modul5.py`)

Misalkan kita mengestimasi koefisien `ESCS` pada model LMM untuk $m = 5$ PV dan memperoleh:

- Dugaan koefisien: $\hat{\mathbf{Q}} = (28{,}40, \, 29{,}80, \, 27{,}60, \, 30{,}20, \, 29{,}00)$
- Galat baku dalam imputasi: $\mathbf{SE} = (1{,}80, \, 1{,}85, \, 1{,}75, \, 1{,}90, \, 1{,}80)$

Rumus simbolik umum:
$$\bar{Q}_m = \frac{1}{m}\sum_{l=1}^{m} \hat{Q}_{*l}, \quad \bar{U}_m = \frac{1}{m}\sum_{l=1}^{m} \text{SE}_l^2, \quad B_m = \frac{1}{m - 1}\sum_{l=1}^{m}(\hat{Q}_{*l} - \bar{Q}_m)^2, \quad T_m = \bar{U}_m + (1 + m^{-1}) B_m$$

Pemetaan simbol ke angka ($m = 5$, $\hat{Q}_{*1} = 28{,}40, \dots, \hat{Q}_{*5} = 29{,}00$, $U_{*l} = \text{SE}_l^2$):

1. **Rata-rata dugaan titik:**
   $$\bar{Q}_5 = \frac{28{,}40 + 29{,}80 + 27{,}60 + 30{,}20 + 29{,}00}{5} = \frac{145{,}00}{5} = 29{,}00$$
2. **Ragam dalam imputasi:**
   $$\bar{U}_5 = \frac{1{,}80^2 + 1{,}85^2 + 1{,}75^2 + 1{,}90^2 + 1{,}80^2}{5} = \frac{3{,}2400 + 3{,}4225 + 3{,}0625 + 3{,}6100 + 3{,}2400}{5} = \frac{16{,}5750}{5} = 3{,}3150$$
   *(Sebagai pembanding, jika memakai satu PV dengan $\text{SE}_1 = 1{,}80$, ragamnya hanya $3{,}2400$.)*
3. **Ragam antar-imputasi:**
   Deviasi $(\hat{Q}_{*l} - 29{,}00)$ adalah $(-0{,}60, \, +0{,}80, \, -1{,}40, \, +1{,}20, \, 0{,}00)$.
   $$B_5 = \frac{(-0{,}60)^2 + 0{,}80^2 + (-1{,}40)^2 + 1{,}20^2 + 0^2}{5 - 1} = \frac{0{,}36 + 0{,}64 + 1{,}96 + 1{,}44 + 0{,}00}{4} = \frac{4{,}40}{4} = 1{,}1000$$
4. **Ragam total dan galat baku gabungan:**
   $$T_5 = 3{,}3150 + \left(1 + \frac{1}{5}\right)(1{,}1000) = 3{,}3150 + 1{,}3200 = 4{,}6350$$
   $$\text{SE}_5 = \sqrt{4{,}6350} = 2{,}1529$$
   Rasio terhadap galat baku dalam imputasi rata-rata ($\sqrt{3{,}3150} = 1{,}8207$) adalah $2{,}1529 / 1{,}8207 = 1{,}1825$ (naik `18,25%` akibat ketidakpastian PV!).
5. **Kenaikan ragam relatif ($r_5$), derajat kebebasan ($\nu$), dan fraksi informasi hilang ($\gamma_5$):**
   $$r_5 = \frac{1{,}3200}{3{,}3150} = 0{,}3982, \qquad \nu = (5 - 1)\left(1 + \frac{1}{0{,}3982}\right)^2 = 4 \times (3{,}5114)^2 = 49{,}32$$
   $$\gamma_5 = \frac{0{,}3982 + 2 / (49{,}32 + 3)}{0{,}3982 + 1} = \frac{0{,}4364}{1{,}3982} = 0{,}3121, \qquad t = \frac{29{,}00}{2{,}1529} = 13{,}4702$$
6. **Efisiensi relatif terhadap $m = \infty$:**
   $$\text{RE}_{m=5} = \left(1 + \frac{0{,}3121}{5}\right)^{-1/2} = 0{,}9702, \qquad \text{RE}_{m=10} = \left(1 + \frac{0{,}3121}{10}\right)^{-1/2} = 0{,}9847$$

---

### 7. Koneksi ke Skripsi PISA 2025

1. **Penerapan langsung pada Tahap 3 (`../Analisis/scie/DECISIONS.md`, Bagian 6):** ambang kelayakan G4 diuji dari rasio $\text{SE}_{\text{Rubin}} / \text{SE}_{\text{PV1}} \ge 1{,}05$ pada mayoritas koefisien LMM dengan $m = 10$ PV (`PV1SCIE`–`PV10SCIE`). Rumus $\bar{Q}_{10}, \bar{U}_{10}, B_{10}, T_{10}, \nu$ di atas adalah rumus persis yang dieksekusi di skrip R manual karena `WeMix` 4.0.3 tidak mengekspor `mixPV`.
2. **Pembedaan kritis untuk Tahap 4 (MERF Opsi A):** pada model LMM, $\bar{U}_{10}$ adalah rata-rata kuadrat galat baku koefisien (berbasis model atau *sandwich*), sedangkan pada MERF tidak terdapat vektor galat baku koefisien parametrik $\bar{U}_{10}$ untuk tiap pohon. Perbedaan penanganan *pooling* HLM vs MERF dijelaskan lengkap pada Subtopik 5.4.

---

### Latihan Cek Pemahaman

1. **Konseptual:** dalam rumus ragam total $T_m = \bar{U}_m + B_m + m^{-1} B_m$, jelaskan secara terpisah makna statistik dari ketiga suku tersebut! Jika seorang peneliti meningkatkan jumlah PV dari $m = 5$ menjadi $m = 100$ (sementara jumlah butir tes per siswa tidak berubah), suku mana yang menyusut mendekati nol dan suku mana yang **tidak** menyusut ke nol?
2. **Hitung kecil:** dengan memakai nilai $\bar{U} = 3{,}3150$ dan $B = 1{,}1000$ seperti contoh numerik di atas, andaikan jumlah imputasi dinaikkan dari $m = 5$ menjadi $m = 10$ (seperti PISA 2025). Hitunglah $T_{10}$, $\text{SE}_{10}$, $r_{10}$, dan derajat kebebasan $\nu_{10}$, lalu bandingkan dengan hasil $m = 5$!
