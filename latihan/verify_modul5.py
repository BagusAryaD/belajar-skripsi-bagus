# Skrip verifikasi numerik contoh mini untuk Modul 5 (PV dan Rubin's rules)
import math
import numpy as np

print("=== SUBTOPIK 5.1: IRT 2PLM + Posterior Konjugat Normal Mini ===")
# Contoh 2PLM untuk 1 siswa dan 3 butir biner (D = 1.7)
D = 1.7
a = np.array([1.0, 1.2, 0.8])
b = np.array([-0.5, 0.0, 0.8])
x = np.array([1, 1, 0])  # pola respon (benar, benar, salah)

def p_2pl(theta, a_i, b_i, D=1.7):
    z = D * a_i * (theta - b_i)
    return np.exp(z) / (1.0 + np.exp(z))

for th in [-1.0, 0.0, 0.5, 1.0]:
    ps = p_2pl(th, a, b, D)
    lik = np.prod(np.where(x == 1, ps, 1.0 - ps))
    print(f"theta={th:+.1f}: P={np.round(ps, 4)}, L(theta)={lik:.5f}")

# Contoh latent regression normal multivariat 1 dimensi (D=1) dengan 2 prediktor (intersep, ESCS)
# Y_v = [1, ESCS_v] (3 siswa mini), Gamma = [0.0, 0.6]^T, Sigma = 0.64 (SD = 0.8)
Y = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])
Gamma = np.array([0.0, 0.6])
Sigma = 0.64
mu_prior = Y @ Gamma
print("mu_prior = Y @ Gamma:", mu_prior)

# Contoh pembaruan posterior untuk 1 siswa dengan ESCS = 1.0 (mu_0 = 0.6, tau_0^2 = 0.64)
# dan aproksimasi kuadratik likelihood theta_hat_MLE = 0.2, SE_MLE^2 = 0.36
mu_0, tau2_0 = 0.6, 0.64
theta_hat, s2 = 0.2, 0.36
tau2_post = 1.0 / (1.0 / tau2_0 + 1.0 / s2)
mu_post = tau2_post * (mu_0 / tau2_0 + theta_hat / s2)
print(f"Posterior konjugat: mu_post={mu_post:.4f}, tau2_post={tau2_post:.4f}, sd_post={math.sqrt(tau2_post):.4f}")
# Transformasi skala PISA: S = 500 + 100 * theta
print(f"Skala PISA: mu_post_PISA={500 + 100*mu_post:.2f}, sd_post_PISA={100*math.sqrt(tau2_post):.2f}")

# Tarikan 5 PV dari posterior normal dengan seed tetap untuk ilustrasi
rng = np.random.default_rng(2025)
pv_theta = rng.normal(mu_post, math.sqrt(tau2_post), size=5)
pv_pisa = 500.0 + 100.0 * pv_theta
print("Contoh 5 PV (theta):", np.round(pv_theta, 3))
print("Contoh 5 PV (PISA):", np.round(pv_pisa, 2))

print("\n=== SUBTOK 5.2: Law of Total Variance (EAP vs PV vs Rata-rata PV) ===")
# 4 siswa mini, masing-masing 3 PV (terbentuk dari mu_post + eps_simetris)
# Misalkan untuk setiap siswa v, theta_v | (x_v, y_v) ~ N(mu_v, tau_v^2)
# mu_v: [-0.8, -0.2, 0.2, 0.8] (ragam populasi dari mu_v)
# tau_v = 0.6 -> tau_v^2 = 0.36 (ketidakpastian pengukuran per siswa)
mu_vec = np.array([-0.8, -0.2, 0.2, 0.8])
tau2_meas = 0.36
var_eap = np.mean((mu_vec - np.mean(mu_vec))**2)  # ragam populasi EAP
var_true = var_eap + tau2_meas
sd_eap = math.sqrt(var_eap)
sd_true = math.sqrt(var_true)
print(f"Var(EAP)={var_eap:.4f} (SD={sd_eap:.4f}), E[Var(theta|x,y)]={tau2_meas:.4f}")
print(f"Var(theta)={var_true:.4f} (SD={sd_true:.4f}), rasio Var(EAP)/Var(theta)={var_eap/var_true:.4f}")

# Pada skala PISA (500 + 100*theta):
print(f"PISA: SD(EAP)={100*sd_eap:.2f}, SD(theta)={100*sd_true:.2f}, Var(EAP)={10000*var_eap:.1f}, Var(theta)={10000*var_true:.1f}")

# Contoh numerik 4 siswa x 4 PV untuk membandingkan PV-W (rata-rata PV) vs PV-R (rata-rata ragam per PV)
# Setiap baris = 1 siswa, kolom = 4 PV (sengaja dibuat seimbang di sekitar mu_v dengan simpangan +/- 0.60)
PV = np.array([
    [-1.40, -0.20, -1.40, -0.20],
    [-0.80,  0.40,  0.40, -0.80],
    [-0.40,  0.80, -0.40,  0.80],
    [ 0.20,  1.40,  1.40,  0.20],
]) * 100.0 + 500.0
pv_mean_student = PV.mean(axis=1)
mean_pvw = pv_mean_student.mean()
var_pvw = pv_mean_student.var(ddof=1)  # ragam sampel (n-1)
means_per_pv = PV.mean(axis=0)
vars_per_pv = PV.var(ddof=1, axis=0)
mean_pvr = means_per_pv.mean()
var_pvr = vars_per_pv.mean()
# Cek juga korelasi/slope terhadap prediktor ESCS = [-1, -0.5, 0.5, 1]
escs = np.array([-1.0, -0.5, 0.5, 1.0])
def ols_slope(x, y):
    xc = x - x.mean()
    yc = y - y.mean()
    b1 = np.sum(xc * yc) / np.sum(xc**2)
    b0 = y.mean() - b1 * x.mean()
    resid = y - (b0 + b1 * x)
    s2 = np.sum(resid**2) / (len(x) - 2)
    se1 = math.sqrt(s2 / np.sum(xc**2))
    return b0, b1, se1, s2

print("\nPV matrix (4 siswa x 4 PV, skala PISA):\n", PV)
print("Rata-rata per siswa (PV-W):", pv_mean_student)
print(f"PV-W: mean={mean_pvw:.2f}, var(n-1)={var_pvw:.2f}, sd={math.sqrt(var_pvw):.2f}")
print(f"Per PV means: {np.round(means_per_pv, 2)}, vars(n-1): {np.round(vars_per_pv, 2)}")
print(f"PV-R: mean={mean_pvr:.2f}, var(n-1)={var_pvr:.2f}, sd={math.sqrt(var_pvr):.2f}")
print("OLS pada PV-W:", [round(v, 4) for v in ols_slope(escs, pv_mean_student)])
for k in range(4):
    print(f"OLS pada PV{k+1}:", [round(v, 4) for v in ols_slope(escs, PV[:, k])])

# Proporsi siswa >= 550 (ambang kemahiran contoh)
thr = 550.0
prop_pvw = np.mean(pv_mean_student >= thr)
props_k = [np.mean(PV[:, k] >= thr) for k in range(4)]
print(f"Proporsi >= {thr}: PV-W={prop_pvw:.3f}, per-PV={props_k}, PV-R={np.mean(props_k):.3f}")

print("\n=== SUBTOPIK 5.3: Contoh Numerik Penuh Rubin's Rules (m = 5 PV) ===")
# Koefisien ESCS dan SE-nya dari 5 model LMM terpisah (angka simulasi mini skala PISA)
b_hat = np.array([28.40, 29.80, 27.60, 30.20, 29.00])
se_hat = np.array([1.80, 1.85, 1.75, 1.90, 1.80])
m = len(b_hat)
Q_bar = np.mean(b_hat)
U_k = se_hat**2
U_bar = np.mean(U_k)
dev = b_hat - Q_bar
B = np.sum(dev**2) / (m - 1)
T = U_bar + (1.0 + 1.0 / m) * B
SE_total = math.sqrt(T)
r_m = (1.0 + 1.0 / m) * B / U_bar
nu = (m - 1) * (1.0 + 1.0 / r_m)**2
gamma_m = (r_m + 2.0 / (nu + 3.0)) / (r_m + 1.0)
fmi_simple = (1.0 + 1.0 / m) * B / T
t_stat = Q_bar / SE_total
re_inf = (1.0 + gamma_m / m)**(-0.5)
print(f"m={m}, Q_bar={Q_bar:.4f}")
print(f"U_k={np.round(U_k, 4)}, U_bar={U_bar:.4f}")
print(f"dev={np.round(dev, 4)}, dev^2={np.round(dev**2, 4)}, sum={np.sum(dev**2):.4f}")
print(f"B={B:.4f}, (1+1/m)*B={(1+1/m)*B:.4f}, T={T:.4f}, SE_total={SE_total:.4f}")
print(f"r_m={r_m:.4f}, 1/r_m={1/r_m:.4f}, nu(df)={nu:.2f}")
print(f"gamma_m (Rubin 3.1.10)={gamma_m:.4f}, FMI_naif={fmi_simple:.4f}, t={t_stat:.4f}")
print(f"Rasio SE_total / sqrt(U_bar) = {SE_total / math.sqrt(U_bar):.4f}")
print(f"Efisiensi relatif (RE = sqrt(1/(1+gamma/m))) = {re_inf:.4f}")
# Bandingkan jika m = 10 dengan gamma_m sama
re_10 = (1.0 + gamma_m / 10.0)**(-0.5)
print(f"Efisiensi relatif bila m=10 (gamma={gamma_m:.4f}) = {re_10:.4f}")

# Contoh cek D_2 (Huang 2024 / Li et al. 1991) dengan 5 nilai Delta d (k = 2)
d_m = np.array([12.0, 14.5, 11.2, 13.8, 13.5])
k = 2
sqrt_d = np.sqrt(d_m)
sqrt_d_bar = np.mean(sqrt_d)
d_bar = np.mean(d_m)
r_m_d2 = (1.0 + 1.0 / m) * np.sum((sqrt_d - sqrt_d_bar)**2) / (m - 1)
D2 = (d_bar / k - ((m + 1.0) / (m - 1.0)) * r_m_d2) / (1.0 + r_m_d2)
v2 = (k**(-3.0 / m)) * (m - 1.0) * (1.0 + 1.0 / r_m_d2)**2
print(f"\nContoh D2 (k=2, m=5): d_m={d_m}, d_bar={d_bar:.2f}, sqrt_d={np.round(sqrt_d,4)}, sqrt_d_bar={sqrt_d_bar:.4f}")
print(f"r_m(D2)={r_m_d2:.4f}, D2={D2:.4f}, v2={v2:.2f}")

# Contoh numerik matriks kovarians B_m untuk 2 parameter (intersep, slope ESCS) m = 3
print("\n=== SUBTOPIK 5.3: Contoh Matriks B_m (p=2, m=3) ===")
Q_mat = np.array([
    [400.0, 28.0],
    [403.0, 30.0],
    [397.0, 29.0],
])
Q_bar_vec = Q_mat.mean(axis=0)
B_mat = np.zeros((2, 2))
for l in range(3):
    diff = (Q_mat[l] - Q_bar_vec).reshape(2, 1)
    B_mat += diff @ diff.T
B_mat /= (3 - 1)
print("Q_bar_vec:", Q_bar_vec)
print("B_mat:\n", B_mat)
print("Eigenvalues B_mat:", np.round(np.linalg.eigvalsh(B_mat), 4))

# Cek efisiensi relatif untuk tabel Rubin (1987) hlm. 132 (PDF 159)
print("\n=== Tabel Efisiensi Relatif (1 + gamma/m)^{-1/2} (dalam %) ===")
for g in [0.1, 0.2, 0.3, 0.5, 0.7]:
    vals = [round(100 * (1 + g / mv)**(-0.5), 2) for mv in [3, 5, 10, 20]]
    print(f"gamma={g:.1f}: m=[3,5,10,20] -> {vals}")

print("\n=== SUBTOPIK 5.4: Contoh Pooling 10 PV pada MERF (Opsi A) ===")
# 10 nilai RMSE sekolah-terkelompok dan ICC (simulasi mini realistis PISA sains)
rmse_pv = np.array([58.2, 59.1, 58.6, 59.4, 58.0, 58.9, 59.0, 58.4, 58.7, 58.7])
icc_pv = np.array([0.198, 0.205, 0.201, 0.209, 0.196, 0.204, 0.203, 0.200, 0.202, 0.202])
print(f"RMSE 10 PV: mean={rmse_pv.mean():.3f}, sd_antar_PV={rmse_pv.std(ddof=1):.3f}, B={rmse_pv.var(ddof=1):.4f}, (1+1/10)*B={1.1*rmse_pv.var(ddof=1):.4f}")
print(f"ICC 10 PV: mean={icc_pv.mean():.4f}, sd_antar_PV={icc_pv.std(ddof=1):.4f}")
# Contoh dekomposisi MVar dan Var_BRR PISA 2025 (Bab 14 Draft TR)
# Misalkan Var_BRR = 12.50, MVar = 1.80 -> Var_tot = 14.30, SE_tot = sqrt(14.30)
var_brr, mvar = 12.50, 1.80
var_tot = var_brr + mvar
print(f"PISA 2025 Var_tot = Var_BRR + MVar = {var_brr} + {mvar} = {var_tot:.2f}, SE_tot = {math.sqrt(var_tot):.4f}")
print(f"Deff_4 = Var_tot / Var_BRR = {var_tot / var_brr:.4f} (kontribusi MVar = {100*mvar/var_tot:.2f}%)")
