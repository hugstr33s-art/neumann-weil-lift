# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import json
import os
import time
import numpy as np
from scipy.linalg import eigvals, eigvalsh, svdvals, schur

t_start = time.time()
results = {}

print("=" * 76)
print("PASS 92: COMPLEXIFIED GAUGE-ANDERSON DUALITY, RG SCALING & SCHUR SHEAR ROLE")
print("=" * 76)

# =========================================================================
# 92.1: FINITE-SIZE SCALING OF ANDERSON COMPLEX MOBILITY ANGLE Phi(W, L)
# Test L = 5, 6, 7 across W in [6, 12, 16.5, 22, 30] to check for a
# scale-invariant RG crossing right at W_c ~ 16.5!
# =========================================================================
print("\n[92.1] Finite-Size Scaling of Complex Mobility Angle Phi(W, L) = arctan(chi_I / chi_R)")
t1 = time.time()

def build_anderson_complex(L, W, theta_r, g_imag, eps):
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    idx = lambda x, y, z: (x % L) * L * L + (y % L) * L + (z % L)
    tx_fwd = -np.exp(1j * theta_r / L + g_imag / L)
    tx_bwd = -np.exp(-1j * theta_r / L - g_imag / L)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = idx(x, y, z)
                H[i, i] = W * eps[i]
                H[i, idx(x + 1, y, z)] = tx_fwd
                H[i, idx(x - 1, y, z)] = tx_bwd
                H[i, idx(x, y + 1, z)] = -1.0
                H[i, idx(x, y - 1, z)] = -1.0
                H[i, idx(x, y, z + 1)] = -1.0
                H[i, idx(x, y, z - 1)] = -1.0
    return H

W_fss = [6.0, 12.0, 16.5, 22.0, 30.0]
L_configs = [(5, 8), (6, 6), (7, 4)]
d_th = 0.25
fss_92_1 = {str(L): {} for L, _ in L_configs}

for L, n_seeds in L_configs:
    N = L ** 3
    n_mid = min(24, N // 4)
    for W in W_fss:
        ang_list, cr_list, ci_list = [], [], []
        for s in range(n_seeds):
            r_loc = np.random.default_rng(9200 + L * 100 + s)
            eps = r_loc.uniform(-0.5, 0.5, size=N)
            sr0 = np.sort(svdvals(build_anderson_complex(L, W, 0.4, 0.0, eps)))[:n_mid]
            sr1 = np.sort(svdvals(build_anderson_complex(L, W, 0.4 + d_th, 0.0, eps)))[:n_mid]
            si0 = np.sort(svdvals(build_anderson_complex(L, W, 0.0, 0.4, eps)))[:n_mid]
            si1 = np.sort(svdvals(build_anderson_complex(L, W, 0.0, 0.4 + d_th, eps)))[:n_mid]
            cr = np.median(np.abs(sr1 - sr0)) / d_th
            ci = np.median(np.abs(si1 - si0)) / d_th
            cr_list.append(cr)
            ci_list.append(ci)
            ang_list.append(np.degrees(np.arctan2(ci, cr + 1e-15)))
        fss_92_1[str(L)][str(W)] = {
            "angle_mean": float(np.mean(ang_list)),
            "angle_se": float(np.std(ang_list, ddof=1) / np.sqrt(n_seeds)),
            "chi_R": float(np.mean(cr_list)),
            "chi_I": float(np.mean(ci_list)),
        }

print(f"  {'W':>5s} | {'L=5 Phi(deg)':>16s} | {'L=6 Phi(deg)':>16s} | {'L=7 Phi(deg)':>16s} | {'Delta(L=7 - L=5)':>16s}")
for W in W_fss:
    d5 = fss_92_1["5"][str(W)]
    d6 = fss_92_1["6"][str(W)]
    d7 = fss_92_1["7"][str(W)]
    diff = d7["angle_mean"] - d5["angle_mean"]
    print(f"  {W:5.1f} | {d5['angle_mean']:7.2f} ± {d5['angle_se']:5.2f} | {d6['angle_mean']:7.2f} ± {d6['angle_se']:5.2f} | {d7['angle_mean']:7.2f} ± {d7['angle_se']:5.2f} | {diff:+15.2f}°")

results["92_1_anderson_complex_fss"] = fss_92_1
print(f"  [92.1 done in {time.time() - t1:.2f}s]")


# =========================================================================
# 92.2 & 92.4: 4D SU(3) YANG-MILLS 6-CONFIG ENSEMBLE
#   (92.2) Heat-Kernel Frustration Dimension d_eff(t=4) & Anisotropy
#   (92.4) COMPLEXIFIED GAUGE-COVARIANT TWIST L_U(theta_R + i*g) ON 3D SLICES!
#          Does confinement suppress complex eigenvalue bursts and rotate
#          Phi_YM -> 90 deg, matching Anderson localization?
# =========================================================================
print("\n[92.2 & 92.4] 4D SU(3) Ensemble (6 configs): Heat-Kernel Dimension & Complexified Twist L_U(theta_R + i*g)")
t2 = time.time()

def project_su3(M):
    c0 = M[..., 0]
    c0 = c0 / np.linalg.norm(c0, axis=-1, keepdims=True)
    c1 = M[..., 1] - np.sum(np.conj(c0) * M[..., 1], axis=-1, keepdims=True) * c0
    c1 = c1 / np.linalg.norm(c1, axis=-1, keepdims=True)
    c2 = np.cross(np.conj(c0), np.conj(c1))
    return np.stack([c0, c1, c2], axis=-1)

def su3_random_updates(shape, eps, r):
    H = r.standard_normal(shape + (3, 3)) + 1j * r.standard_normal(shape + (3, 3))
    H = 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))
    tr = np.trace(H, axis1=-2, axis2=-1) / 3.0
    H -= tr[..., None, None] * np.eye(3)
    I = np.broadcast_to(np.eye(3, dtype=np.complex128), shape + (3, 3))
    return project_su3(I + 1j * eps * H)

def thermalize_su3(Nt, Ns, beta, n_sweeps=14, seed=55):
    r = np.random.default_rng(seed)
    shape = (Nt, Ns, Ns, Ns)
    U = np.zeros((4,) + shape + (3, 3), dtype=np.complex128)
    U[..., :, :] = np.eye(3, dtype=np.complex128)
    if beta < 5.7:
        U = su3_random_updates((4,) + shape, eps=1.5, r=r)
    coords = np.indices(shape)
    parity = (coords[0] + coords[1] + coords[2] + coords[3]) % 2

    def staple(mu):
        st = np.zeros(shape + (3, 3), dtype=np.complex128)
        for nu in range(4):
            if nu == mu:
                continue
            U_nu_xpmu = np.roll(U[nu], -1, axis=mu)
            U_mu_xpnu = np.roll(U[mu], -1, axis=nu)
            st += U_nu_xpmu @ np.conj(np.swapaxes(U_mu_xpnu, -1, -2)) @ np.conj(np.swapaxes(U[nu], -1, -2))
            U_nu_m = np.roll(U[nu], 1, axis=nu)
            U_nu_pm = np.roll(U_nu_m, -1, axis=mu)
            U_mu_m = np.roll(U[mu], 1, axis=nu)
            st += np.conj(np.swapaxes(U_nu_pm, -1, -2)) @ np.conj(np.swapaxes(U_mu_m, -1, -2)) @ U_nu_m
        return st

    eps = 0.25 if beta > 5.7 else 0.45
    for _ in range(n_sweeps):
        for mu in range(4):
            for p in (0, 1):
                mask = (parity == p)
                st = staple(mu)
                R = su3_random_updates(shape, eps, r)
                U_new = R @ U[mu]
                dS = -(beta / 3.0) * np.real(np.trace((U_new - U[mu]) @ st, axis1=-2, axis2=-1))
                acc = (dS < 0) | (r.random(shape) < np.exp(-np.clip(dS, -50, 50)))
                upd = mask & acc
                U[mu][upd] = U_new[upd]
    P = U[0, 0].copy()
    for t in range(1, Nt):
        P = P @ U[0, t]
    poly = float(np.abs(np.mean(np.trace(P, axis1=-2, axis2=-1) / 3.0)))
    return U, poly

def build_cov_laplacian_3d(U_links_3d, dims, theta_r=0.0, g_imag=0.0):
    # Twist applied along axis 0 of the 3D slice!
    d0, d1, d2 = dims
    V = d0 * d1 * d2
    L_mat = np.zeros((3 * V, 3 * V), dtype=np.complex128)
    idx = lambda a, b, c: (a % d0) * d1 * d2 + (b % d1) * d2 + (c % d2)
    I3 = np.eye(3, dtype=np.complex128)
    fac_fwd = np.exp(1j * theta_r / d0 + g_imag / d0)
    fac_bwd = np.exp(-1j * theta_r / d0 - g_imag / d0)
    for a in range(d0):
        for b in range(d1):
            for c in range(d2):
                i = idx(a, b, c)
                L_mat[3*i:3*i+3, 3*i:3*i+3] = 6.0 * I3
                for dir_k, (da, db, dc) in enumerate([(1,0,0), (0,1,0), (0,0,1)]):
                    j = idx(a + da, b + db, c + dc)
                    U_ij = U_links_3d[dir_k][a, b, c]
                    if dir_k == 0:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= fac_fwd * U_ij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= fac_bwd * U_ij.conj().T
                    else:
                        L_mat[3*i:3*i+3, 3*j:3*j+3] -= U_ij
                        L_mat[3*j:3*j+3, 3*i:3*i+3] -= U_ij.conj().T
    return L_mat

def heat_kernel_dim(evals, t_eval=4.0):
    ev = np.maximum(np.asarray(evals), 0.0)
    w = np.exp(-ev * t_eval)
    d_eff = 2.0 * t_eval * np.sum(ev * w) / (np.sum(w) + 1e-30)
    return float(ev[0]), float(d_eff)

ym_ensemble = []
print("  [92.2] Heat-Kernel Dimension & Spatial-Temporal Anisotropy (6 configs):")
print(f"    {'Ensemble':>22s} | {'|P|':>6s} | {'lam0_sp':>7s} | {'d_eff_sp':>11s} | {'d_eff_tm':>11s} | {'Aniso(sp-tm)':>18s}")
ym_complex = []

for name, Nt, Ns, beta in [
    ("4x6^3 beta=5.40 (conf)", 4, 6, 5.40),
    ("4x6^3 beta=6.10 (decf)", 4, 6, 6.10),
    ("6^4   beta=5.40 (null)", 6, 6, 5.40),
    ("6^4   beta=6.10 (null)", 6, 6, 6.10),
]:
    ds, dt_l, an, l0s, ps = [], [], [], [], []
    # For 92.4 complex twist on temporal-bearing slice (axis 0 = time!) vs spatial slice (axis 0 = x!)
    im_tm_list, im_sp_list, phi_tm_list, phi_sp_list = [], [], [], []
    n_cfg = 6
    for c in range(n_cfg):
        U, poly = thermalize_su3(Nt, Ns, beta, n_sweeps=14, seed=9200 + c * 37 + Nt * 11 + int(beta * 10))
        sp_links = [U[1, 0], U[2, 0], U[3, 0]]
        tm_links = [U[0, :, :, :, 0], U[1, :, :, :, 0], U[2, :, :, :, 0]]

        # 92.2: Exact Hermitian heat kernel
        ev_sp = eigvalsh(build_cov_laplacian_3d(sp_links, (Ns, Ns, Ns)))
        ev_tm = eigvalsh(build_cov_laplacian_3d(tm_links, (Nt, Ns, Ns)))
        g_sp, d_sp = heat_kernel_dim(ev_sp, 4.0)
        _, d_tm = heat_kernel_dim(ev_tm, 4.0)
        ds.append(d_sp); dt_l.append(d_tm); an.append(d_sp - d_tm); l0s.append(g_sp); ps.append(poly)

        # 92.4: Complexified twist on first 3 configs (for speed — 3 configs * 4 ensembles)
        if c < 3:
            # Imaginary twist g=1.5 along temporal axis (tm_links) and spatial axis (sp_links)
            ev_c_tm = eigvals(build_cov_laplacian_3d(tm_links, (Nt, Ns, Ns), theta_r=0.0, g_imag=1.5))
            ev_c_sp = eigvals(build_cov_laplacian_3d(sp_links, (Ns, Ns, Ns), theta_r=0.0, g_imag=1.5))
            # Focus on lowest 24 modes (infrared physics!)
            ord_tm = np.argsort(ev_c_tm.real)[:24]
            ord_sp = np.argsort(ev_c_sp.real)[:24]
            im_tm_list.append(float(np.mean(np.abs(ev_c_tm.imag[ord_tm]))))
            im_sp_list.append(float(np.mean(np.abs(ev_c_sp.imag[ord_sp]))))

            # Complex mobility angle Phi_YM on lowest 24 singular values (real vs imag twist step)
            for links, dims, target_list in [(tm_links, (Nt, Ns, Ns), phi_tm_list), (sp_links, (Ns, Ns, Ns), phi_sp_list)]:
                sr0 = np.sort(svdvals(build_cov_laplacian_3d(links, dims, 0.4, 0.0)))[:24]
                sr1 = np.sort(svdvals(build_cov_laplacian_3d(links, dims, 0.65, 0.0)))[:24]
                si0 = np.sort(svdvals(build_cov_laplacian_3d(links, dims, 0.0, 0.4)))[:24]
                si1 = np.sort(svdvals(build_cov_laplacian_3d(links, dims, 0.0, 0.65)))[:24]
                cr = np.median(np.abs(sr1 - sr0)) / 0.25
                ci = np.median(np.abs(si1 - si0)) / 0.25
                target_list.append(float(np.degrees(np.arctan2(ci, cr + 1e-15))))

    m_an, se_an = float(np.mean(an)), float(np.std(an, ddof=1) / np.sqrt(n_cfg))
    sig_an = m_an / (se_an + 1e-9)
    row = {
        "name": name, "poly": float(np.mean(ps)), "lam0_sp": float(np.mean(l0s)),
        "d_sp_mean": float(np.mean(ds)), "d_sp_se": float(np.std(ds, ddof=1) / np.sqrt(n_cfg)),
        "d_tm_mean": float(np.mean(dt_l)), "d_tm_se": float(np.std(dt_l, ddof=1) / np.sqrt(n_cfg)),
        "aniso_mean": m_an, "aniso_se": se_an, "aniso_sigma": float(sig_an),
    }
    ym_ensemble.append(row)
    print(f"    {name:>22s} | {row['poly']:6.3f} | {row['lam0_sp']:7.3f} | {row['d_sp_mean']:5.2f}±{row['d_sp_se']:4.2f} | {row['d_tm_mean']:5.2f}±{row['d_tm_se']:4.2f} | {m_an:+6.3f}±{se_an:5.3f} ({sig_an:+4.1f}σ)")

    crow = {
        "name": name,
        "im_tm_g15": float(np.mean(im_tm_list)), "im_sp_g15": float(np.mean(im_sp_list)),
        "phi_tm_deg": float(np.mean(phi_tm_list)), "phi_sp_deg": float(np.mean(phi_sp_list)),
    }
    ym_complex.append(crow)

print("\n  [92.4] Complexified Gauge-Covariant Twist L_U(theta_R + i*g) (Infrared lowest 24 modes, 3 configs):")
print(f"    {'Ensemble':>22s} | {'<|Im E|> tm(g=1.5)':>18s} | {'<|Im E|> sp(g=1.5)':>18s} | {'Phi_tm(deg)':>12s} | {'Phi_sp(deg)':>12s}")
for crow in ym_complex:
    print(f"    {crow['name']:>22s} | {crow['im_tm_g15']:18.5f} | {crow['im_sp_g15']:18.5f} | {crow['phi_tm_deg']:11.2f}° | {crow['phi_sp_deg']:11.2f}°")

results["92_2_su3_heat_kernel_ensemble"] = ym_ensemble
results["92_4_su3_complex_twist"] = ym_complex
print(f"  [92.2 & 92.4 done in {time.time() - t2:.2f}s]")


# =========================================================================
# 92.3: SYMMETRIZED EXACT-HERMITIAN WEIL OPERATOR ON GL(1) & GL(2) 11a1
# Fix Pass 91.4 basis so sigma=0 is EXACTLY Hermitian (non_norm = 0.000000)
# and P_cut = 50 < e^{4.5} so all 4 knobs [L, P_cut, a_p_noise, sigma] are live!
# =========================================================================
print("\n[92.3] Exact-Hermitian-at-Critical-Line Weil Tilt: GL(1) Riemann vs GL(2) 11a1")
t3 = time.time()

def primes_up_to(n):
    sieve = np.ones(n + 1, dtype=bool)
    sieve[:2] = False
    for i in range(2, int(n ** 0.5) + 1):
        if sieve[i]:
            sieve[i * i :: i] = False
    return np.where(sieve)[0]

PRIMES = primes_up_to(200)
# Exact a_p coefficients for elliptic curve 11a1 (E: y^2 + y = x^3 - x^2 - 10x - 20)
# Normalized Satake trace c_p = a_p / sqrt(p)
A_P_11A1 = {
    2: -2, 3: -1, 5: 1, 7: -2, 11: 1, 13: 4, 17: -2, 19: 0, 23: -1, 29: 0,
    31: 7, 37: 3, 41: -8, 43: -6, 47: 8, 53: -6, 59: 5, 61: 12, 67: -7,
    71: -3, 73: 4, 79: -10, 83: -6, 89: 15, 97: -7, 101: 2, 103: -16,
}

def weil_sym_matrix(M, L, P_cut, noise_eps, sigma_tilt, gl_type="GL1", seed=7):
    r = np.random.default_rng(seed)
    omegas = (np.arange(M) - M // 2) * (2.0 * np.pi / L)
    dw = omegas[:, None] - omegas[None, :]
    mw = 0.5 * (omegas[:, None] + omegas[None, :])
    Q = np.zeros((M, M), dtype=np.complex128)
    ps = PRIMES[PRIMES <= P_cut]
    pert = 1.0 + noise_eps * r.standard_normal(len(ps))
    for idx_p, p in enumerate(ps):
        lp = np.log(p)
        if gl_type == "GL1":
            cp = 1.0
        else:
            ap = A_P_11A1.get(int(p), 0)
            cp = ap / np.sqrt(p)  # normalized trace in [-2, 2]
        m = 1
        while m * lp <= L:
            x = m * lp
            # For GL(2), use c_p for m=1 and c_p^2 - 2 (Chebyshev) for m=2
            cm = cp if m == 1 else (cp**2 - 2.0 if (gl_type == "GL2" and m == 2) else cp)
            w_fwd = lp * cm * pert[idx_p] * (p ** (-m * (0.5 + sigma_tilt))) * (1.0 - x / L)
            w_bwd = lp * cm * pert[idx_p] * (p ** (-m * (0.5 - sigma_tilt))) * (1.0 - x / L)
            sinc_m = np.sinc(dw * (L - x) / (2.0 * np.pi))
            # Symmetric phase exp(i * mw * x): Hermitian iff w_fwd == w_bwd!
            Q += w_fwd * np.exp(1j * mw * x) * sinc_m + w_bwd * np.exp(-1j * mw * x) * sinc_m
            m += 1
    return Q

weil_res = {}
for gl in ["GL1", "GL2"]:
    rows = []
    print(f"  [{gl}] Exact-Hermitian baseline & off-critical non-normality turn-on:")
    for sig in [0.0, 0.02, 0.05, 0.10, 0.20, 0.35]:
        Q = weil_sym_matrix(48, L=4.5, P_cut=60, noise_eps=0.0, sigma_tilt=sig, gl_type=gl)
        comm = Q @ Q.conj().T - Q.conj().T @ Q
        nn = float(np.linalg.norm(comm, 'fro') / (np.sum(np.abs(Q) ** 2) + 1e-15))
        ev = eigvals(Q)
        im_re = float(np.mean(np.abs(ev.imag)) / (np.mean(np.abs(ev.real)) + 1e-15))
        rows.append({"sigma": sig, "non_norm": nn, "im_re": im_re})
        print(f"    sigma={sig:5.2f} | non_norm={nn:.6f} | Im/Re={im_re:.6f}")

    # 4-knob Jacobian SVD with P_cut=40 < e^4.5=90 so ALL 4 knobs are active!
    def sv_vec(L, P_cut, noise_eps, sig):
        return np.sort(svdvals(weil_sym_matrix(48, L, P_cut, noise_eps, sig, gl_type=gl, seed=7)))[-20:]
    jac_info = {}
    for lbl, base in [("Critical (sigma=0.0)", [4.5, 45.0, 0.02, 0.0]), ("Off-crit (sigma=0.15)", [4.5, 45.0, 0.02, 0.15])]:
        deltas = [0.15, 10.0, 0.005, 0.02]
        J = np.zeros((20, 4))
        for k in range(4):
            pp = list(base); pp[k] += deltas[k]
            pm = list(base); pm[k] -= deltas[k]
            J[:, k] = (sv_vec(*pp) - sv_vec(*pm)) / (2.0 * deltas[k])
        J_col = J / (np.linalg.norm(J, axis=0, keepdims=True) + 1e-15)
        s_col = svdvals(J_col)
        eff_r = float((np.sum(s_col ** 2) ** 2) / np.sum(s_col ** 4))
        jac_info[lbl] = {"col_svs": [round(float(x), 3) for x in s_col], "eff_rank": round(eff_r, 3)}
        print(f"    {lbl:22s} -> Col-SVs={jac_info[lbl]['col_svs']} | eff_rank={eff_r:.2f}/4")
    weil_res[gl] = {"sweep": rows, "jacobian": jac_info}

results["92_3_weil_symmetrized"] = weil_res
print(f"  [92.3 done in {time.time() - t3:.2f}s]")


# =========================================================================
# 92.5: WHAT DOES EXCESS NON-NORMAL SHEAR T DO IN 3D TURBULENCE?
# Test correlation of local Schur shear energy fraction ||T||^2 / ||A||^2
# with:
#   (a) Strain self-amplification: -Tr(S^3) / ||S||^3
#   (b) Intermediate strain eigenvector alignment: |w_hat . e_2| (classic Ashurst alignment!)
#   (c) Vortex stretching: +w^T S w / (|w|^2 ||S||)
# in 3D NS (24^3) vs exact phase-randomized null!
# =========================================================================
print("\n[92.5] Role of Excess Non-Normal Schur Shear T in 3D Navier-Stokes (24^3)")
t5 = time.time()

def evolve_ns_3d(N=24, n_steps=35, dt=0.04, nu=0.008, seed=925):
    r = np.random.default_rng(seed)
    k1 = np.fft.fftfreq(N) * N
    kx, ky, kz = np.meshgrid(k1, k1, k1, indexing='ij')
    k_vec = np.stack([kx, ky, kz], axis=0)
    k2 = kx**2 + ky**2 + kz**2
    k2_safe = np.where(k2 == 0, 1.0, k2)
    dealias = (np.abs(kx) <= N/3) & (np.abs(ky) <= N/3) & (np.abs(kz) <= N/3)
    amp = np.where((k2 >= 1) & (k2 <= 6), 1.0 / np.maximum(k2, 1.0), 0.0)
    u_hat = np.zeros((3, N, N, N), dtype=np.complex128)
    for c in range(3):
        u_hat[c] = np.fft.fftn(r.standard_normal((N, N, N))) * amp
    k_dot_u = np.sum(k_vec * u_hat, axis=0)
    for c in range(3):
        u_hat[c] -= k_vec[c] * k_dot_u / k2_safe
    u_p = np.fft.ifftn(u_hat, axes=(1, 2, 3)).real
    u_hat /= (np.sqrt(np.mean(np.sum(u_p**2, axis=0))) + 1e-12)

    def rhs(uh):
        uh_d = uh * dealias
        up = np.fft.ifftn(uh_d, axes=(1, 2, 3)).real
        adv = np.zeros_like(up)
        for i in range(3):
            for j in range(3):
                adv[i] += up[j] * np.fft.ifftn(1j * k_vec[j] * uh_d[i]).real
        ah = np.fft.fftn(adv, axes=(1, 2, 3)) * dealias
        ka = np.sum(k_vec * ah, axis=0)
        for c in range(3):
            ah[c] -= k_vec[c] * ka / k2_safe
        return -ah

    visc = np.exp(-nu * k2 * dt)
    vh = np.exp(-nu * k2 * dt * 0.5)
    for _ in range(n_steps):
        k1r = rhs(u_hat)
        um = (u_hat + 0.5 * dt * k1r) * vh
        k2r = rhs(um)
        u_hat = u_hat * visc + dt * k2r * vh

    # Phase-randomized null
    u_null = np.zeros_like(u_hat)
    for c in range(3):
        ph = np.exp(1j * r.uniform(0, 2 * np.pi, size=(N, N, N)))
        u_null[c] = np.fft.fftn(np.fft.ifftn(u_hat[c] * ph).real)
    kn = np.sum(k_vec * u_null, axis=0)
    for c in range(3):
        u_null[c] -= k_vec[c] * kn / k2_safe

    def grad3(uh):
        A = np.zeros((3, 3, N, N, N))
        for i in range(3):
            for j in range(3):
                A[i, j] = np.fft.ifftn(1j * k_vec[j] * uh[i]).real
        return A
    return grad3(u_hat), grad3(u_null)

A3, A3_null = evolve_ns_3d()

def shear_role_stats(A_field, n_samples=2000, seed=11):
    r = np.random.default_rng(seed)
    flat = A_field.reshape(3, 3, -1)
    pick = r.choice(flat.shape[2], size=n_samples, replace=False)
    sh_frac, s_self_amp, align_e1, align_e2, align_e3, v_stretch = [], [], [], [], [], []
    for p in pick:
        A = flat[:, :, p]
        n2 = np.sum(A * A)
        if n2 < 1e-15:
            continue
        R, _ = schur(A, output='real')
        D = np.zeros_like(R)
        i = 0
        while i < 3:
            if i + 1 < 3 and abs(R[i + 1, i]) > 1e-12:
                D[i:i+2, i:i+2] = R[i:i+2, i:i+2]; i += 2
            else:
                D[i, i] = R[i, i]; i += 1
        T = R - D
        sh_frac.append(np.sum(T * T) / n2)

        S = 0.5 * (A + A.T)
        O = 0.5 * (A - A.T)
        # Vorticity vector w = (A_32 - A_23, A_13 - A_31, A_21 - A_12)
        w = np.array([A[2, 1] - A[1, 2], A[0, 2] - A[2, 0], A[1, 0] - A[0, 1]])
        wn = np.linalg.norm(w) + 1e-15
        sn = np.linalg.norm(S, 'fro') + 1e-15
        # Strain self-amplification: -Tr(S^3) / ||S||^3 (positive = cascade compression/stretching)
        s_self_amp.append(-np.trace(S @ S @ S) / (sn ** 3))
        # Eigenvectors of S sorted ascending: e3 (compressive) < e2 (intermediate) < e1 (extensional)
        _, vecs = np.linalg.eigh(S)
        wh = w / wn
        align_e3.append(abs(np.dot(wh, vecs[:, 0])))
        align_e2.append(abs(np.dot(wh, vecs[:, 1])))
        align_e1.append(abs(np.dot(wh, vecs[:, 2])))
        v_stretch.append((wh @ S @ wh) / sn)

    sh_frac = np.array(sh_frac)
    s_self_amp = np.array(s_self_amp)
    align_e1, align_e2, align_e3 = np.array(align_e1), np.array(align_e2), np.array(align_e3)
    v_stretch = np.array(v_stretch)
    # Compare low-shear quartile vs high-shear quartile!
    q25, q75 = np.percentile(sh_frac, [25, 75])
    lo, hi = (sh_frac <= q25), (sh_frac >= q75)
    return {
        "mean_shear_frac": float(np.mean(sh_frac)),
        "corr_shear_strainAmp": float(np.corrcoef(sh_frac, s_self_amp)[0, 1]),
        "corr_shear_alignE2": float(np.corrcoef(sh_frac, align_e2)[0, 1]),
        "corr_shear_vStretch": float(np.corrcoef(sh_frac, v_stretch)[0, 1]),
        "low_shear_alignE2": float(np.mean(align_e2[lo])),
        "high_shear_alignE2": float(np.mean(align_e2[hi])),
        "low_shear_strainAmp": float(np.mean(s_self_amp[lo])),
        "high_shear_strainAmp": float(np.mean(s_self_amp[hi])),
    }

sr_ns = shear_role_stats(A3)
sr_null = shear_role_stats(A3_null)
results["92_5_shear_role_3d_ns"] = {"NS": sr_ns, "Null": sr_null}

for lbl, d in [("3D NS (24^3)", sr_ns), ("3D Phase-Null", sr_null)]:
    print(f"  {lbl:14s} | corr(T, -Tr S^3)={d['corr_shear_strainAmp']:+.3f} | corr(T, |w.e2|)={d['corr_shear_alignE2']:+.3f} | <|w.e2|> low-T={d['low_shear_alignE2']:.3f} vs high-T={d['high_shear_alignE2']:.3f} | <-Tr S^3> low-T={d['low_shear_strainAmp']:+.3f} vs high-T={d['high_shear_strainAmp']:+.3f}")
print(f"  [92.5 done in {time.time() - t5:.2f}s]")

out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pass92_results.json")
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)
print(f"\n=== PASS 92 COMPLETE in {time.time() - t_start:.2f}s | saved to {out_path} ===")
