#!/usr/bin/env python3
"""
Pass 105: Bringing Number Theory (Weil Prime Operator) & Higher-D Quantum Chaos
Up to the Full Calibrated Pass 104 Sensory Standard —
  105.1: Riemann Zeta Weil Explicit-Formula Operator Q_zeta vs. 20x Prime-Position-Shuffled
         Nulls & 20x GUE Random Matrices under Analytic Off-Critical Shift Q + i*g*J
         (Petermann K_p90, Pseudospectra A_max, Heat-Kernel d_eff, Schur Gram Anatomy)
  105.2: 2D (L=8, 12, 16) & 3D (L=4, 6) Quantum Chaos Finite-Size Scaling across
         Integrable -> Chaotic -> Localized (lambda = 0.05, 0.35, 1.2, 3.5) with
         Non-Abelian Berry Holonomy F_NA, Petermann K_p90, and Schur Gram Anatomy

Pure NumPy/SciPy, zero-HPC.
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import json
import os
import sys
import time
import numpy as np
from scipy.linalg import eig, schur

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v1 as osv1

t0_global = time.perf_counter()
rng = np.random.default_rng(105001)

# =============================================================================
# 105.1 — RIEMANN ZETA WEIL PRIME OPERATOR vs. SHUFFLED-PRIME NULLS & GUE
# =============================================================================
print("=" * 78)
print("105.1 — RIEMANN ZETA WEIL OPERATOR vs. 20x SHUFFLED-PRIME NULLS & 20x GUE")
print("=" * 78)

def sieve_primes(limit):
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0]

def build_weil_prime_matrix(M_dim, L, shuffle_rng=None):
    """
    Build M_dim x M_dim Hermitian Weil explicit-formula prime matrix in Fourier-cosine basis
    on [-L, L] using all prime powers p^m <= exp(2L):
      W_{ab} = sum_{p^m <= exp(2L)} (ln p / p^{m/2}) * [sinc-like overlap of cos(a*pi*u/L) cos(b*pi*u/L) at shift u = m*ln(p)]
    Specifically, exact Toeplitz + Hankel prime-shift kernel:
      Q_{ab} = sum_{p^m} w_{pm} * [cos((a-b)*pi*x_pm/(2L)) + cos((a+b)*pi*x_pm/(2L))]
    normalized to unit RMS spectral spread for fair cross-ensemble comparison.
    """
    max_n = int(np.exp(2.0 * L))
    primes = sieve_primes(max_n)
    xs = []
    ws = []
    for p in primes:
        lp = np.log(float(p))
        pm = int(p)
        m = 1
        while pm <= max_n:
            xs.append(m * lp)
            ws.append(lp / (pm ** 0.5))
            pm *= int(p)
            m += 1
    xs = np.array(xs, dtype=np.float64)
    ws = np.array(ws, dtype=np.float64)
    if shuffle_rng is not None:
        # Preserve exact weight multiset {w_pm} and exact density profile, randomize log-positions
        # Use uniform random positions in [min(xs), max(xs)] (breaks prime arithmetic correlations!)
        xs = shuffle_rng.uniform(np.min(xs), np.max(xs), size=len(xs))

    # Build M_dim x M_dim symmetric real matrix
    idx = np.arange(1, M_dim + 1, dtype=np.float64)
    # Vectorized: cos(k * pi * x / (2L)) for k = 0 .. 2*M_dim
    k_vals = np.arange(0, 2 * M_dim + 1, dtype=np.float64)
    # c[k] = sum_j w_j cos(k * pi * x_j / (2L))
    arg = np.outer(k_vals * (np.pi / (2.0 * L)), xs)
    c = np.cos(arg) @ ws
    # Q_{ab} = -(c[|a-b|] + c[a+b]) (minus sign matches Weil explicit-formula prime contribution)
    ii, jj = np.meshgrid(np.arange(M_dim), np.arange(M_dim), indexing='ij')
    Q = -(c[np.abs(ii - jj)] + c[ii + jj + 2])
    # Center and normalize by std of eigenvalues so every ensemble sits on identical spectral scale
    e0 = np.linalg.eigvalsh(Q)
    Q = (Q - np.mean(e0) * np.eye(M_dim)) / max(np.std(e0), 1e-12)
    return Q.astype(np.complex128)

def build_momentum_shift(M_dim):
    """Exact antisymmetric Hermitian derivative/shift generator J_ab in Dirichlet/cosine basis."""
    J = np.zeros((M_dim, M_dim), dtype=np.complex128)
    for a in range(1, M_dim + 1):
        for b in range(1, M_dim + 1):
            if (a + b) % 2 == 1:
                J[a - 1, b - 1] = 1j * (2.0 * a * b) / (a * a - b * b)
    # Normalize operator norm / Frobenius scale to match Q
    J = J / np.sqrt(np.mean(np.abs(np.linalg.eigvalsh(J)) ** 2))
    return J

def eval_nonhermitian_operator(H0, J_op, g_inf=0.05, g_fin=0.50):
    """Run calibrated 4-axis operator suite + Schur Gram anatomy on H0 + i*g*J_op."""
    # Real twist H0 + g*J_op (Hermitian) vs Imaginary twist H0 + i*g*J_op (Non-Hermitian!)
    Hr_inf = H0 + g_inf * J_op
    Hi_inf = H0 + 1j * g_inf * J_op
    s_inf = osv1.sense_petermann_and_angle(H0, Hr_inf, Hi_inf, g_inf)

    Hr_fin = H0 + g_fin * J_op
    Hi_fin = H0 + 1j * g_fin * J_op
    s_fin = osv1.sense_petermann_and_angle(H0, Hr_fin, Hi_fin, g_fin)
    ps = osv1.sense_pseudospectra(Hi_fin, eps_frac=0.05, n_sample=14)
    deff = osv1.sense_heat_kernel_deff(H0, t_val=1.0)

    # Schur Gram anatomy on Hi_fin
    R_sc, _ = schur(Hi_fin, output='complex')
    D_sc = np.diag(np.diag(R_sc))
    T_sc = R_sc - D_sc
    G_tot = R_sc @ R_sc.conj().T
    G_CR = D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T
    nn_pct = 100.0 * float(np.sum(np.abs(T_sc) ** 2) / np.sum(np.abs(R_sc) ** 2))
    cr_share = float(np.linalg.norm(G_CR, 'fro') / np.linalg.norm(G_tot, 'fro'))

    # Level spacing ratio <r> of Hermitian H0 (Poisson=0.386, GOE=0.531, GUE=0.600)
    e0 = np.linalg.eigvalsh(H0)
    sp = np.diff(e0)
    r_vals = np.minimum(sp[:-1], sp[1:]) / np.maximum(np.maximum(sp[:-1], sp[1:]), 1e-12)
    mean_r = float(np.mean(r_vals))

    return {
        "mean_r": mean_r,
        "dPhi": s_fin["dphi_deg"],
        "chi_K_inf": s_inf["chi_K_p90"],
        "K_p90": s_fin["K_p90"],
        "A_max": ps["A_max"],
        "d_eff": deff,
        "T_frob2_pct": nn_pct,
        "Cross_over_G": cr_share,
        "N_IPR": s_fin["N_IPR"],
    }

M_dim = 64
L_weil = 4.2  # exp(8.4) ~ 4447 primes/prime powers (fast & rich!)
J_shift = build_momentum_shift(M_dim)
Q_zeta = build_weil_prime_matrix(M_dim, L_weil, shuffle_rng=None)
res_zeta = eval_nonhermitian_operator(Q_zeta, J_shift)

# 20x Prime-Position-Shuffled Nulls
null_runs = []
for i in range(20):
    Q_shuf = build_weil_prime_matrix(M_dim, L_weil, shuffle_rng=np.random.default_rng(105100 + i))
    null_runs.append(eval_nonhermitian_operator(Q_shuf, J_shift))

# 20x GUE Random Matrices (matched M_dim, unit spectral std)
gue_runs = []
for i in range(20):
    r_g = np.random.default_rng(105200 + i)
    A_g = r_g.normal(size=(M_dim, M_dim)) + 1j * r_g.normal(size=(M_dim, M_dim))
    H_gue = 0.5 * (A_g + A_g.conj().T)
    eg = np.linalg.eigvalsh(H_gue)
    H_gue = (H_gue - np.mean(eg) * np.eye(M_dim)) / np.std(eg)
    gue_runs.append(eval_nonhermitian_operator(H_gue, J_shift))

keys_w = ["mean_r", "dPhi", "chi_K_inf", "K_p90", "A_max", "d_eff", "T_frob2_pct", "Cross_over_G", "N_IPR"]
print(f"  {'Metric':14s} | {'Riemann Q_zeta':>14s} | {'Shuffled (20x)':>18s} | {'z vs Shuf':>9s} | {'GUE (20x)':>16s}")
print("  " + "-" * 80)
weil_summary = {"Q_zeta": res_zeta, "z_vs_shuffled": {}, "shuffled_mean": {}, "gue_mean": {}}
for k in keys_w:
    z_val = res_zeta[k]
    n_vals = np.array([r[k] for r in null_runs])
    g_vals = np.array([r[k] for r in gue_runs])
    nm, ns = float(np.mean(n_vals)), float(np.std(n_vals))
    gm, gs = float(np.mean(g_vals)), float(np.std(g_vals))
    z_sc = (z_val - nm) / max(ns, 1e-12)
    weil_summary["z_vs_shuffled"][k] = float(z_sc)
    weil_summary["shuffled_mean"][k] = [nm, ns]
    weil_summary["gue_mean"][k] = [gm, gs]
    print(f"  {k:14s} | {z_val:14.3f} | {nm:8.3f} +/- {ns:6.3f} | {z_sc:+8.2f}s | {gm:7.3f} +/- {gs:5.3f}")

# =============================================================================
# 105.2 — 2D (L=8, 12, 16) & 3D (L=4, 6) QUANTUM CHAOS SCALING & SCHUR ANATOMY
# =============================================================================
print("\n" + "=" * 78)
print("105.2 — 2D (L=8,12,16) & 3D (L=4,6) QUANTUM CHAOS SCALING + SCHUR GRAM ANATOMY")
print("=" * 78)

def build_nd_qchaos(dims, lam, tx=0.0, ty=0.0, gx=0.0, seed=42):
    """2D or 3D chaotic anharmonic lattice Hamiltonian with twist (tx + i*gx, ty)."""
    r = np.random.default_rng(seed)
    d = len(dims)
    L = dims[0]
    N = int(np.prod(dims))
    H = np.zeros((N, N), dtype=np.complex128)
    fx = np.exp((1j * tx + gx) / L)
    bx = np.exp((-1j * tx - gx) / L)
    fy = np.exp(1j * ty / L)
    by = np.exp(-1j * ty / L)

    if d == 2:
        for x in range(L):
            for y in range(L):
                i = x * L + y
                ux, uy = 2 * np.pi * x / L, 2 * np.pi * y / L
                H[i, i] = lam * (3.0 * np.cos(ux) * np.cos(uy) + 2.5 * np.sin(2 * ux + uy) + 2.0 * r.uniform(-1, 1))
                jx = ((x + 1) % L) * L + y
                jy = x * L + ((y + 1) % L)
                H[i, jx] -= fx; H[jx, i] -= bx
                H[i, jy] -= fy; H[jy, i] -= by
    else:
        for x in range(L):
            for y in range(L):
                for z in range(L):
                    i = x * L * L + y * L + z
                    ux, uy, uz = 2 * np.pi * x / L, 2 * np.pi * y / L, 2 * np.pi * z / L
                    H[i, i] = lam * (3.0 * np.cos(ux) * np.cos(uy) * np.cos(uz)
                                     + 2.5 * np.sin(2 * ux + uy - uz) + 2.0 * r.uniform(-1, 1))
                    jx = ((x + 1) % L) * L * L + y * L + z
                    jy = x * L * L + ((y + 1) % L) * L + z
                    jz = x * L * L + y * L + ((z + 1) % L)
                    H[i, jx] -= fx; H[jx, i] -= bx
                    H[i, jy] -= fy; H[jy, i] -= by
                    H[i, jz] -= 1.0; H[jz, i] -= 1.0
    return H

qchaos_res = {}
configs = [
    ("2D_L8", (8, 8)),
    ("2D_L12", (12, 12)),
    ("2D_L16", (16, 16)),
    ("3D_L4", (4, 4, 4)),
    ("3D_L6", (6, 6, 6)),
]
lams = [0.05, 0.35, 1.20, 3.50]

for cname, dims in configs:
    print(f"\n  --- Quantum Chaos {cname} (N={int(np.prod(dims))}) ---")
    print(f"  {'lambda':>7s} | {'K_p90':>7s} | {'A_max':>6s} | {'F_NA':>6s} | {'||T||^2%':>8s} | {'Cross/G':>7s} | {'N*IPR':>6s}")
    rows = []
    for lam in lams:
        g_fin = 1.50
        dth = 0.15
        H0 = build_nd_qchaos(dims, lam, 0.0, 0.0, 0.0, seed=500)
        Hr = build_nd_qchaos(dims, lam, g_fin, 0.0, 0.0, seed=500)
        Hi = build_nd_qchaos(dims, lam, 0.0, 0.0, g_fin, seed=500)
        s = osv1.sense_petermann_and_angle(H0, Hr, Hi, g_fin)
        ps = osv1.sense_pseudospectra(Hi, eps_frac=0.05, n_sample=12)
        f_na = osv1.sense_nonabelian_berry(
            H0,
            build_nd_qchaos(dims, lam, dth, 0.0, 0.0, seed=500),
            build_nd_qchaos(dims, lam, dth, dth, 0.0, seed=500),
            build_nd_qchaos(dims, lam, 0.0, dth, 0.0, seed=500),
            n_sub=4
        )
        R_sc, _ = schur(Hi, output='complex')
        D_sc = np.diag(np.diag(R_sc))
        T_sc = R_sc - D_sc
        G_tot = R_sc @ R_sc.conj().T
        G_CR = D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T
        nn_pct = 100.0 * float(np.sum(np.abs(T_sc) ** 2) / np.sum(np.abs(R_sc) ** 2))
        cr_sh = float(np.linalg.norm(G_CR, 'fro') / np.linalg.norm(G_tot, 'fro'))
        row = {
            "lambda": lam, "K_p90": s["K_p90"], "A_max": ps["A_max"], "F_NA": f_na,
            "T_frob2_pct": nn_pct, "Cross_over_G": cr_sh, "N_IPR": s["N_IPR"]
        }
        rows.append(row)
        print(f"  {lam:7.2f} | {row['K_p90']:7.2f} | {row['A_max']:6.2f} | {row['F_NA']:6.3f} | "
              f"{row['T_frob2_pct']:7.2f}% | {row['Cross_over_G']:7.3f} | {row['N_IPR']:6.2f}")
    qchaos_res[cname] = rows

out = {
    "meta": {"pass": 105, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_105_1_weil_prime_operator": weil_summary,
    "exp_105_2_qchaos_2d_3d_scaling": qchaos_res
}
out_path = os.path.join(SCRIPT_DIR, "pass105_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 105 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
