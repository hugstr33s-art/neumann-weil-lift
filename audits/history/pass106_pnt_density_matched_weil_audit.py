#!/usr/bin/env python3
"""
Pass 106: Ruthless Adversarial Audit of Pass 105.1 (Riemann & Dirichlet Weil Operators) —
  106.1: Riemann Q_zeta vs. 30x Exact Cramér PNT Density-Matched Nulls (p ~ 1/ln n)
         AND 30x Local-Jitter Primes (destroying only arithmetic phase coherence)
  106.2: Real Primitive Dirichlet L-Functions (chi_3, chi_4, chi_5) vs. 30x Exact-Prime
         Sign-Shuffled Nulls (ZERO density confound: identical prime positions!)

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
from scipy.linalg import schur

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v1 as osv1

t0_global = time.perf_counter()

def sieve_primes(limit):
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0]

def cramer_pseudo_primes(limit, r):
    """Exact Cramér random model: each integer n in [2, limit] is 'prime' with prob 1/ln(n)."""
    ns = np.arange(2, limit + 1)
    probs = np.minimum(1.0 / np.log(ns), 1.0)
    mask = r.random(size=len(ns)) < probs
    return ns[mask]

def build_weil_from_primes(M_dim, L, primes, chi_fn=None, jitter_sigma=0.0, jitter_rng=None):
    max_n = int(np.exp(2.0 * L))
    xs, ws = [], []
    for p in primes:
        p_int = int(p)
        lp = np.log(float(p_int))
        c1 = 1.0 if chi_fn is None else float(chi_fn(p_int))
        if c1 == 0.0:
            continue
        pm = p_int
        m = 1
        cm = c1
        while pm <= max_n:
            x_val = m * lp
            if jitter_sigma > 0.0 and jitter_rng is not None:
                x_val = max(0.05, x_val + jitter_rng.normal(0.0, jitter_sigma))
            xs.append(x_val)
            ws.append(cm * lp / (pm ** 0.5))
            pm *= p_int
            m += 1
            cm *= c1
    xs = np.array(xs, dtype=np.float64)
    ws = np.array(ws, dtype=np.float64)
    k_vals = np.arange(0, 2 * M_dim + 1, dtype=np.float64)
    c = np.cos(np.outer(k_vals * (np.pi / (2.0 * L)), xs)) @ ws
    ii, jj = np.meshgrid(np.arange(M_dim), np.arange(M_dim), indexing='ij')
    Q = -(c[np.abs(ii - jj)] + c[ii + jj + 2])
    e0 = np.linalg.eigvalsh(Q)
    Q = (Q - np.mean(e0) * np.eye(M_dim)) / max(np.std(e0), 1e-12)
    return Q.astype(np.complex128)

def build_momentum_shift(M_dim):
    J = np.zeros((M_dim, M_dim), dtype=np.complex128)
    for a in range(1, M_dim + 1):
        for b in range(1, M_dim + 1):
            if (a + b) % 2 == 1:
                J[a - 1, b - 1] = 1j * (2.0 * a * b) / (a * a - b * b)
    return J / np.sqrt(np.mean(np.abs(np.linalg.eigvalsh(J)) ** 2))

def eval_op(H0, J_op, g_inf=0.05, g_fin=0.50):
    s_inf = osv1.sense_petermann_and_angle(H0, H0 + g_inf * J_op, H0 + 1j * g_inf * J_op, g_inf)
    Hi = H0 + 1j * g_fin * J_op
    s_fin = osv1.sense_petermann_and_angle(H0, H0 + g_fin * J_op, Hi, g_fin)
    ps = osv1.sense_pseudospectra(Hi, eps_frac=0.05, n_sample=14)
    deff = osv1.sense_heat_kernel_deff(H0, t_val=1.0)
    R_sc, _ = schur(Hi, output='complex')
    D_sc = np.diag(np.diag(R_sc))
    T_sc = R_sc - D_sc
    G_tot = R_sc @ R_sc.conj().T
    G_CR = D_sc @ T_sc.conj().T + T_sc @ D_sc.conj().T
    nn_pct = 100.0 * float(np.sum(np.abs(T_sc) ** 2) / np.sum(np.abs(R_sc) ** 2))
    cr_sh = float(np.linalg.norm(G_CR, 'fro') / np.linalg.norm(G_tot, 'fro'))
    e0 = np.linalg.eigvalsh(H0)
    sp = np.diff(e0)
    mean_r = float(np.mean(np.minimum(sp[:-1], sp[1:]) / np.maximum(np.maximum(sp[:-1], sp[1:]), 1e-12)))
    return {
        "mean_r": mean_r, "dPhi": s_fin["dphi_deg"], "chi_K_inf": s_inf["chi_K_p90"],
        "K_p90": s_fin["K_p90"], "A_max": ps["A_max"], "d_eff": deff,
        "T_frob2_pct": nn_pct, "Cross_over_G": cr_sh, "N_IPR": s_fin["N_IPR"]
    }

M_dim = 64
L_weil = 4.2
max_n = int(np.exp(2.0 * L_weil))
true_primes = sieve_primes(max_n)
J_shift = build_momentum_shift(M_dim)

print("=" * 80)
print(f"106.1 — RIEMANN Q_zeta (M={M_dim}, L={L_weil}, {len(true_primes)} primes) vs. 30x CRAMÉR PNT & JITTER")
print("=" * 80)

Q_zeta = build_weil_from_primes(M_dim, L_weil, true_primes)
res_z = eval_op(Q_zeta, J_shift)

cramer_runs = [eval_op(build_weil_from_primes(M_dim, L_weil, cramer_pseudo_primes(max_n, np.random.default_rng(106100 + i))), J_shift) for i in range(30)]
jitter_runs = [eval_op(build_weil_from_primes(M_dim, L_weil, true_primes, jitter_sigma=0.05, jitter_rng=np.random.default_rng(106200 + i)), J_shift) for i in range(30)]

keys = ["mean_r", "dPhi", "chi_K_inf", "K_p90", "A_max", "d_eff", "T_frob2_pct", "Cross_over_G", "N_IPR"]
print(f"  {'Metric':13s} | {'Q_zeta':>9s} | {'Cramer PNT (30x)':>18s} | {'z_Cram':>7s} | {'Jitter (30x)':>18s} | {'z_Jit':>7s}")
print("  " + "-" * 84)
z_cram_dict, z_jit_dict = {}, {}
for k in keys:
    v = res_z[k]
    cv = np.array([r[k] for r in cramer_runs])
    jv = np.array([r[k] for r in jitter_runs])
    cm, cs = float(cv.mean()), float(cv.std())
    jm, js = float(jv.mean()), float(jv.std())
    zc = (v - cm) / max(cs, 1e-12)
    zj = (v - jm) / max(js, 1e-12)
    z_cram_dict[k] = float(zc)
    z_jit_dict[k] = float(zj)
    print(f"  {k:13s} | {v:9.3f} | {cm:8.3f} +/- {cs:6.3f} | {zc:+6.2f}s | {jm:8.3f} +/- {js:6.3f} | {zj:+6.2f}s")

# =============================================================================
# 106.2 — DIRICHLET L(s, chi_q) vs. 30x EXACT-PRIME SIGN-SHUFFLED NULLS
# =============================================================================
print("\n" + "=" * 80)
print("106.2 — DIRICHLET L(s, chi_3, chi_4, chi_5) vs. 30x EXACT-PRIME SIGN-SHUFFLED NULLS")
print("=" * 80)

def chi3(p): return 0 if p % 3 == 0 else (1 if p % 3 == 1 else -1)
def chi4(p): return 0 if p % 2 == 0 else (1 if p % 4 == 1 else -1)
def chi5(p): return 0 if p % 5 == 0 else (1 if p % 5 in (1, 4) else -1)

dirichlet_res = {}
for name, fn in [("chi_3", chi3), ("chi_4", chi4), ("chi_5", chi5)]:
    Q_chi = build_weil_from_primes(M_dim, L_weil, true_primes, chi_fn=fn)
    r_chi = eval_op(Q_chi, J_shift)
    # Build 30x exact-prime sign-shuffled nulls (preserve exact prime positions and exact count of +1/-1 signs!)
    signs = np.array([fn(int(p)) for p in true_primes])
    nz_idx = np.nonzero(signs != 0)[0]
    nz_signs = signs[nz_idx]
    shuf_runs = []
    for i in range(30):
        r_s = np.random.default_rng(106300 + i + hash(name) % 1000)
        perm = signs.copy()
        perm[nz_idx] = r_s.permutation(nz_signs)
        sign_map = {int(p): int(s) for p, s in zip(true_primes, perm)}
        Q_s = build_weil_from_primes(M_dim, L_weil, true_primes, chi_fn=lambda p, m=sign_map: m[p])
        shuf_runs.append(eval_op(Q_s, J_shift))

    zs = {}
    for k in ["mean_r", "dPhi", "chi_K_inf", "K_p90", "T_frob2_pct", "Cross_over_G", "N_IPR"]:
        sv = np.array([r[k] for r in shuf_runs])
        zs[k] = float((r_chi[k] - sv.mean()) / max(sv.std(), 1e-12))
    dirichlet_res[name] = {"metrics": r_chi, "z_vs_sign_shuf": zs}
    print(f"  {name:5s}: T^2%={r_chi['T_frob2_pct']:5.2f}% (z={zs['T_frob2_pct']:+5.2f}s) | "
          f"dPhi={r_chi['dPhi']:+5.2f} (z={zs['dPhi']:+5.2f}s) | "
          f"chi_K={r_chi['chi_K_inf']:7.1f} (z={zs['chi_K_inf']:+5.2f}s) | "
          f"Cross={r_chi['Cross_over_G']:.3f} (z={zs['Cross_over_G']:+5.2f}s) | "
          f"mean_r={r_chi['mean_r']:.3f} (z={zs['mean_r']:+5.2f}s)")

out = {
    "meta": {"pass": 106, "elapsed_sec": round(time.perf_counter() - t0_global, 2)},
    "exp_106_1_riemann_pnt_audit": {"Q_zeta": res_z, "z_vs_cramer": z_cram_dict, "z_vs_jitter": z_jit_dict},
    "exp_106_2_dirichlet_sign_shuffle": dirichlet_res
}
out_path = os.path.join(SCRIPT_DIR, "pass106_results.json")
with open(out_path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 106 complete in {out['meta']['elapsed_sec']:.2f}s -> {out_path}")
