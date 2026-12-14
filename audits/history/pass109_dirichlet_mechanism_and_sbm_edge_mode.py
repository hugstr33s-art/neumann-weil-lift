#!/usr/bin/env python3
"""
Pass 109: Adversarial Dissection of the Dirichlet Scale-Flow Law & Mode-by-Mode SBM Kesten-Stigum Edge Audit
  109.1: Three Adversarial Mechanism Controls on the -5.57sigma / +5.43sigma Dirichlet Signal (L=5.4, 5,038 primes):
         (A) Prime-Only (m=1) vs. Full Prime-Power (m>=1)
         (B) Surgical Prime-Scale Lock Controls:
             - Shuffle ALL primes (baseline)
             - Lock p<=29, Shuffle p>29 (tests high-prime arithmetic!)
             - Lock p<=100, Shuffle p>100 (stricter high-prime test)
             - Shuffle p<=29, Lock p>29 (tests small-prime weight dominance directly!)
         (C) Larger Prime Conductors (chi_11, chi_13, chi_17, chi_19, chi_23) vs.
             Shuffle-ALL Null AND Non-Multiplicative Periodic Mod-q Null
  109.2: Mode-by-Mode SBM Kesten-Stigum Edge Mode (lambda_2) Audit (N=200, 10-graph ensemble across KS=0.2..5.0):
         Tracks Re(lambda_2), gap (Re(lambda_3)-Re(lambda_2)), Mode-2 Petermann K_2 vs. bulk K_med,
         Mode-2 N*IPR_2, and planted community overlap |<sigma, v_R2>| to test whether K_2 spikes at KS=1.0.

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
from scipy.linalg import eig

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import operator_senses_v2 as osv2

t0 = time.perf_counter()

# =============================================================================
# SHARED WEIL HELPERS (EXACT MATCH TO PASS 108.3)
# =============================================================================
def sieve_primes(limit):
    sieve = np.ones(limit + 1, dtype=bool)
    sieve[:2] = False
    for p in range(2, int(limit ** 0.5) + 1):
        if sieve[p]:
            sieve[p * p::p] = False
    return np.nonzero(sieve)[0]


def build_weil_from_primes(M_dim, L, primes, chi_fn=None, prime_only=False):
    max_n = int(np.exp(2.0 * L))
    xs, ws = [], []
    for p in primes:
        p_int = int(p)
        lp = np.log(float(p_int))
        c1 = 1.0 if chi_fn is None else float(chi_fn(p_int))
        if c1 == 0.0:
            continue
        if prime_only:
            xs.append(lp)
            ws.append(c1 * lp / (p_int ** 0.5))
        else:
            pm, m, cm = p_int, 1, c1
            while pm <= max_n:
                xs.append(m * lp)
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
    return ((Q - np.mean(e0) * np.eye(M_dim)) / max(np.std(e0), 1e-12)).astype(np.complex128)


def build_momentum_shift(M_dim):
    J = np.zeros((M_dim, M_dim), dtype=np.complex128)
    for a in range(1, M_dim + 1):
        for b in range(1, M_dim + 1):
            if (a + b) % 2 == 1:
                J[a - 1, b - 1] = 1j * (2.0 * a * b) / (a * a - b * b)
    return J / np.sqrt(np.mean(np.abs(np.linalg.eigvalsh(J)) ** 2))


def eval_weil_metrics(Q0, J_w, g=0.5):
    Hi = Q0 + 1j * g * J_w
    Hr = Q0 + g * J_w
    s_p = osv2.sense_petermann_and_angle(Q0, Hr, Hi, g)
    s_s = osv2.sense_schur_gram_anatomy(Hi)
    return s_s["T2_pct"], s_p["dphi_deg"]


def chi3(p): return 0 if p % 3 == 0 else (1 if p % 3 == 1 else -1)
def chi4(p): return 0 if p % 2 == 0 else (1 if p % 4 == 1 else -1)
def chi5(p): return 0 if p % 5 == 0 else (1 if p % 5 in (1, 4) else -1)
def chi7(p): return 0 if p % 7 == 0 else (1 if p % 7 in (1, 2, 4) else -1)
def chi8(p): return 0 if p % 2 == 0 else (1 if p % 8 in (1, 7) else -1)


def make_legendre(q):
    def fn(p):
        r = p % q
        if r == 0:
            return 0
        val = pow(r, (q - 1) // 2, q)
        return 1 if val == 1 else -1
    return fn


# =============================================================================
# 109.1 — THREE ADVERSARIAL MECHANISM CONTROLS ON DIRICHLET SCALE-FLOW (L = 5.4)
# =============================================================================
print("=" * 88)
print("109.1 — ADVERSARIAL MECHANISM DISSECTION OF DIRICHLET SIGNAL (L=5.4, 5,038 PRIMES)")
print("=" * 88)

M_w = 64
L_val = 5.4
pr = sieve_primes(int(np.exp(2.0 * L_val)))
J_w = build_momentum_shift(M_w)
n_null = 20

chars5 = [("chi3", chi3), ("chi4", chi4), ("chi5", chi5), ("chi7", chi7), ("chi8", chi8)]

# --- Control (A): Prime-Only (m=1) vs. Full Prime-Power (m>=1) ---
print("\n[109.1A] Prime-Only (m=1) vs. Full Prime-Power (m>=1) across 5 characters:")
res_109_1A = {}
for mode_name, p_only in [("Full_m>=1", False), ("PrimeOnly_m=1", True)]:
    zt_list, zp_list = [], []
    per_char = {}
    for ci, (cname, fn) in enumerate(chars5):
        Q0 = build_weil_from_primes(M_w, L_val, pr, chi_fn=fn, prime_only=p_only)
        t2_0, dp_0 = eval_weil_metrics(Q0, J_w)
        signs = np.array([fn(int(p)) for p in pr])
        nz = np.nonzero(signs != 0)[0]
        sh_t, sh_p = [], []
        for k in range(n_null):
            rs = np.random.default_rng(109100 + ci * 1000 + k + (500 if p_only else 0))
            perm = signs.copy()
            perm[nz] = rs.permutation(signs[nz])
            sm = {int(p): int(s) for p, s in zip(pr, perm)}
            Qs = build_weil_from_primes(M_w, L_val, pr, chi_fn=lambda p, m=sm: m[p], prime_only=p_only)
            tt, dp = eval_weil_metrics(Qs, J_w)
            sh_t.append(tt)
            sh_p.append(dp)
        zt = float((t2_0 - np.mean(sh_t)) / max(np.std(sh_t), 1e-12))
        zp = float((dp_0 - np.mean(sh_p)) / max(np.std(sh_p), 1e-12))
        zt_list.append(zt)
        zp_list.append(zp)
        per_char[cname] = {"T2_pct": round(t2_0, 4), "dPhi": round(dp_0, 4), "z_T2": round(zt, 3), "z_dPhi": round(zp, 3)}
    stouffer_t = float(np.sum(zt_list) / np.sqrt(len(zt_list)))
    stouffer_p = float(np.sum(zp_list) / np.sqrt(len(zp_list)))
    res_109_1A[mode_name] = {
        "mean_z_T2": round(float(np.mean(zt_list)), 3),
        "stouffer_Z_T2": round(stouffer_t, 3),
        "mean_z_dPhi": round(float(np.mean(zp_list)), 3),
        "stouffer_Z_dPhi": round(stouffer_p, 3),
        "per_char": per_char,
    }
    print(f"  {mode_name:<15s} | mean z(T^2%)={np.mean(zt_list):+6.2f} (Stouffer {stouffer_t:+6.2f}sigma) | "
          f"mean z(dPhi)={np.mean(zp_list):+6.2f} (Stouffer {stouffer_p:+6.2f}sigma)")

# --- Control (B): Surgical Prime-Scale Lock Controls ---
print("\n[109.1B] Surgical Prime-Scale Lock Controls (Full m>=1, L=5.4, 5,038 primes):")
lock_configs = [
    ("Shuffle_ALL", None, "all"),
    ("Lock_p<=29_Shuffle_p>29", 29, "high"),
    ("Lock_p<=100_Shuffle_p>100", 100, "high"),
    ("Shuffle_p<=29_Lock_p>29", 29, "low"),
]
res_109_1B = {}
for cfg_idx, (cfg_name, p_cut, which) in enumerate(lock_configs):
    zt_list, zp_list = [], []
    per_char = {}
    for ci, (cname, fn) in enumerate(chars5):
        Q0 = build_weil_from_primes(M_w, L_val, pr, chi_fn=fn, prime_only=False)
        t2_0, dp_0 = eval_weil_metrics(Q0, J_w)
        signs = np.array([fn(int(p)) for p in pr])
        if which == "all":
            idx_shuf = np.nonzero(signs != 0)[0]
        elif which == "high":
            idx_shuf = np.nonzero((signs != 0) & (pr > p_cut))[0]
        else:
            idx_shuf = np.nonzero((signs != 0) & (pr <= p_cut))[0]
        sh_t, sh_p = [], []
        for k in range(n_null):
            rs = np.random.default_rng(109200 + cfg_idx * 10000 + ci * 1000 + k)
            perm = signs.copy()
            perm[idx_shuf] = rs.permutation(signs[idx_shuf])
            sm = {int(p): int(s) for p, s in zip(pr, perm)}
            Qs = build_weil_from_primes(M_w, L_val, pr, chi_fn=lambda p, m=sm: m[p], prime_only=False)
            tt, dp = eval_weil_metrics(Qs, J_w)
            sh_t.append(tt)
            sh_p.append(dp)
        zt = float((t2_0 - np.mean(sh_t)) / max(np.std(sh_t), 1e-12))
        zp = float((dp_0 - np.mean(sh_p)) / max(np.std(sh_p), 1e-12))
        zt_list.append(zt)
        zp_list.append(zp)
        per_char[cname] = {"z_T2": round(zt, 3), "z_dPhi": round(zp, 3), "std_T2_null": round(float(np.std(sh_t)), 4)}
    stouffer_t = float(np.sum(zt_list) / np.sqrt(len(zt_list)))
    stouffer_p = float(np.sum(zp_list) / np.sqrt(len(zp_list)))
    res_109_1B[cfg_name] = {
        "mean_z_T2": round(float(np.mean(zt_list)), 3),
        "stouffer_Z_T2": round(stouffer_t, 3),
        "mean_z_dPhi": round(float(np.mean(zp_list)), 3),
        "stouffer_Z_dPhi": round(stouffer_p, 3),
        "per_char": per_char,
    }
    print(f"  {cfg_name:<26s} | mean z(T^2%)={np.mean(zt_list):+6.2f} (Stouffer {stouffer_t:+6.2f}sigma) | "
          f"mean z(dPhi)={np.mean(zp_list):+6.2f} (Stouffer {stouffer_p:+6.2f}sigma)")

# --- Control (C): Larger Prime Conductors (q=11,13,17,19,23) vs. Shuffle-ALL & Periodic Mod-q Null ---
print("\n[109.1C] Larger Prime Conductors (chi_11, 13, 17, 19, 23) vs. Shuffle-ALL & Non-Mult Periodic Mod-q Null:")
big_qs = [11, 13, 17, 19, 23]
res_109_1C = {"per_q": {}}
zt_shuf_all, zp_shuf_all = [], []
zt_per_all, zp_per_all = [], []

for qi, q in enumerate(big_qs):
    fn = make_legendre(q)
    Q0 = build_weil_from_primes(M_w, L_val, pr, chi_fn=fn, prime_only=False)
    t2_0, dp_0 = eval_weil_metrics(Q0, J_w)
    signs = np.array([fn(int(p)) for p in pr])
    nz = np.nonzero(signs != 0)[0]

    # Null 1: Shuffle ALL prime signs
    sh_t, sh_p = [], []
    for k in range(n_null):
        rs = np.random.default_rng(109300 + qi * 1000 + k)
        perm = signs.copy()
        perm[nz] = rs.permutation(signs[nz])
        sm = {int(p): int(s) for p, s in zip(pr, perm)}
        Qs = build_weil_from_primes(M_w, L_val, pr, chi_fn=lambda p, m=sm: m[p], prime_only=False)
        tt, dp = eval_weil_metrics(Qs, J_w)
        sh_t.append(tt)
        sh_p.append(dp)
    zt_s = float((t2_0 - np.mean(sh_t)) / max(np.std(sh_t), 1e-12))
    zp_s = float((dp_0 - np.mean(sh_p)) / max(np.std(sh_p), 1e-12))
    zt_shuf_all.append(zt_s)
    zp_shuf_all.append(zp_s)

    # Null 2: Non-multiplicative strictly periodic balanced +/-1 mod-q map
    per_t, per_p = [], []
    true_table = [0] + [fn(r) for r in range(1, q)]
    half_q = (q - 1) // 2
    base_res = np.array([1] * half_q + [-1] * half_q, dtype=int)
    for k in range(n_null):
        rs = np.random.default_rng(109400 + qi * 1000 + k)
        for _ in range(50):
            cand = rs.permutation(base_res)
            # Ensure not identical to true Legendre or its negation
            if not (np.array_equal(cand, true_table[1:]) or np.array_equal(cand, -np.array(true_table[1:]))):
                break
        tbl = [0] + cand.tolist()
        Qp = build_weil_from_primes(M_w, L_val, pr, chi_fn=lambda p, t=tbl, mod=q: t[p % mod], prime_only=False)
        tt, dp = eval_weil_metrics(Qp, J_w)
        per_t.append(tt)
        per_p.append(dp)
    zt_p = float((t2_0 - np.mean(per_t)) / max(np.std(per_t), 1e-12))
    zp_p = float((dp_0 - np.mean(per_p)) / max(np.std(per_p), 1e-12))
    zt_per_all.append(zt_p)
    zp_per_all.append(zp_p)

    res_109_1C["per_q"][f"chi_{q}"] = {
        "T2_pct": round(t2_0, 4), "dPhi": round(dp_0, 4),
        "vs_shuf_z_T2": round(zt_s, 3), "vs_shuf_z_dPhi": round(zp_s, 3),
        "vs_periodic_z_T2": round(zt_p, 3), "vs_periodic_z_dPhi": round(zp_p, 3),
    }
    print(f"  chi_{q:<2d} | vs Shuf-ALL: z(T^2%)={zt_s:+6.2f}, z(dPhi)={zp_s:+6.2f} | "
          f"vs Periodic-Mod-{q}: z(T^2%)={zt_p:+6.2f}, z(dPhi)={zp_p:+6.2f}")

st_s_t = float(np.sum(zt_shuf_all) / np.sqrt(len(zt_shuf_all)))
st_s_p = float(np.sum(zp_shuf_all) / np.sqrt(len(zp_shuf_all)))
st_p_t = float(np.sum(zt_per_all) / np.sqrt(len(zt_per_all)))
st_p_p = float(np.sum(zp_per_all) / np.sqrt(len(zp_per_all)))
res_109_1C["summary"] = {
    "vs_shuf_stouffer_T2": round(st_s_t, 3), "vs_shuf_stouffer_dPhi": round(st_s_p, 3),
    "vs_periodic_stouffer_T2": round(st_p_t, 3), "vs_periodic_stouffer_dPhi": round(st_p_p, 3),
}
print(f"  5-BIG-Q STOUFFER | vs Shuf-ALL: T^2%={st_s_t:+6.2f}sigma, dPhi={st_s_p:+6.2f}sigma | "
      f"vs Periodic-Mod-q: T^2%={st_p_t:+6.2f}sigma, dPhi={st_p_p:+6.2f}sigma")


# =============================================================================
# 109.2 — MODE-BY-MODE SBM KESTEN-STIGUM EDGE MODE (lambda_2) AUDIT
# =============================================================================
print("\n" + "=" * 88)
print("109.2 — MODE-BY-MODE SBM KESTEN-STIGUM EDGE MODE (lambda_2) AUDIT (N=200, 10-GRAPH ENSEMBLE)")
print("=" * 88)

def build_sbm_bethe_hessian(N, c_avg, lam_ks, g=1.5, seed=42):
    r_rng = np.random.default_rng(seed)
    diff = min(2.0 * np.sqrt(max(c_avg * lam_ks, 0.0)), 1.95 * c_avg)
    a = c_avg + 0.5 * diff
    b = c_avg - 0.5 * diff
    p_in = min(a / N, 0.95)
    p_out = min(b / N, 0.95)
    half = N // 2
    R_mat = r_rng.random((N, N))
    comm = np.zeros(N, dtype=int)
    comm[half:] = 1
    same = (comm[:, None] == comm[None, :])
    P = np.where(same, p_in, p_out)
    edges = np.triu(R_mat < P, k=1)
    A = (edges | edges.T).astype(np.float64)
    deg = np.sum(A, axis=1)
    r_bh = np.sqrt(max(c_avg, 1.1))
    twist_scale = g / np.sqrt(N)
    A_dir = np.triu(A, 1) * np.exp(twist_scale) + np.tril(A, -1) * np.exp(-twist_scale)
    Hi = ((r_bh ** 2 - 1.0) * np.eye(N) - r_bh * A_dir + np.diag(deg)).astype(np.complex128)
    sigma_true = np.where(comm == 0, 1.0, -1.0) / np.sqrt(N)
    return Hi, sigma_true


N_sbm = 200
c_sbm = 6.0
n_ens = 10
ks_grid = [0.2, 0.6, 1.0, 1.5, 2.5, 5.0]
res_109_2 = {}

print(f"  {'KS':>4s} | {'Re(lam2)':>9s} | {'Gap(3-2)':>8s} | {'Mode-2 K_2':>10s} | {'Bulk K_med':>10s} | {'K_2/K_med':>9s} | {'N*IPR_2':>7s} | {'|<sig,v2>|':>10s}")
print("  " + "-" * 86)

for ks in ks_grid:
    lam2_l, gap_l, k2_l, kmed_l, nipr2_l, ov_l = [], [], [], [], [], []
    for e_idx in range(n_ens):
        Hi, sig = build_sbm_bethe_hessian(N_sbm, c_sbm, ks, g=1.5, seed=109500 + int(ks * 100) + e_idx)
        w, vl, vr = eig(Hi, left=True, right=True)
        order = np.argsort(np.real(w))
        w = w[order]
        vl = vl[:, order]
        vr = vr[:, order]
        vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
        vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
        ov_bi = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
        K_all = 1.0 / (ov_bi ** 2)

        # Mode index 1 is lambda_2 (2nd smallest real part, after Perron mode index 0)
        lam2_l.append(float(np.real(w[1])))
        gap_l.append(float(np.real(w[2] - w[1])))
        k2_l.append(float(K_all[1]))
        kmed_l.append(float(np.median(K_all)))
        nipr2_l.append(float(N_sbm * np.sum(np.abs(vr_n[:, 1]) ** 4)))
        ov_l.append(float(np.abs(np.vdot(sig, vr_n[:, 1]))))

    m_lam2 = float(np.mean(lam2_l))
    m_gap = float(np.mean(gap_l))
    m_k2 = float(np.median(k2_l))
    m_kmed = float(np.median(kmed_l))
    m_nipr2 = float(np.median(nipr2_l))
    m_ov = float(np.mean(ov_l))
    ratio = m_k2 / max(m_kmed, 1e-12)
    res_109_2[f"KS={ks}"] = {
        "Re_lam2_mean": round(m_lam2, 4),
        "gap_3_2_mean": round(m_gap, 4),
        "K2_median": round(m_k2, 4),
        "K2_mean": round(float(np.mean(k2_l)), 4),
        "K_bulk_median": round(m_kmed, 4),
        "K2_over_Kbulk": round(ratio, 3),
        "N_IPR_2_median": round(m_nipr2, 3),
        "community_overlap_mean": round(m_ov, 4),
    }
    print(f"  {ks:4.1f} | {m_lam2:+9.3f} | {m_gap:8.3f} | {m_k2:10.3f} | {m_kmed:10.3f} | {ratio:8.2f}x | {m_nipr2:7.2f} | {m_ov:10.3f}")

elapsed = time.perf_counter() - t0
out = {
    "pass": 109,
    "elapsed_s": round(elapsed, 2),
    "109_1A_prime_only_vs_full": res_109_1A,
    "109_1B_surgical_prime_lock": res_109_1B,
    "109_1C_larger_conductors": res_109_1C,
    "109_2_sbm_edge_mode": res_109_2,
}
out_path = os.path.join(SCRIPT_DIR, "pass109_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)

print(f"\nPass 109 completed in {elapsed:.2f}s -> saved {os.path.basename(out_path)}")
