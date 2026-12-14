#!/usr/bin/env python3
"""
Pass 113: Pushing Both Combined Mathematical Operators Into Hard Regimes —
  113.1: Stress-Testing Combined Operator #3 (Twist-Free Hashimoto B_{+-J} Real-Axis + Petermann Ratio Detector)
         (A) Degree-Corrected / Hub-Corrupted SBM (DC-SBM, heavy-tailed node weights, q=1 Null, q=2, q=3; N=150, c=4.5):
             Head-to-head against Adjacency A, Naive sqrt(c) Hashimoto, and Exact c_eff Hashimoto!
         (B) Finite-Size Scaling of Signed Hashimoto B_{+-J} across the EXACT analytical sparse spin-glass threshold
             p_c = 0.5*(1 - 1/sqrt(c)) = 0.250 (c=4.0) for N = 80, 140, 200 across p = 0.10 -> 0.35!
  113.2: Scaling Up Combined Operator #2 — The 2D Quantum Phase Compass (Xi = T^2%/F_NA, Pi = T^2%*F_NA)
         on 3D Anderson Localization across L = 4, 5, 6 (N = 64, 125, 216; 4 seeds each) across W_c ~ 16.5!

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

t0_all = time.perf_counter()

# =============================================================================
# SHARED HASHIMOTO HELPERS
# =============================================================================
def build_hashimoto_from_edges(N, edges_with_signs):
    dir_edges = []
    for u, v, sgn in edges_with_signs:
        dir_edges.append((u, v, sgn))
        dir_edges.append((v, u, sgn))
    m2 = len(dir_edges)
    if m2 == 0:
        return np.zeros((1, 1)), []
    B = np.zeros((m2, m2), dtype=np.float64)
    out_by_v = [[] for _ in range(N)]
    for idx, (u, v, sgn) in enumerate(dir_edges):
        out_by_v[u].append((idx, v, sgn))
    for i_e, (u, v, _) in enumerate(dir_edges):
        for j_e, x, sgn_j in out_by_v[v]:
            if x != u:
                B[i_e, j_e] = sgn_j
    return B, dir_edges


def analyze_hashimoto(B, exclude_perron=True, ratio_thresh=0.22):
    w, vl, vr = eig(B, left=True, right=True)
    order = np.argsort(-np.real(w))
    w = w[order]; vl = vl[:, order]; vr = vr[:, order]
    vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
    vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
    ov_bi = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
    K_all = 1.0 / (ov_bi ** 2)
    K_bulk = float(np.median(K_all))
    start_idx = 1 if exclude_perron else 0
    detected = []
    for k in range(start_idx, min(start_idx + 12, len(w))):
        re_v = float(np.real(w[k]))
        im_v = float(abs(np.imag(w[k])))
        rk = float(K_all[k] / max(K_bulk, 1e-12))
        if re_v > 1.05 and im_v < 1e-6 and rk < ratio_thresh:
            detected.append({"idx": k, "Re_lam": re_v, "K": float(K_all[k]), "K_ratio": rk})
    return detected, w, vr_n, K_all, K_bulk


# =============================================================================
# 113.1A — DEGREE-CORRECTED / HUB-CORRUPTED SBM STRESS TEST (DC-SBM)
# =============================================================================
print("=" * 92)
print("113.1A — DEGREE-CORRECTED / HUB-CORRUPTED SBM STRESS TEST (N=150, c=4.5, Heavy-Tail Hubs)")
print("=" * 92)

N_dc, c_dc = 150, 4.5
dcsbm_res = {}
for q_comm, label in [(1, "DC_q1_Null"), (2, "DC_q2_SBM"), (3, "DC_q3_SBM")]:
    c_comb, c_naive_h, c_ceff_h, c_adj = [], [], [], []
    deg_ratios = []
    for ei in range(5):
        rng = np.random.default_rng(113100 + q_comm * 100 + ei)
        comm = np.repeat(np.arange(q_comm), N_dc // q_comm)
        if len(comm) < N_dc:
            comm = np.concatenate([comm, np.full(N_dc - len(comm), q_comm - 1)])
        # Strong degree heterogeneity: log-normal weights (hubs ~6-10x average degree!)
        theta = np.exp(rng.normal(0.0, 0.75, size=N_dc))
        theta /= np.mean(theta)
        if q_comm == 1:
            p_in = p_out = c_dc / N_dc
        else:
            p_out = 0.45 / N_dc
            p_in = (q_comm * c_dc - (q_comm - 1) * 0.45) / N_dc
        same = (comm[:, None] == comm[None, :])
        P_base = np.where(same, p_in, p_out)
        P = np.minimum(P_base * np.outer(theta, theta), 0.92)
        R_mat = rng.random((N_dc, N_dc))
        eu = np.argwhere(np.triu(R_mat < P, k=1))
        edges_s = [(int(u), int(v), 1.0) for u, v in eu]
        A = np.zeros((N_dc, N_dc), dtype=np.float64)
        for u, v, _ in edges_s:
            A[u, v] = A[v, u] = 1.0
        deg = A.sum(axis=1)
        c_est = float(np.mean(deg))
        c_eff = float(np.mean(deg ** 2) / max(c_est, 1e-12) - 1.0)
        deg_ratios.append(c_eff / max(c_est, 1e-12))

        B, _ = build_hashimoto_from_edges(N_dc, edges_s)
        det, w, _, _, _ = analyze_hashimoto(B, exclude_perron=True, ratio_thresh=0.22)
        c_comb.append(1 + len(det))
        n_nh = sum(1 for k in range(1, min(13, len(w))) if abs(np.imag(w[k])) < 1e-6 and np.real(w[k]) > np.sqrt(max(c_est, 1.0)))
        c_naive_h.append(1 + n_nh)
        n_ch = sum(1 for k in range(1, min(13, len(w))) if abs(np.imag(w[k])) < 1e-6 and np.real(w[k]) > np.sqrt(max(c_eff, 1.0)))
        c_ceff_h.append(1 + n_ch)
        evals_A = np.sort(np.linalg.eigvalsh(A))[::-1]
        n_adj = sum(1 for k in range(1, 13) if evals_A[k] > 2.0 * np.sqrt(max(c_est, 1.0)))
        c_adj.append(1 + n_adj)

    dcsbm_res[label] = {
        "true_q": q_comm, "mean_ceff_over_c": round(float(np.mean(deg_ratios)), 2),
        "combined_q": c_comb, "combined_acc": round(float(np.mean([x == q_comm for x in c_comb])), 2),
        "naive_sqrt_c_q": c_naive_h, "naive_acc": round(float(np.mean([x == q_comm for x in c_naive_h])), 2),
        "ceff_hashimoto_q": c_ceff_h, "ceff_acc": round(float(np.mean([x == q_comm for x in c_ceff_h])), 2),
        "adj_2sqrt_c_q": c_adj, "adj_acc": round(float(np.mean([x == q_comm for x in c_adj])), 2),
    }
    r = dcsbm_res[label]
    print(f"  {label:<11s} (c_eff/c={r['mean_ceff_over_c']:.2f}x) | "
          f"Combined={r['combined_q']} ({100*r['combined_acc']:5.1f}%) | "
          f"Naive_H={r['naive_sqrt_c_q']} ({100*r['naive_acc']:5.1f}%) | "
          f"c_eff_H={r['ceff_hashimoto_q']} ({100*r['ceff_acc']:5.1f}%) | "
          f"Adj={r['adj_2sqrt_c_q']} ({100*r['adj_acc']:5.1f}%)")


# =============================================================================
# 113.1B — FINITE-SIZE SCALING OF SIGNED HASHIMOTO B_{+-J} ACROSS EXACT p_c = 0.250
# =============================================================================
print("\n" + "=" * 92)
print("113.1B — FINITE-SIZE SCALING OF SIGNED HASHIMOTO B_{+-J} ACROSS EXACT p_c = 0.250 (c=4.0)")
print("=" * 92)

p_grid = [0.10, 0.15, 0.20, 0.23, 0.25, 0.28, 0.35]
N_list_sg = [80, 140, 200]
sg_fss = {}
print(f"  {'p_frust':>7s} | {'N=80 K1/Kb (ov)':>17s} | {'N=140 K1/Kb (ov)':>18s} | {'N=200 K1/Kb (ov)':>18s} | {'N=200 |Im(l1)|':>14s}")
print("  " + "-" * 86)

for p_f in p_grid:
    row = {}
    for N_g in N_list_sg:
        rk_l, ov_l, im_l = [], [], []
        n_e = 5 if N_g < 200 else 4
        for ei in range(n_e):
            rng = np.random.default_rng(113200 + N_g * 100 + int(p_f * 1000) + ei)
            sigma = rng.choice([-1.0, 1.0], size=N_g)
            sigma_n = sigma / np.sqrt(N_g)
            R_mat = rng.random((N_g, N_g))
            eu = np.argwhere(np.triu(R_mat < (4.0 / N_g), k=1))
            edges_sg = [(int(u), int(v), float((-1.0 if rng.random() < p_f else 1.0) * sigma[u] * sigma[v])) for u, v in eu]
            B_sg, dir_e = build_hashimoto_from_edges(N_g, edges_sg)
            _, w, vr_n, K_all, K_bulk = analyze_hashimoto(B_sg, exclude_perron=False)
            rk_l.append(float(K_all[0] / max(K_bulk, 1e-12)))
            im_l.append(float(abs(np.imag(w[0]))))
            v_node = np.zeros(N_g, dtype=np.complex128)
            for idx_e, (_, v_to, _) in enumerate(dir_e):
                v_node[v_to] += vr_n[idx_e, 0]
            v_node /= max(np.linalg.norm(v_node), 1e-15)
            ov_l.append(float(abs(np.vdot(sigma_n, v_node))))
        row[f"N={N_g}"] = {
            "K1_over_Kbulk": round(float(np.median(rk_l)), 3),
            "overlap": round(float(np.mean(ov_l)), 3),
            "Im_lam1": round(float(np.mean(im_l)), 3),
        }
    sg_fss[f"p={p_f:.2f}"] = row
    print(f"  {p_f:7.2f} | {row['N=80']['K1_over_Kbulk']:7.3f}x ({row['N=80']['overlap']:.3f}) | "
          f"{row['N=140']['K1_over_Kbulk']:8.3f}x ({row['N=140']['overlap']:.3f}) | "
          f"{row['N=200']['K1_over_Kbulk']:8.3f}x ({row['N=200']['overlap']:.3f}) | "
          f"{row['N=200']['Im_lam1']:14.3f}")


# =============================================================================
# 113.2 — SCALING UP THE 2D QUANTUM PHASE COMPASS (Xi, Pi) ON 3D ANDERSON (L=4,5,6)
# =============================================================================
print("\n" + "=" * 92)
print("113.2 — 3D ANDERSON FINITE-SIZE SCALING OF QUANTUM COMPASS (L=4, 5, 6 across W_c ~ 16.5)")
print("=" * 92)


def build_3d_anderson_H(L, W, twist_x=0.0, twist_y=0.0, g_im=0.0, seed=1133):
    rng = np.random.default_rng(seed)
    N = L ** 3
    H = np.zeros((N, N), dtype=np.complex128)
    onsite = rng.uniform(-0.5, 0.5, size=N)
    tx_f = -1.0 * np.exp(1j * (twist_x / L) + (g_im / L))
    tx_b = -1.0 * np.exp(-1j * (twist_x / L) - (g_im / L))
    ty_f = -1.0 * np.exp(1j * (twist_y / L))
    ty_b = np.conj(ty_f)
    for x in range(L):
        for y in range(L):
            for z in range(L):
                i = x * L * L + y * L + z
                H[i, i] = W * onsite[i]
                jx = ((x + 1) % L) * L * L + y * L + z
                jy = x * L * L + ((y + 1) % L) * L + z
                jz = x * L * L + y * L + ((z + 1) % L)
                H[i, jx] += tx_f; H[jx, i] += tx_b
                H[i, jy] += ty_f; H[jy, i] += ty_b
                H[i, jz] += -1.0; H[jz, i] += -1.0
    return H


def eval_anderson_compass(L, W, seeds, g_im=1.2, sub_k=4, dtheta=0.12):
    N = L ** 3
    mid = N // 2 - sub_k // 2
    pts = [(0.0, 0.0), (dtheta, 0.0), (dtheta, dtheta), (0.0, dtheta)]
    t2_l, fna_l, xi_l, pi_l, nipr_l = [], [], [], [], []
    for sd in seeds:
        Hi = build_3d_anderson_H(L, W, g_im=g_im, seed=sd)
        t2 = osv2.sense_schur_gram_anatomy(Hi)["T2_pct"]
        frames = []
        v0_ref = None
        for idx_p, (tx, ty) in enumerate(pts):
            Hp = build_3d_anderson_H(L, W, twist_x=tx, twist_y=ty, g_im=0.0, seed=sd)
            _, vp = np.linalg.eigh(Hp)
            if idx_p == 0:
                v0_ref = vp
            frames.append(vp[:, mid:mid + sub_k])
        nipr = float(N * np.median(np.sum(np.abs(v0_ref) ** 4, axis=0)))
        W_loop = np.eye(sub_k, dtype=np.complex128)
        for k in range(4):
            M = frames[k].conj().T @ frames[(k + 1) % 4]
            u, _, vh = np.linalg.svd(M)
            W_loop = W_loop @ (u @ vh)
        fna = float(np.linalg.norm(W_loop - np.eye(sub_k), 'fro') / (dtheta ** 2))
        t2_l.append(t2)
        fna_l.append(fna)
        xi_l.append(t2 / max(fna, 1e-6))
        pi_l.append(t2 * fna)
        nipr_l.append(nipr)
    return {
        "T2_pct": round(float(np.median(t2_l)), 4),
        "F_NA": round(float(np.median(fna_l)), 5),
        "Xi": round(float(np.median(xi_l)), 3),
        "Pi": round(float(np.median(pi_l)), 5),
        "N_IPR": round(float(np.median(nipr_l)), 2),
    }


W_grid = [4.0, 10.0, 14.0, 16.5, 19.0, 24.0, 30.0]
L_grid_and = [4, 5, 6]
and_fss = {}

print(f"  {'W':>5s} | {'L=4 T2 / F_NA / Pi':>24s} | {'L=5 T2 / F_NA / Pi':>24s} | {'L=6 T2 / F_NA / Pi':>24s} | {'d(log Pi)/dL':>12s}")
print("  " + "-" * 102)

for W_v in W_grid:
    row = {}
    for L_v in L_grid_and:
        seeds_l = [113300 + L_v * 100 + k for k in range(4)]
        row[f"L={L_v}"] = eval_anderson_compass(L_v, W_v, seeds_l)
    log_pis = [np.log(max(row[f"L={L_v}"]["Pi"], 1e-9)) for L_v in L_grid_and]
    slope_pi = float(np.polyfit(L_grid_and, log_pis, 1)[0])
    log_fna = [np.log(max(row[f"L={L_v}"]["F_NA"], 1e-9)) for L_v in L_grid_and]
    slope_fna = float(np.polyfit(L_grid_and, log_fna, 1)[0])
    log_t2 = [np.log(max(row[f"L={L_v}"]["T2_pct"], 1e-9)) for L_v in L_grid_and]
    slope_t2 = float(np.polyfit(L_grid_and, log_t2, 1)[0])
    row["d_logPi_dL"] = round(slope_pi, 3)
    row["d_logFNA_dL"] = round(slope_fna, 3)
    row["d_logT2_dL"] = round(slope_t2, 3)
    and_fss[f"W={W_v:.1f}"] = row
    r4, r5, r6 = row["L=4"], row["L=5"], row["L=6"]
    print(f"  {W_v:5.1f} | {r4['T2_pct']:5.2f}% / {r4['F_NA']:6.3f} / {r4['Pi']:7.4f} | "
          f"{r5['T2_pct']:5.2f}% / {r5['F_NA']:6.3f} / {r5['Pi']:7.4f} | "
          f"{r6['T2_pct']:5.2f}% / {r6['F_NA']:6.3f} / {r6['Pi']:7.4f} | {slope_pi:+12.3f}")

print("\n  Finite-Size RG Slopes d(log O)/dL across W_c ~ 16.5:")
for W_v in W_grid:
    r = and_fss[f"W={W_v:.1f}"]
    print(f"    W={W_v:4.1f}: d(log T^2)/dL={r['d_logT2_dL']:+6.3f} | d(log F_NA)/dL={r['d_logFNA_dL']:+6.3f} | "
          f"d(log Pi)/dL={r['d_logPi_dL']:+6.3f} | L=6 Xi={r['L=6']['Xi']:8.2f}, N*IPR={r['L=6']['N_IPR']:6.2f}")

elapsed = time.perf_counter() - t0_all
out = {
    "pass": 113, "elapsed_s": round(elapsed, 2),
    "113_1A_dcsbm_stress": dcsbm_res,
    "113_1B_sg_fss_pc025": sg_fss,
    "113_2_anderson_compass_fss": and_fss,
}
out_path = os.path.join(SCRIPT_DIR, "pass113_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 113 completed in {elapsed:.2f}s -> saved {os.path.basename(out_path)}")
