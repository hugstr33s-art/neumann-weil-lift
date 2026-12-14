#!/usr/bin/env python3
"""
Pass 114: Final Pre-Sync Push on Both Combined Mathematical Operators —
  114.1: Combined Operator #3 (Twist-Free Hashimoto B Real-Axis + Petermann Ratio Detector)
         on Planted k-Clique Detection & Vertex Recovery in Sparse Random Graphs (N=150, c=4.0, k=0,4,5,6,7,8):
         Tests zero-parameter detection rate AND Precision@k vertex recovery vs. Adjacency A & Naive Hashimoto!
  114.2: Combined Operator #2 (3D Anderson Quantum Phase Compass pushed to L=7, 343x343, 4 seeds each)
         across W = 8.0 -> 28.0 (zooming on exact W_c ~ 16.54):
         Tests dimensionless G_Schur = L^2 * T^2%, F_NA, raw Pi = T^2%*F_NA, and Pi_dim = L^2*T^2%*F_NA
         to locate the exact finite-size RG crossing W_c*!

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
# 114.1 — PLANTED k-CLIQUE DETECTION & VERTEX RECOVERY VIA HASHIMOTO DETECTOR
# =============================================================================
print("=" * 94)
print("114.1 — PLANTED k-CLIQUE DETECTION & RECOVERY VIA TWIST-FREE HASHIMOTO DETECTOR (N=150, c=4.0)")
print("=" * 94)


def build_hashimoto_unsigned(N, edges):
    dir_edges = []
    for u, v in edges:
        dir_edges.append((u, v))
        dir_edges.append((v, u))
    m2 = len(dir_edges)
    B = np.zeros((m2, m2), dtype=np.float64)
    out_by_v = [[] for _ in range(N)]
    for idx, (u, v) in enumerate(dir_edges):
        out_by_v[u].append((idx, v))
    for i_e, (u, v) in enumerate(dir_edges):
        for j_e, x in out_by_v[v]:
            if x != u:
                B[i_e, j_e] = 1.0
    return B, dir_edges


N_cl, c_cl = 150, 4.0
k_grid = [0, 4, 5, 6, 7, 8]
clique_res = {}

print(f"  {'k_clq':>5s} | {'Comb Det%':>9s} | {'NaiveH%':>7s} | {'Adj2sc%':>7s} | {'Mode-2 K2/Kb':>12s} | {'|Im(l2)|':>8s} | {'Hash Prec@k':>11s} | {'Adj Prec@k':>10s}")
print("  " + "-" * 90)

for k_cl in k_grid:
    det_c, det_nh, det_adj = [], [], []
    rk2_l, im2_l, prec_h, prec_a = [], [], [], []
    for ei in range(5):
        rng = np.random.default_rng(114100 + k_cl * 100 + ei)
        R_mat = rng.random((N_cl, N_cl))
        adj = np.triu(R_mat < (c_cl / N_cl), k=1)
        clique_nodes = set(range(k_cl))
        if k_cl >= 2:
            for u in range(k_cl):
                for v in range(u + 1, k_cl):
                    adj[u, v] = True
        eu = np.argwhere(adj)
        edges = [(int(u), int(v)) for u, v in eu]
        A = (adj | adj.T).astype(np.float64)
        c_est = 2.0 * len(edges) / N_cl

        B, dir_e = build_hashimoto_unsigned(N_cl, edges)
        w, vl, vr = eig(B, left=True, right=True)
        order = np.argsort(-np.real(w))
        w = w[order]; vl = vl[:, order]; vr = vr[:, order]
        vl_n = vl / np.maximum(np.linalg.norm(vl, axis=0, keepdims=True), 1e-15)
        vr_n = vr / np.maximum(np.linalg.norm(vr, axis=0, keepdims=True), 1e-15)
        ov_bi = np.clip(np.abs(np.sum(np.conj(vl_n) * vr_n, axis=0)), 1e-12, 1.0)
        K_all = 1.0 / (ov_bi ** 2)
        K_bulk = float(np.median(K_all))

        # Check non-Perron mode k=1 (lambda_2)
        re2, im2 = float(np.real(w[1])), float(abs(np.imag(w[1])))
        rk2 = float(K_all[1] / max(K_bulk, 1e-12))
        rk2_l.append(rk2); im2_l.append(im2)

        found_c = (re2 > 1.05) and (im2 < 1e-6) and (rk2 < 0.22)
        found_nh = (im2 < 1e-6) and (re2 > np.sqrt(max(c_est, 1.0)))
        ev_A, evec_A = np.linalg.eigh(A)
        found_adj = (ev_A[-2] > 2.0 * np.sqrt(max(c_est, 1.0)))
        det_c.append(int(found_c)); det_nh.append(int(found_nh)); det_adj.append(int(found_adj))

        if k_cl > 0:
            # Vertex recovery from Hashimoto mode 1 (or Perron mode 0 if clique dominates Perron!)
            best_p_h = 0.0
            for m_idx in (0, 1):
                v_node = np.zeros(N_cl, dtype=np.complex128)
                for idx_e, (_, v_to) in enumerate(dir_e):
                    v_node[v_to] += vr_n[idx_e, m_idx]
                top_k = set(np.argsort(-np.abs(v_node))[:k_cl].tolist())
                best_p_h = max(best_p_h, len(top_k & clique_nodes) / k_cl)
            prec_h.append(best_p_h)

            best_p_a = 0.0
            for m_idx in (-1, -2):
                top_k_a = set(np.argsort(-np.abs(evec_A[:, m_idx]))[:k_cl].tolist())
                best_p_a = max(best_p_a, len(top_k_a & clique_nodes) / k_cl)
            prec_a.append(best_p_a)

    # For k=0 (null), "Det%" is False Positive Rate!
    clique_res[f"k={k_cl}"] = {
        "comb_det_pct": round(100.0 * float(np.mean(det_c)), 1),
        "naive_h_det_pct": round(100.0 * float(np.mean(det_nh)), 1),
        "adj_det_pct": round(100.0 * float(np.mean(det_adj)), 1),
        "K2_over_Kbulk_med": round(float(np.median(rk2_l)), 3),
        "Im_lam2_mean": round(float(np.mean(im2_l)), 3),
        "hash_prec_at_k": round(100.0 * float(np.mean(prec_h)), 1) if k_cl > 0 else None,
        "adj_prec_at_k": round(100.0 * float(np.mean(prec_a)), 1) if k_cl > 0 else None,
    }
    r = clique_res[f"k={k_cl}"]
    ph_s = f"{r['hash_prec_at_k']:10.1f}%" if k_cl > 0 else f"{'N/A (null)':>11s}"
    pa_s = f"{r['adj_prec_at_k']:9.1f}%" if k_cl > 0 else f"{'N/A (null)':>10s}"
    print(f"  {k_cl:5d} | {r['comb_det_pct']:8.1f}% | {r['naive_h_det_pct']:6.1f}% | {r['adj_det_pct']:6.1f}% | "
          f"{r['K2_over_Kbulk_med']:11.3f}x | {r['Im_lam2_mean']:8.3f} | {ph_s} | {pa_s}")


# =============================================================================
# 114.2 — 3D ANDERSON QUANTUM COMPASS PUSHED TO L=7 (343x343) ACROSS W_c ~ 16.54
# =============================================================================
print("\n" + "=" * 94)
print("114.2 — 3D ANDERSON QUANTUM COMPASS PUSHED TO L=7 (L=4,5,6,7; 343x343) ACROSS W_c ~ 16.54")
print("=" * 94)


def build_3d_anderson_H(L, W, twist_x=0.0, twist_y=0.0, g_im=0.0, seed=1142):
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


def eval_anderson_L(L, W, seeds, g_im=1.2, sub_k=4, dtheta=0.12):
    N = L ** 3
    mid = N // 2 - sub_k // 2
    pts = [(0.0, 0.0), (dtheta, 0.0), (dtheta, dtheta), (0.0, dtheta)]
    gs_l, fna_l, pi_l, pidim_l, nipr_l = [], [], [], [], []
    for sd in seeds:
        Hi = build_3d_anderson_H(L, W, g_im=g_im, seed=sd)
        t2 = osv2.sense_schur_gram_anatomy(Hi)["T2_pct"]
        gs = (L ** 2) * t2  # Dimensionless Schur conductance L^2 * T^2%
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
        gs_l.append(gs); fna_l.append(fna)
        pi_l.append(t2 * fna); pidim_l.append(gs * fna); nipr_l.append(nipr)
    return {
        "G_schur": round(float(np.median(gs_l)), 3),
        "F_NA": round(float(np.median(fna_l)), 5),
        "Pi": round(float(np.median(pi_l)), 5),
        "Pi_dim": round(float(np.median(pidim_l)), 4),
        "N_IPR": round(float(np.median(nipr_l)), 2),
    }


W_grid = [8.0, 12.0, 15.0, 16.5, 18.0, 22.0, 28.0]
L_grid = [4, 5, 6, 7]
and_L7 = {}

print(f"  {'W':>5s} | {'L=4 Pi_dim':>10s} | {'L=5 Pi_dim':>10s} | {'L=6 Pi_dim':>10s} | {'L=7 Pi_dim':>10s} | {'d(log Pi_d)/dL':>14s} | {'L=7 G_Schur':>11s} | {'L=7 N*IPR':>9s}")
print("  " + "-" * 98)

slopes_pidim, slopes_pi = [], []
for W_v in W_grid:
    row = {}
    for L_v in L_grid:
        n_s = 4 if L_v < 7 else 3
        seeds_l = [114200 + L_v * 100 + k for k in range(n_s)]
        row[f"L={L_v}"] = eval_anderson_L(L_v, W_v, seeds_l)
    log_pid = [np.log(max(row[f"L={L_v}"]["Pi_dim"], 1e-9)) for L_v in L_grid]
    log_pi = [np.log(max(row[f"L={L_v}"]["Pi"], 1e-9)) for L_v in L_grid]
    sp_d = float(np.polyfit(L_grid, log_pid, 1)[0])
    sp_r = float(np.polyfit(L_grid, log_pi, 1)[0])
    row["d_logPiDim_dL"] = round(sp_d, 3)
    row["d_logPi_dL"] = round(sp_r, 3)
    slopes_pidim.append(sp_d); slopes_pi.append(sp_r)
    and_L7[f"W={W_v:.1f}"] = row
    print(f"  {W_v:5.1f} | {row['L=4']['Pi_dim']:10.3f} | {row['L=5']['Pi_dim']:10.3f} | "
          f"{row['L=6']['Pi_dim']:10.3f} | {row['L=7']['Pi_dim']:10.3f} | {sp_d:+14.3f} | "
          f"{row['L=7']['G_schur']:11.2f} | {row['L=7']['N_IPR']:9.2f}")

dr_pidim_L7 = and_L7["W=8.0"]["L=7"]["Pi_dim"] / max(and_L7["W=28.0"]["L=7"]["Pi_dim"], 1e-9)
print(f"\n  L=7 (343x343) Dynamic Range (W=8 -> 28): Pi_dim = {dr_pidim_L7:.1f}x")

elapsed = time.perf_counter() - t0_all
out = {
    "pass": 114, "elapsed_s": round(elapsed, 2),
    "114_1_planted_clique": clique_res,
    "114_2_anderson_L7": and_L7,
    "114_2_L7_dr_Pi_dim": round(dr_pidim_L7, 2),
}
out_path = os.path.join(SCRIPT_DIR, "pass114_results.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(out, f, indent=2)
print(f"\nPass 114 completed in {elapsed:.2f}s -> saved {os.path.basename(out_path)}")
