#!/usr/bin/env python3
"""
Chronostic Astrarium v4 — Helic Edition (4,032 Live Clocks) Arithmetic Stationarity,
Elliptic Curve Sato-Tate (Rank 0/1/2), & PNT-Unfolding Audit for weil_neumann_lift.py.

Mounts multi-curve Frobenius traces (11a1, 37a1, 389a1), Raw Prime Gaps, PNT-Unfolded Prime
Gaps (g_k / log p_k), and an IID Exponential/Poisson Null onto the 4 tetrahedral Counterpoints
of Chronostic Astrarium v4 — Helic Edition:
  - Member A (Base): Raw 4-channel state x(k)
  - Member B (Base): Lag-1 delayed state x(k - 1)
  - Member C (Base): First-difference innovation dx(k)
  - Member D (Apex): Second-difference curvature d^2 x(k) (untouched by the A-B-C ring;
                     recovered indirectly to ~1e-14 closure)

Anchors home strictly on early prime blocks (blocks 0..1), then steps sequentially through
mid (block 2) -> late (block 4) prime blocks so both 336-seat Find-Peak / Apex chiral wave
and mid->late inner_motion turn_deg are measured live.

Requires a local Chronostic Astrarium v4 Helic Edition kit (set ASTRARIUM_V4_DIR or place
Chronostic-Astrarium-v4-Helic-Edition-Linux-CPU alongside this repository).
"""
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
GA_ROOT = ROOT.parent / "guardian-angel"
if GA_ROOT.is_dir() and str(GA_ROOT) not in sys.path:
    sys.path.insert(0, str(GA_ROOT))

import weil_neumann_lift as wnl
from guardian_angel_v4_helic import V4HelicFieldDecoder, to_v4_member_frame


def build_4member_block(mat):
    x = np.asarray(mat, dtype=np.float64)
    lag1 = np.roll(x, 1, axis=0)
    dx = np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)])
    d2 = np.vstack([np.zeros((2, x.shape[1])), np.diff(x, n=2, axis=0)])
    return x, lag1, dx, d2


def pack_v4_block(A, B, C, D, stats, seed):
    def norm(M, mu, sd):
        return (M - mu) / sd
    return np.stack([
        to_v4_member_frame(norm(A, *stats[0]), "generic", seed + 1),
        to_v4_member_frame(norm(B, *stats[1]), "generic", seed + 2),
        to_v4_member_frame(norm(C, *stats[2]), "generic", seed + 3),
        to_v4_member_frame(norm(D, *stats[3]), "generic", seed + 4),
    ], axis=0)


def eval_v4_early_vs_late(dec, name, series_mat, seed_base):
    W = 200
    b0 = build_4member_block(series_mat[0:W])
    b1 = build_4member_block(series_mat[W:2 * W])
    b_mid = build_4member_block(series_mat[2 * W:3 * W])
    b_late = build_4member_block(series_mat[4 * W:5 * W])

    stats = []
    for k in range(4):
        cat = np.vstack([b0[k], b1[k]])
        mu = np.median(cat, axis=0)
        sd = np.std(cat, axis=0)
        sd = np.where(sd < 1e-6, 1.0, sd)
        stats.append((mu, sd))

    home = np.stack([
        pack_v4_block(*b0, stats, seed=seed_base + 10),
        pack_v4_block(*b1, stats, seed=seed_base + 20),
    ], axis=0)

    dec.lock_home(home)
    r_mid = dec.step_decode(pack_v4_block(*b_mid, stats, seed=seed_base + 30))
    r_late = dec.step_decode(pack_v4_block(*b_late, stats, seed=seed_base + 40))

    mc_k, mc_v = max(r_late["contact_load"].items(), key=lambda kv: kv[1])
    pk_m = f"{r_mid['peak_336_val']:5.2f}@{r_mid['peak_336_loc']}"
    pk_l = f"{r_late['peak_336_val']:5.2f}@{r_late['peak_336_loc']}"
    td = r_late["inner_motion"]["turn_deg"][3] if r_late.get("inner_motion") else 0.0
    print(
        f"{name:24s} | {pk_m:>16s} | {pk_l:>16s} | {td:6.1f} | "
        f"{r_late['chiral_wave'][3]:8.4f} | {r_late['quad_wave'][3]:6.4f} | "
        f"{mc_k}:{mc_v:5.2f} | {r_late['indirect_D_err']:7.1e}",
        flush=True,
    )


def main():
    t0 = time.perf_counter()
    print("=== Chronostic Astrarium v4 — Helic Edition (4,032 Clocks) Arithmetic & PNT-Unfolding Audit ===", flush=True)
    print("Tetrahedron: A=State x | B=Lag-1 | C=Innovation dx | D=Curvature d^2x Apex\n", flush=True)

    primes = wnl.sieve_primes(30000)
    p_sub = primes[:1200]
    ap_11 = wnl.elliptic_curve_ap(0, -1, 1, -10, -20, p_sub)
    ap_37 = wnl.elliptic_curve_ap(0, 0, 1, -1, 0, p_sub)
    ap_389 = wnl.elliptic_curve_ap(0, 1, 1, -2, 0, p_sub)

    p_f = p_sub.astype(np.float64)
    sato = np.column_stack([
        np.array([ap_11[int(p)] / (2.0 * np.sqrt(p)) for p in p_f]),
        np.array([ap_37[int(p)] / (2.0 * np.sqrt(p)) for p in p_f]),
        np.array([ap_389[int(p)] / (2.0 * np.sqrt(p)) for p in p_f]),
        np.array([(ap_389[int(p)] - ap_11[int(p)]) / (2.0 * np.sqrt(p)) for p in p_f]),
    ])

    gaps = np.diff(primes[:1205]).astype(np.float64)
    unfolded = gaps / np.log(primes[:1204].astype(np.float64))

    def embed4(g):
        return np.column_stack([g[:-3], g[1:-2], g[2:-1], g[3:]])

    raw_mat = embed4(gaps)
    unf_mat = embed4(unfolded)
    rg = np.random.default_rng(42)
    iid_mat = rg.exponential(1.0, size=unf_mat.shape)

    dec = V4HelicFieldDecoder()
    print(
        f"{'Arithmetic Series':24s} | {'Mid peak336':>16s} | {'Late peak336':>16s} | {'D_turn':>6s} | "
        f"{'chiral_D':>8s} | {'quad_D':>6s} | {'max_cnt':>8s} | {'ind_D':>7s}",
        flush=True,
    )
    print("-" * 116, flush=True)
    eval_v4_early_vs_late(dec, "Elliptic_SatoTate_R012", sato, 100)
    eval_v4_early_vs_late(dec, "Raw_Prime_Gaps", raw_mat, 200)
    eval_v4_early_vs_late(dec, "PNT_Unfolded_Prime_Gaps", unf_mat, 300)
    eval_v4_early_vs_late(dec, "IID_Poisson_Null", iid_mat, 400)
    print(f"\nCompleted 4-series (8 windows) 4,032-clock Arithmetic Audit in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
