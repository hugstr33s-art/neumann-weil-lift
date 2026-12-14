#!/usr/bin/env python3
"""
Chronostic Astrarium v2.3.0 (7-Sphere Hepta-Sphere = 84 Clocks) — Arithmetic Stationarity,
Elliptic Curve Sato-Tate (Rank 0/1/2), & PNT-Unfolding Audit for weil_neumann_lift.py.

Mounts multi-curve Frobenius traces (11a1, 37a1, 389a1) and multi-lag Prime Gap / PNT-Unfolded
Prime Gap embeddings onto the 7 Spheres (84 Clocks) of Chronostic Astrarium v2.3.0:
  - Anchors baseline on early prime blocks and scores late prime blocks to test whether:
      1. Elliptic Curve Sato-Tate stays strictly stationary/time-reversible across all 84 clocks
      2. Raw Prime Gaps exhibit strong non-stationary radial/fleet drift from early -> late primes
      3. PNT Unfolding (g_k / log p_k) collapses that non-stationary drift back toward equilibrium

Requires compiled Chronostic Astrarium v2.3.0 binaries from:
    https://github.com/hugstr33s-art/chronostic-astrarium-v2
"""
import os
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

_SIBLING = os.path.abspath(os.path.join(ROOT, "..", "chronostic-astrarium-v2"))
_BIN = os.path.join(_SIBLING, "binaries", "windows-py312" if sys.platform.startswith("win") else "linux-py311")
for _p in (_BIN, _SIBLING):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import weil_neumann_lift as wnl
from astrarium_v2 import AstrariumV2


def build_7sphere_blocks(mat, n_win=200):
    """Split a (T, C) series into 7-sphere multi-lag / rolling-stat blocks for AstrariumV2."""
    # Map 7 spheres to: Core (raw multi-col), ±X (lags 1,2), ±Y (lags 3,5), ±Z (diffs, rolling std)
    x = mat[:n_win]
    def lag(arr, k):
        return np.roll(arr, k, axis=0)
    dx = np.vstack([np.zeros((1, x.shape[1])), np.diff(x, axis=0)])
    d2 = np.vstack([np.zeros((2, x.shape[1])), np.diff(x, n=2, axis=0)])
    return {
        "Core": x,
        "+X": lag(x, 1),
        "-X": lag(x, 2),
        "+Y": lag(x, 3),
        "-Y": lag(x, 5),
        "+Z": dx,
        "-Z": d2,
    }


def eval_early_vs_late(name, series_mat):
    """Anchor 84-clock baseline on blocks 0..1 (early primes), score block 2 (mid) & block 4 (late)."""
    W = 200
    b0 = build_7sphere_blocks(series_mat[0:W], W)
    b1 = build_7sphere_blocks(series_mat[W:2*W], W)
    b_mid = build_7sphere_blocks(series_mat[2*W:3*W], W)
    b_late = build_7sphere_blocks(series_mat[4*W:5*W], W)

    v2 = AstrariumV2()
    v2.set_baselines({n: [b0[n], b1[n]] for n in v2.sphere_names})
    r_mid = v2.step(b_mid, label=f"{name}_mid")
    r_late = v2.step(b_late, label=f"{name}_late")
    gm = r_mid["grand_outer_shell"]; gl = r_late["grand_outer_shell"]
    print(
        f"{name:26s} | Mid R={gm['time_field']['fleet_R']:6.3f} tau={gm['time_field']['fleet_tau']:+6.3f} "
        f"| Late R={gl['time_field']['fleet_R']:6.3f} tau={gl['time_field']['fleet_tau']:+6.3f} "
        f"| Late |rad|={abs(gl['hepta_geometry']['radial_gradient_core_minus_sat']):5.3f} "
        f"| {r_late['grand_verdict']}"
    )


def main():
    t0 = time.perf_counter()
    print("=== Chronostic Astrarium v2.3.0 (84 Clocks) — Arithmetic Stationarity & PNT-Unfolding Audit ===")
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

    eval_early_vs_late("Elliptic_SatoTate_R012", sato)
    eval_early_vs_late("Raw_Prime_Gaps", raw_mat)
    eval_early_vs_late("PNT_Unfolded_Prime_Gaps", unf_mat)
    eval_early_vs_late("IID_Poisson_Null", iid_mat)
    print(f"Completed in {time.perf_counter() - t0:.2f}s.")


if __name__ == "__main__":
    main()
