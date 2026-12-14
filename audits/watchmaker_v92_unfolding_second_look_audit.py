#!/usr/bin/env python3
"""
Watchmaker v9.2 (God's Clock Edition) — Second-Look Arithmetic Stationarity &
PNT-Unfolding Audit for weil_neumann_lift.py (neumann-weil-lift).

Upgrades the v6.0.6 audit with Watchmaker v9.2's 8 Faces + 12 Pure-Math Pillars:
  - Verifies Elliptic Curve Sato-Tate (11a1, 37a1, 389a1) stays strictly
    EQUILIBRIUM / TIME-REVERSIBLE across all 8 Faces & 12 Pillars
  - Measures Pillar 10 Speedometer (accel_mad), Timeline Compass (TL), Pillar 11
    Spectral Chirp (Chrp11), Face 7 Recurrence Lyapunov, and Pillar 9 3-Wave
    Bispectrum on Raw Prime Gaps vs. PNT-Unfolded Prime Gaps (g_k / log p_k)
  - Face 8 Algebraic Reference Manifold (prepare_baseline_v86) early-vs-late
    prime block drift test + Unified Core Compass (whole_clock_regime_summary_v92)

Usage:
    PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v92_unfolding_second_look_audit.py
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), 'senses'))
if _p not in _sys.path: _sys.path.insert(0, _p)
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import weil_neumann_lift as wnl

try:
    import watchmaker_v92_core as wm
except ImportError as exc:
    raise SystemExit(
        "Watchmaker v9.2 not found on PYTHONPATH.\n"
        "Clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility and run:\n"
        "  PYTHONPATH=/path/to/watchmaker-time-irreversibility python3 audits/watchmaker_v92_unfolding_second_look_audit.py"
    ) from exc


def _v9_block_stats(wins):
    rl = np.median([wm.probe_recurrence_lyapunov_v90(w)["rec_lyap"] for w in wins])
    bp = np.median([wm.probe_resonant_bispectrum_v90(w)["bisp_im"] for w in wins])
    spnr_vals = [wm.probe_sparse_nonrecip_v91(w)["sparse_nr"] for w in wins]
    spnr_vals = [v for v in spnr_vals if v is not None]
    spnr = float(np.median(spnr_vals)) if spnr_vals else float("nan")
    ac = np.median([wm.probe_intra_window_accel_v90(w)["accel_mad"] for w in wins])
    tl = np.median([wm.probe_timeline_compass_v90(w)["timeline_arrow"] for w in wins])
    ch = np.median([wm.probe_spectral_chirp_v90(w)["spec_chirp"] for w in wins])
    return rl, bp, spnr, ac, tl, ch


def main():
    print("=== Watchmaker v9.2 (God's Clock Edition) — Second-Look Arithmetic Stationarity & PNT-Unfolding Audit ===")
    primes = wnl.sieve_primes(25000)
    ap_11 = wnl.elliptic_curve_ap(0, -1, 1, -10, -20, primes[:1200])
    ap_37 = wnl.elliptic_curve_ap(0, 0, 1, -1, 0, primes[:1200])
    ap_389 = wnl.elliptic_curve_ap(0, 1, 1, -2, 0, primes[:1200])

    p_arr = primes[:1200].astype(np.float64)
    sato_mat = np.column_stack([
        np.array([ap_11[int(p)] / (2.0 * np.sqrt(p)) for p in p_arr]),
        np.array([ap_37[int(p)] / (2.0 * np.sqrt(p)) for p in p_arr]),
        np.array([ap_389[int(p)] / (2.0 * np.sqrt(p)) for p in p_arr]),
    ])
    st_wins = [sato_mat[i * 200 : (i + 1) * 200] for i in range(6)]
    r_st = wm.watchmaker_v60_core_audit("EC_SatoTate_3Curves", st_wins, verbose=False)
    rl, bp, spnr, ac, tl, ch = _v9_block_stats(st_wins)
    print(
        f"  EC Sato-Tate (11a1,37a1,389a1) | SN96:{r_st['sn_inv_84']['verdict']:5s} d={r_st['sn_inv_84']['d']:+6.2f} "
        f"| F7_Lyap={rl:+.3f} | P9_Bisp={bp:+.3f} | P12_SpNR={spnr:+.3f} | P10_Acc={ac:+.3f} | TL={tl:+.3f} | Chrp={ch:+.3f}"
    )

    raw_gaps = np.diff(primes[:2401].astype(np.float64))
    unf_gaps = raw_gaps / np.log(primes[:2400].astype(np.float64))
    raw_wins = [raw_gaps[i * 200 : (i + 1) * 200] for i in range(12)]
    unf_wins = [unf_gaps[i * 200 : (i + 1) * 200] for i in range(12)]

    for name, wins in [("Raw Prime Gaps (2400)", raw_wins), ("PNT-Unfolded (g/log p)", unf_wins)]:
        r = wm.watchmaker_v60_core_audit(name, wins, verbose=False)
        rl, bp, spnr, ac, tl, ch = _v9_block_stats(wins)
        print(
            f"  {name:30s} | SN96:{r['sn_inv_84']['verdict']:5s} d={r['sn_inv_84']['d']:+6.2f} "
            f"| F7_Lyap={rl:+.3f} | P9_Bisp={bp:+.3f} | P12_SpNR={spnr:+.3f} | P10_Acc={ac:+.3f} | TL={tl:+.3f} | Chrp={ch:+.3f}"
        )

    print("\n=== Face 8 Algebraic Reference Manifold: Early (blocks 0..5) -> Late (blocks 6..11) ===")
    for name, wins in [("Raw Prime Gaps", raw_wins), ("PNT-Unfolded Gaps", unf_wins)]:
        pb = wm.prepare_baseline_v86(wins[:6], idxs=wm.SN_INV_96)
        Dq = np.array([wm.eval_sym116_v605(w) for w in wins[6:]], dtype=np.float64)
        sd = wm.whole_clock_state_distance(pb["D_base"], Dq, idxs=wm.SN_INV_96, prepared_baseline=pb, query_recordings=wins[6:])
        compass = wm.whole_clock_regime_summary_v92(sd)
        print(
            f"  {name:20s} | geo={np.median(sd['geodesic_deg']):5.1f} deg "
            f"| arcsinh={np.median(sd['arcsinh_shift']):5.2f} | Brth={np.median(sd['face6_breath_bulk']):.2f} "
            f"| Compass={compass}"
        )


if __name__ == "__main__":
    main()
