"""
Watchmaker v6.0.6 Stationarity & PNT-Unfolding Verification Audit for weil_neumann_lift.py
Verifies that normalized elliptic curve Sato-Tate sequences (11a1, 37a1, 389a1) and
PNT-unfolded prime gaps (g_k / log p_k) read as strictly EQUILIBRIUM / TIME-REVERSIBLE,
while raw prime gaps expose the asymptotic log(p_k) density-drift dipole.

Usage:
    PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v606_unfolding_audit.py
"""
# [auto-path-guard]
import os as _os, sys as _sys
_p = _os.path.abspath(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), '../..'))
if _p not in _sys.path: _sys.path.insert(0, _p)
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import weil_neumann_lift as wnl

try:
    import watchmaker_v60_core as wm
except ImportError as exc:
    raise SystemExit(
        "Watchmaker v6.0.6 not found on PYTHONPATH.\n"
        "Clone https://github.com/hugstr33s-art/watchmaker-time-irreversibility and run:\n"
        "  PYTHONPATH=/path/to/watchmaker-time-irreversibility python3 audits/watchmaker_v606_unfolding_audit.py"
    ) from exc


def main():
    print("=== Watchmaker v6.0.6 Arithmetic Stationarity & PNT-Unfolding Audit ===")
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
    print(f"  EC Sato-Tate (11a1,37a1,389a1) | SN96: {r_st['sn_inv_84']['verdict']:5s} d={r_st['sn_inv_84']['d']:+6.2f} ({r_st['sn_inv_84']['ch']}) | Phase={r_st['phase_regime']}")

    raw_gaps = np.diff(primes[:2401].astype(np.float64))
    unf_gaps = raw_gaps / np.log(primes[:2400].astype(np.float64))
    r_rg = wm.watchmaker_v60_core_audit("PrimeGaps_Raw", [raw_gaps[i * 200 : (i + 1) * 200] for i in range(12)], verbose=False)
    r_ug = wm.watchmaker_v60_core_audit("PrimeGaps_PNTUnfolded", [unf_gaps[i * 200 : (i + 1) * 200] for i in range(12)], verbose=False)
    print(f"  Raw Prime Gaps (2400)          | SN96: {r_rg['sn_inv_84']['verdict']:5s} d={r_rg['sn_inv_84']['d']:+6.2f} ({r_rg['sn_inv_84']['ch']}) | Phase={r_rg['phase_regime']}")
    print(f"  PNT-Unfolded Gaps (g/log p)    | SN96: {r_ug['sn_inv_84']['verdict']:5s} d={r_ug['sn_inv_84']['d']:+6.2f} ({r_ug['sn_inv_84']['ch']}) | Phase={r_ug['phase_regime']}")

    h_pg = wm.scan_event_horizon(raw_gaps, win=200, step=40, verbose=False)
    h_ug = wm.scan_event_horizon(unf_gaps, win=200, step=40, verbose=False)
    print(f"  Horizon Raw Gaps               | Peak={h_pg['peak_z']:.2f} | Dipole={h_pg['peak_dipole_z']:.2f} | Geo={h_pg['peak_geodesic_z']:.2f}")
    print(f"  Horizon PNT-Unfolded Gaps      | Peak={h_ug['peak_z']:.2f} | Dipole={h_ug['peak_dipole_z']:.2f} | Geo={h_ug['peak_geodesic_z']:.2f}")


if __name__ == "__main__":
    main()
