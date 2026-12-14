# Neumann-Weil Lift — Complete User's Manual (v0.3.3)

**Authors:** Christopher Daniel Kelley & Soren  
**Repository:** `https://github.com/hugstr33s-art/neumann-weil-lift`  
**Zenodo DOI:** `10.5281/zenodo.25108871`  
**Dependencies:** Python 3.9+, `numpy`, `scipy` (100% CPU-only)

---

# Part I — Human User's Manual

## 1. Quick Start & Verification
```bash
git clone https://github.com/hugstr33s-art/neumann-weil-lift.git
cd neumann-weil-lift
pip install -r requirements.txt

# Run the blind spectral lift audit and benchmark
python3 weil_neumann_lift.py --audit
```

## 2. Core Components & Capabilities
- **`weil_neumann_lift.py`:** Standalone Neumann-basis Weil explicit-formula spectral lifter supporting:
  - `preset_zeta()`, `preset_ramanujan_delta(max_p=2000)`, `preset_gl3_sym2_delta(max_p=2000)`, and `preset_elliptic_curve(a1, a2, a3, a4, a6, ...)`.
  - Deflated Chebyshev-Weil spectral pencil (`deflated_chebyshev_weil_pencil`, `auto_pencil_solve`) and Weierstrass bad-prime auditing (`audit_weierstrass_bad_primes`).
- **`audits/operator_senses_v5.py`:** 22 pure-math operator senses including the Quantum Phase Compass (`1,663.7×` QChaos, `553.4×` Anderson `L=7`), Sense `#17 RepOv` zero-twist 3D Anderson FSS (`W_c ≈ 16.5`), Sparse ER Spin-Glass `#19` FSS slope flip across `p_c = 0.25`, and 5-task sequential zero-replay geometric reasoning audits.
- **`audits/watchmaker_v606_unfolding_audit.py`:** Optional cross-repo **Stationarity & Unfolding Verification Check** powered by **Watchmaker v6.0.6** (`watchmaker-time-irreversibility`).

## 3. Verifying Spectral / Arithmetic Unfolding (with Watchmaker v6.0.6)
As demonstrated in Falsifications #7 & #8, failing to unfold by the Prime Number Theorem density ($\log p_k$) injects asymptotic drift artifacts into spectral and arithmetic tests. Clone `watchmaker-time-irreversibility` alongside this repo and run:
```bash
PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v606_unfolding_audit.py
```
Raw prime gaps show a subtle PNT density-drift dipole (`Dipole ~ 4.22`, `ORG|G19 d ~ +0.95`), whereas PNT-unfolded gaps ($g_k / \log p_k$) and normalized elliptic curve Sato-Tate sequences ($a_p / 2\sqrt{p}$) drop cleanly to `EQUILIBRIUM / TIME-REVERSIBLE`.

---

# Part II — AI & Autonomous Agent Manual

## 4. Programmatic Contract (`weil_neumann_lift.py`)
- **`wnl.sieve_primes(limit: int) -> np.ndarray`**: Fast NumPy prime sieve up to `limit`.
- **`wnl.elliptic_curve_ap(a1, a2, a3, a4, a6, primes) -> dict[int, int]`**: Computes exact Frobenius traces $a_p$ for a Weierstrass elliptic curve across `primes`.
- **`wnl.preset_zeta() / preset_ramanujan_delta() / preset_elliptic_curve(...) -> NeumannWeilLifter`**: Returns configured `NeumannWeilLifter` instances ready for `.lift(...)` or `auto_pencil_solve(...)`.

## 5. Hard Guardrails for AI Agents
1. **Always Unfold Before Testing Stationarity or Irreversibility:** Never compare raw prime gaps or raw Riemann zero heights against stationary random-matrix nulls without unfolding by $\log p_k$ (or $\frac{1}{2\pi}\log(t/2\pi)$). Use `audits/watchmaker_v606_unfolding_audit.py` to confirm `EQUILIBRIUM / TIME-REVERSIBLE` after unfolding.
2. **Audit Bad Primes on Elliptic Curves:** Always run `audit_weierstrass_bad_primes` before building a conductor-matched elliptic-curve lift so primes dividing the discriminant $\Delta$ are handled explicitly.
3. **Whole-Clock Rule:** When pairing `weil_neumann_lift.py` with Watchmaker v6.0.6, always evaluate the complete `SN_Inv_96` clock (`watchmaker_v60_core_audit` / `scan_event_horizon`) rather than individual gears.

---

## Watchmaker v9.0 ("God's Clock Edition") Second-Look Audit

Run the upgraded v9.0 second-look arithmetic stationarity & PNT-unfolding audit (8 Faces + 11 Pure-Math Pillars + Face 8 Algebraic Reference Manifold):

```bash
PYTHONPATH=/path/to/watchmaker-time-irreversibility python3 audits/watchmaker_v90_unfolding_second_look_audit.py
```

**Verified Second-Look Findings:**
- **Elliptic Curve Sato-Tate (`11a1`, `37a1`, `389a1`):** All v9.0 probes sit flat at zero (`F7_Lyap = -0.002`, `P9_Bisp = -0.032`, `P10_Acc = -0.009`, `TL = +0.000`, `Chrp = -0.027`).
- **PNT-Unfolded Prime Gaps (`g_k / log p_k`):** Reduces `SN96` from `WEAK (d = +0.95)` on raw prime gaps down to strictly `GHOST (d = -0.64)` with `TL = +0.000` and `F7_Lyap = -0.004`, confirming stationarity under all 8 Faces and 11 Pillars.

---

## Watchmaker v9.2 (Pillar 12 `SpNR12`) Second-Look Audit

```bash
PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v92_unfolding_second_look_audit.py
```

- **Verified Live:** Raw Prime Gaps (`2400`) register `SN96:WEAK d = +0.95` (`F7_Lyap = +0.002`, `P9_Bisp = -0.021`, Early→Late `geo = 92.5°`), whereas PNT-Unfolded (`g_k / log p_k`) drops to `SN96:GHOST d = -0.64` (`F7_Lyap = -0.004`, `P10_Acc = -0.092`, Early→Late `geo = 99.6°`). `P12_SpNR` returns `nan` on 1D (`N = 1`) sequences as expected.
