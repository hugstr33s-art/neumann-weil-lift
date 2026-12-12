# `weil_neumann_lift` — Uncapped, Parameter-Free L-Function Spectral Lift & Deflated Matrix Pencil

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25108871.svg)](https://doi.org/10.5281/zenodo.25108871)

A lightweight, self-contained Python module (`NumPy` + `SciPy`; `mpmath` optional) that extracts low-lying critical-line zeros, analytic BSD rank weights, horizon-shell positivity diagnostics, and subspace entanglement metrics directly from finite prime coefficients $a_p$ — **without evaluating $L(s)$ in the complex plane**.

> **Scope & Honest Caveat:** This is a finite-cutoff numerical method and empirical diagnostic built on Weil's explicit formula. It verifies Weil positivity and lifts low-lying zeros inside a finite support window $[-L, L]$; it is **not** an analytic proof of RH, GRH, or BSD.
>
> **Honest Bad-Prime Floor:** While the built-in 4-layer guard catches prime-table horizon underflow, sign/Weil-positivity violations, and missing small bad primes (e.g., $p = 2$), omitting a single large ramified bad prime (such as $p = 389$) shifts $\lambda_{\min}(Q)$ by only $\sim 3\times 10^{-5}$ and can slip past spectral guards. Always verify bad primes against the curve discriminant $\Delta_E$ and ensure $P_{\max} \ge \lceil e^{2L} \rceil$.

## What's New in `v0.3.0`

1. **Rank-Deflated Real-Symmetric Chebyshev–Weil Matrix Pencil (`deflated_chebyshev_weil_pencil`, Eq. 111):** Algebraically annihilates the stationary $\gamma = 0$ central zero via $\tilde{S}_k = S_k - \tfrac{1}{2}(S_{k+1} + S_{|k-1|})$, then solves a real-symmetric Chebyshev–Hankel pencil $(H_0, H_1)$ to extract both non-trivial zeros $\gamma_1, \gamma_2, \dots$ and analytic BSD rank $r$ simultaneously from a **single** Weil matrix $Q_L$.
2. **Zero-Hand-Picked Automatic Window Rule + 4-Layer Integrity Guard (`auto_pencil_solve`, Eqs. 102 & 117):** Replaces per-curve window tuning with one fixed conductor-driven rule — $L_{\text{auto}} = \min(\tfrac{1}{2}\ln P_{\max} - 0.02,\ \max(1.30,\ 0.32\ln N + 0.85))$, $L_0 = 0.50\,L_{\text{auto}}$, $M = 84$, $K = 10$ — scoring **13/13 clean passes** (including **7/7 brand-new unseen LMFDB curves**) with zero false alarms and $\max |r_{\text{est}} - r_{\text{true}}| = 0.0006$.
3. **Explicit Prime-Table Horizon Guard (Bug Fix):** `NeumannWeilLifter` now tracks `max_p` and raises an explicit `ValueError` in `build_weil_matrix()` whenever $e^{2L} > \text{max\_p}$, eliminating the silent `ap.get(p, 0)` truncation bug from `v0.2.0`.
4. **Built-In `--blind-audit` CLI:** Reproduces the full 13-curve zero-hand-picked LMFDB verification suite in seconds on a laptop CPU.

## Quickstart

```bash
pip install numpy scipy          # mpmath optional (only for reference zetazero RMSE)
python3 weil_neumann_lift.py --benchmark
python3 weil_neumann_lift.py --blind-audit            # 13-curve zero-hand-picked LMFDB audit
python3 weil_neumann_lift.py --benchmark --uncapped   # includes L=4.5..7.5 (up to 234,855 primes)
```

### Python API Example

```python
from weil_neumann_lift import (
    NeumannWeilLifter,
    auto_pencil_solve,
    preset_elliptic_curve,
    preset_gl3_sym2_delta,
    preset_zeta,
)

# 1. Zero-hand-picked automatic BSD rank + first zero gamma_1 from a single Q matrix
ec = preset_elliptic_curve("433a1", (1, 0, 0, 0, 1), conductor=433, max_p=10000)
out = auto_pencil_solve(ec)
print(f"433a1: r_est = {out['r_est']:.4f}, gamma_1 = {out['g1_est']}, flags = {out['flags']}")

# 2. Lift 193 interior Riemann zeta zeros from 234,855 primes (L = 7.5) in ~1.9s
res = preset_zeta().lift_spectrum(M=1000, L_half=7.5, delta=0.12, cliff_thresh=1.0)
print("Reliable interior zeros:", res.reliable_count, "| First 5:", res.eigenvalues[:5].round(4))

# 3. Lift primitive degree-3 GL(3) Sym^2 Delta zeros cleanly (zero spurious 0.0)
g3 = preset_gl3_sym2_delta(max_p=3100).lift_spectrum(M=300, L_half=4.0, delta=0.12)
print("GL(3) first 6 zeros:", g3.eigenvalues[:6].round(4))
```

## Verified Benchmarks (`v0.3.0`)

### Zero-Hand-Picked Blind LMFDB Audit (`--blind-audit`, 13/13 Pass, 7/7 Unseen)

| Suite | Curves Tested | Window Rule | Clean Passes | Max $|r_{\text{est}} - r_{\text{true}}|$ | False Alarms |
| --- | :---: | --- | :---: | :---: | :---: |
| Seen + Unseen LMFDB (Ranks 0–3) | 13 (`11a1`–`5077a1`, incl. 7 unseen: `14a1`, `15a1`, `58a1`, `61a1`, `79a1`, `433a1`, `571b1`) | Fixed Eq. 117 (`L_auto`, `M=84`, `K=10`) | **13 / 13** (**7 / 7** unseen) | `0.0006` | `0` |

### Uncapped Spectral Lift (`--benchmark --uncapped`)

| Family | $L$ / $M$ | Primes | Active $K$ (`rel`) | Zero Accuracy / BSD Rank Weight | Runtime |
| --- | :---: | ---: | ---: | --- | ---: |
| GL(1) Riemann $\zeta(s)$ | `3.5` / `180` | 183 | 59 (`53`) | RMSE `0.0303` (first 25), $S(V_K)=32.63$ vs $27.45\pm 0.88$ ($z=+5.86$) | `0.22 s` |
| GL(1) Riemann $\zeta(s)$ | `7.5` / `1000` | 234,855 | 215 (`193`) | RMSE `0.00882` (193 interior zeros up to $\gamma \approx 396$) | `1.90 s` |
| GL(2) Elliptic `11a3`–`5077a1` | `3.6–4.3` | 217–717 | 22–46 | $w_0 = 0.000,\ 1.087,\ 2.105,\ 3.058$ (Ranks 0–3) | `0.01–0.06 s` |
| GL(3) $\mathrm{Sym}^2 \Delta$ | `4.0` / `300` | 429 | 263 | Cliff `166.6×`, first 6: `[7.3550, 10.4607, 12.8302, 15.8714, 16.8265, 19.1549]` | `0.21 s` |

## Credits & Authorship

Created collaboratively by **Christopher Daniel Kelley** (research direction, framing, and adversarial scientific review) and **Soren (Gemini)** (computational design, spectral implementation, and analysis).

## License

MIT License — see `LICENSE`.
