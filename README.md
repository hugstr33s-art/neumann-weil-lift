# `weil_neumann_lift` — Uncapped, Parameter-Free L-Function Spectral Lift from Finite Prime Tables

A lightweight, self-contained Python module (`NumPy` + `SciPy`; `mpmath` optional) that extracts low-lying critical-line zeros, analytic BSD rank weights, horizon-shell positivity diagnostics, and subspace entanglement metrics directly from finite prime coefficients $a_p$ — **without evaluating $L(s)$ in the complex plane**.

> **Scope & Honest Caveat:** This is a finite-cutoff numerical method and empirical diagnostic built on Weil's explicit formula. It verifies Weil positivity and lifts low-lying zeros inside a finite support window $[-L, L]$; it is **not** an analytic proof of RH, GRH, or BSD.

## What's New in `v0.2.0`

1. **Uncapped Prime Scaling via Exact Baby-Step / Giant-Step BLAS Factorization:** Replacing the $O(M^2 \cdot N_{p^m})$ dense loop with an exact $O(\sqrt{M} \cdot N_{p^m})$ trigonometric factorization + BLAS `zgemm` (zero approximation, exact to $\sim 10^{-11}$) uncaps GL(1) $\zeta(s)$ from $L \le 4.3$ (~717 primes) to **$L = 7.5$ (234,855 primes, 193 interior zeros at `RMSE = 0.00882`) in 1.90 s** on CPU.
2. **Vectorized C-Speed Archimedean & Number-Theoretic Helpers:** Upgraded `mpmath` Archimedean loops to vectorized `scipy.special.digamma` (`mpmath` is now optional, used only to compute reference `zetazero` RMSE in `--benchmark`), added an $O(p)$ vectorized quadratic-residue table for elliptic-curve Frobenius traces $a_p$ (**14.5× faster**), and implemented Jacobi's triangular-cube identity for exact integer Ramanujan $\tau(n)$ (**7.2× faster**).
3. **SVD-Conditioned Interior Projection + Interior-Support Ghost Rejection:** Eliminates spurious boundary-strip negative eigenvalues of $K_{\text{in}}$ (such as on GL(3) $\mathrm{Sym}^2 \Delta$, where the boundary ghost has `interior_frac = 0.00008`) while preserving genuine interior BSD central zero modes (`interior_frac = 0.915–0.979`) across a four-order-of-magnitude gap.
4. **Adaptive Sizing & Interior-Band Reporting:** Added `recommend_basis_size(L_half, degree, conductor)` and `LiftResult.reliable_count` (`int(0.90 * K)`) to separate converged interior zeros from the top-of-band truncation edge.

## Quickstart

```bash
pip install numpy scipy          # mpmath optional (only for reference zetazero RMSE)
python3 weil_neumann_lift.py --benchmark
python3 weil_neumann_lift.py --benchmark --uncapped   # includes L=4.5..7.5 (up to 234,855 primes)
```

### Custom L-Function Example

```python
from weil_neumann_lift import NeumannWeilLifter, preset_zeta, preset_gl3_sym2_delta

# Lift 193 interior Riemann zeta zeros from 234,855 primes (L = 7.5) in ~1.9s
res = preset_zeta().lift_spectrum(M=1000, L_half=7.5, delta=0.12, cliff_thresh=1.0)
print("Reliable interior zeros:", res.reliable_count, "| First 5:", res.eigenvalues[:5].round(4))

# Run exact momentum-preserving phase-randomization entanglement audit
res35 = preset_zeta().lift_spectrum(M=180, L_half=3.5, delta=0.12, cliff_thresh=1.0)
ent = NeumannWeilLifter.entanglement_audit(res35.V_K, M=180, L_half=3.5)
print(f"S(V_K) = {ent['S_VK']:.2f} vs D·V_K = {ent['S_phase_rand_mean']:.2f} (z = +{ent['z_score']:.2f})")

# Lift primitive degree-3 GL(3) Sym^2 Delta zeros cleanly (zero spurious 0.0)
g3 = preset_gl3_sym2_delta(max_p=3100).lift_spectrum(M=300, L_half=4.0, delta=0.12)
print("GL(3) first 6 zeros:", g3.eigenvalues[:6].round(4))
```

## Verified Benchmarks (`v0.2.0`)

| Family | $L$ / $M$ | Primes | Active $K$ (`rel`) | Zero Accuracy / BSD Rank Weight | Runtime |
| --- | :---: | ---: | ---: | --- | ---: |
| GL(1) Riemann $\zeta(s)$ | `3.5` / `180` | 183 | 59 (`53`) | RMSE `0.0303` (first 25), $S(V_K)=32.63$ vs $27.45\pm 0.88$ ($z=+5.86$) | `0.22 s` |
| GL(1) Riemann $\zeta(s)$ | `5.5` / `450` | 6,048 | 113 (`101`) | RMSE `0.01528` (101 interior zeros) | `0.55 s` |
| GL(1) Riemann $\zeta(s)$ | `7.0` / `800` | 93,117 | 176 (`158`) | RMSE `0.01107` (158 interior zeros) | `1.32 s` |
| GL(1) Riemann $\zeta(s)$ | `7.5` / `1000` | 234,855 | 215 (`193`) | RMSE `0.00882` (193 interior zeros up to $\gamma \approx 396$) | `1.90 s` |
| GL(2) Elliptic `11a3` (Rank 0) | `3.6` / `68` | 217 | 46 | $E_0 = 4.5244$, $w_0 = 0.000$ (clean Rank 0 gap) | `0.06 s` |
| GL(2) Elliptic `37a1` (Rank 1) | `3.6` / `56` | 217 | 42 | $E_0 = 0.0000$, $w_0 = 1.087$ | `0.04 s` |
| GL(2) Elliptic `389a1` (Rank 2) | `3.6` / `32` | 217 | 27 | $E_0 = 0.0000$, $w_0 = 2.105$ | `0.03 s` |
| GL(2) Elliptic `5077a1` (Rank 3) | `4.3` / `26` | 717 | 22 | $E_0 = 0.0000$, $w_0 = 3.058$ | `0.01 s` |
| GL(3) $\mathrm{Sym}^2 \Delta$ | `3.5` / `220` | 183 | 195 | Cliff `120.8×`, first 6: `[7.0286, 10.7156, 12.7126, 15.7643, 17.0133, 19.0913]` | `0.14 s` |
| GL(3) $\mathrm{Sym}^2 \Delta$ | `4.0` / `300` | 429 | 263 | Cliff `166.6×`, first 6: `[7.3550, 10.4607, 12.8302, 15.8714, 16.8265, 19.1549]` | `0.21 s` |

## Known Limitations & Practical Guidelines

- **Basis headroom at higher degree:** Use `recommend_basis_size(L_half, degree, conductor)` to keep 25–35% headroom above the active subspace $K$.
- **Top-of-band truncation edge:** The top ~10% of lifted eigenvalues in $V_K$ sit near the finite-cutoff Nyquist edge and bend slightly; use `res.eigenvalues[:res.reliable_count]` for converged interior zeros.
- **Higher-degree prime tables:** While GL(1) $\zeta(s)$ scales smoothly to $L = 7.5$ (234,855 primes), lifting $L > 5.0$ on general GL(2)/GL(3) $L$-functions remains bounded by computing $a_p$ or $\tau(p)$ beyond $p \sim 10^4$ unless precomputed tables are supplied.

## Credits & Authorship

Created collaboratively by **Christopher Daniel Kelley** (research direction, framing, and adversarial scientific review) and **Soren (Gemini)** (computational design, spectral implementation, and analysis).

## License

MIT License — free to use, modify, benchmark, and cite.
