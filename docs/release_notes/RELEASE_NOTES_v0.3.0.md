# Release Notes — `neumann-weil-lift` v0.3.0

## Highlights
1. **Rank-Deflated Real-Symmetric Chebyshev–Weil Matrix Pencil (`deflated_chebyshev_weil_pencil`, Eq. 111):**
   - Algebraically annihilates the stationary $\gamma = 0$ mode via $\tilde{S}_k = S_k - \tfrac{1}{2}(S_{k+1} + S_{|k-1|})$, then solves a real-symmetric Chebyshev–Hankel pencil $(H_0, H_1)$ to extract non-trivial low-lying zeros $\gamma_1, \gamma_2, \dots$ and analytic BSD rank $r$ simultaneously from a **single** Weil matrix $Q_L$.
2. **Zero-Hand-Picked Automatic Window Rule + 4-Layer Integrity Guard (`auto_pencil_solve`, Eqs. 102 & 117):**
   - Eliminates per-curve window hand-tuning with a single fixed conductor-driven rule:
     $L_{\text{auto}} = \min(\tfrac{1}{2}\ln P_{\max} - 0.02,\ \max(1.30,\ 0.32\ln N + 0.85))$, $L_0 = 0.50\,L_{\text{auto}}$, $M = 84$, $K = 10$.
   - Verified via `--blind-audit` across **13 real LMFDB elliptic curves** (6 seen + 7 brand-new unseen curves: `14a1`, `15a1`, `58a1`, `61a1`, `79a1`, `433a1`, `571b1`) with **13/13 clean passes**, zero false alarms, and $\max |r_{\text{est}} - r_{\text{true}}| = 0.0006$.
3. **Explicit Prime-Table Horizon Guard (Bug Fix):**
   - `NeumannWeilLifter` now stores `max_p` and raises an explicit `ValueError` in `build_weil_matrix()` whenever $e^{2L} > \text{max\_p}$, eliminating the silent `ap.get(p, 0)` truncation trap present in `v0.2.0`.
4. **Honest Bad-Prime Floor Documented:**
   - Explicitly documents that omitting a single large ramified bad prime (e.g. $p = 389$) shifts $\lambda_{\min}(Q)$ by only $\sim 3\times 10^{-5}$ and can slip past spectral guards; users must verify bad primes against the curve discriminant $\Delta_E$.
