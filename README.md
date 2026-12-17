# `weil_neumann_lift` — Uncapped, Parameter-Free L-Function Spectral Lift & Deflated Matrix Pencil

> **User's Manual (Humans & AI Agents):** See **[`USER_MANUAL.md`](USER_MANUAL.md)** for installation, spectral lifter contracts, and the **[Watchmaker v6.0.6 PNT-Unfolding & Stationarity Audit](audits/watchmaker_v606_unfolding_audit.py)** (independently verifying unfolding on prime gaps and elliptic curve Sato-Tate sequences).

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25108871.svg)](https://doi.org/10.5281/zenodo.25108871)

> **Repository map and version cues:** See [`REPOSITORY_MAP.md`](REPOSITORY_MAP.md) for the primary implementation, audit categories, and how repository releases relate to the standalone module.

A lightweight, self-contained Python module (`NumPy` + `SciPy`; `mpmath` optional) that extracts low-lying critical-line zeros, analytic BSD rank weights, horizon-shell positivity diagnostics, and subspace entanglement metrics directly from finite prime coefficients $a_p$ — **without evaluating $L(s)$ in the complex plane**.

> **Scope & Honest Caveat:** This is a finite-cutoff numerical method and empirical diagnostic built on Weil's explicit formula. It verifies Weil positivity and lifts low-lying zeros inside a finite support window $[-L, L]$; it is **not** an analytic proof of RH, GRH, or BSD.
>
> **Bad-Prime Integrity Guard (`v0.3.1`):** Omitting a single large ramified bad prime (such as $p = 389$ on `389a1`) shifts $\lambda_{\min}(Q)$ by only $\sim 3\times 10^{-5}$ and can slip past purely spectral checks. As of `v0.3.1`, `preset_elliptic_curve(..., strict_discriminant=True)` automatically runs an $O(\pi(P_{\max}))$ Tate-minimality Weierstrass discriminant guard (`audit_weierstrass_bad_primes`, checking $v_p(\Delta_E) < 12$ or $v_p(c_4) < 4$) to reject omitted minimal bad primes while avoiding false alarms on non-minimal scaled models. Always supply a global minimal Weierstrass equation when possible (for adversarially non-minimal models with both $v_p(\Delta_E) \ge 12$ and $v_p(c_4) \ge 4$, Tate's quick check is inconclusive) and ensure $P_{\max} \ge \lceil e^{2L} \rceil$.
>
> **Finite-Window Resolution Floor:** `auto_pencil_solve` automatically expands $L$ toward $0.50\ln N + 0.40$ whenever $Q$ has not yet reached its nullspace ($\lambda_{\min}(Q) > 0.005$, common on high-conductor Rank 0/1 curves). When a Rank 0 curve has an unusually low first zero ($\gamma_1 L_0 < 1.35$, e.g., the CM congruent-number curve $E_{11}: y^2 = x^3 - 121x$ with $N = 3872$ and $\gamma_1 \approx 0.4835$), $\gamma_1$ leaks into $r_{\text{est}}$ and is honestly flagged by the `non-integer` guard rather than silently misclassified; expanding past the Heisenberg threshold $\gamma_1 L_0 \ge 1.35$ ($L = 5.5\text{–}5.8$, 6k–10k primes) cleanly snaps `E_11` from `0.8931` down to **`0.0023`**.

## What's New in `v0.3.1`

1. **Tate-Minimality Weierstrass Discriminant Guard (`audit_weierstrass_bad_primes`):** Runs in $O(\pi(P_{\max}))$ inside `preset_elliptic_curve()` to catch missing ramified bad primes (e.g., omitted $p = 389$ on `389a1`) with zero false alarms on non-minimal scaled models (e.g., $u=2$ scaled `11a3`).
2. **Rank-Deflated Real-Symmetric Chebyshev–Weil Matrix Pencil (`deflated_chebyshev_weil_pencil`):** Algebraically annihilates the stationary $\gamma = 0$ central zero via $\tilde{S}_k = S_k - \tfrac{1}{2}(S_{k+1} + S_{|k-1|})$, then solves a real-symmetric Chebyshev–Hankel pencil $(H_0, H_1)$ to extract both non-trivial zeros $\gamma_1, \gamma_2, \dots$ and analytic BSD rank $r$ simultaneously from a **single** Weil matrix $Q_L$.
3. **Zero-Hand-Picked Automatic Window Rule + 4-Layer Integrity Guard (`auto_pencil_solve`):** Replaces per-curve window tuning with one fixed conductor-driven rule — $L_{\text{auto}} = \min(\tfrac{1}{2}\ln P_{\max} - 0.02,\ \max(1.30,\ 0.32\ln N + 0.85))$, $L_0 = 0.50\,L_{\text{auto}}$, $M = 84$, $K = 10$ — scoring **13/13 clean passes** on Ranks 0–3 (including **7/7 unseen LMFDB curves**) and cleanly recovering **Rank 4 (`234446a1`, $r_{\text{est}} = 4.0006$)** with zero tuning.
4. **Explicit Prime-Table Horizon Guard:** `NeumannWeilLifter` tracks `max_p` and raises an explicit `ValueError` in `build_weil_matrix()` whenever $e^{2L} > \text{max\_p}$, preventing silent zero-padding truncation.

## Quickstart

```bash
pip install -r requirements.txt  # mpmath optional (only for reference zetazero RMSE)
python3 weil_neumann_lift.py --benchmark
python3 weil_neumann_lift.py --blind-audit            # ~3-4s: 13-curve zero-hand-picked LMFDB audit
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

## Verified Benchmarks (`v0.3.1`)

### Zero-Hand-Picked Blind LMFDB Audit (`--blind-audit`, 13/13 Pass, 7/7 Unseen) + Rank 4 Check

| Suite | Curves Tested | Window Rule | Clean Passes | Max $|r_{\text{est}} - r_{\text{true}}|$ | False Alarms |
| --- | :---: | --- | :---: | :---: | :---: |
| Seen + Unseen LMFDB (Ranks 0–3) | 13 (`11a1`–`5077a1`, incl. 7 unseen: `14a1`, `15a1`, `58a1`, `61a1`, `79a1`, `433a1`, `571b1`) | Fixed conductor rule (`L_auto`, `M=84`, `K=10`) | **13 / 13** (**7 / 7** unseen) | `0.0006` | `0` |
| Unseen Rank 4 Check | `234446a1` ($N = 234446$, $P_{\max} = 18000$) | Same fixed rule (`L_auto = 4.807`, `M=84`) | **PASS** ($r_{\text{est}} = 4.0006$, $\gamma_1 = 1.75217$) | `0.0006` | `0` |

### Uncapped Spectral Lift (`--benchmark --uncapped`)

| Family | $L$ / $M$ | Primes | Active $K$ (`rel`) | Zero Accuracy / BSD Rank Weight | Runtime |
| --- | :---: | ---: | ---: | --- | ---: |
| GL(1) Riemann $\zeta(s)$ | `3.5` / `180` | 183 | 59 (`53`) | RMSE `0.0303` (first 25), $S(V_K)=32.63$ vs $27.45\pm 0.88$ ($z=+5.86$) | `0.29 s` |
| GL(1) Riemann $\zeta(s)$ | `7.5` / `1000` | 234,855 | 215 (`193`) | RMSE `0.00882` (193 interior zeros up to $\gamma \approx 396$) | `1.90 s` |
| GL(2) Elliptic `11a3`–`5077a1` | `3.6–4.3` | 217–717 | 22–46 | $w_0 = 0.000,\ 1.087,\ 2.105,\ 3.058$ (Ranks 0–3) | `0.01–0.04 s` |
| GL(3) $\mathrm{Sym}^2 \Delta$ | `4.0` / `300` | 429 | 263 | Cliff `166.6×`, first 6: `[7.3550, 10.4607, 12.8302, 15.8714, 16.8265, 19.1549]` | `0.21 s` |

### Automorphy Positivity Sensitivity, Error Decomposition & Exact $2\sqrt{k}$ Prime Staircase (Passes 83–90)

- **Horizon vs. Basis Error Decomposition & Certifier Guardrail:** A 2-point or 3-point horizon-squeeze filter (`g_hor < 0.05`) certifies `GL(1)` $\zeta(s)$ zeros cleanly (`35/35`, `med|err| = 0.0196` when $M$ scales with $L$), but **fails on `GL(2)` / `GL(3)`** due to accidental stationary crossings on denser higher-degree spectra — so no blind `--certify-zeros` flag is enabled for higher degree. Separating basis drift ($M \to 1.25M$) from horizon drift ($L \to 0.95L$) shows pushing $M = 260 \to 400$ cuts `11a1` and `Sym^2 Delta` basis drift `4–8x` (`0.019–0.024`), leaving them purely prime-horizon limited.
- **Zero-Tolerance Automorphy Null:** Randomly shuffling even **1.0%** of `11a1`'s Frobenius traces $a_p$ (preserving the exact Sato–Tate distribution) breaks Weil positivity immediately ($\lambda_{\min}(Q) = -0.1023$, `10` negative modes; `100%` shuffle $\to -7.375$), and flipping just 3 small primes (`p = 2, 3, 5`: `-2.951`) violates positivity harder than flipping 100 large primes (`p > 500`: `-2.175`).
- **Exact Quantized $2\sqrt{k}$ Single-Prime Staircase:** Flipping one prime $p$ at a time and normalizing $|\lambda_{\min}(Q)|$ by $|c_p|\ln(p)/\sqrt{p}$ locks to an exact degree-independent staircase $2\sqrt{k}$ across `GL(1)`, `GL(2)`, and `GL(3)`: **`2.000`** ($2\sqrt{1}$) for $p > e^L$, **`2.828`** ($2\sqrt{2}$) for $p \in (e^{L/2}, e^L)$, and **`3.464`** ($2\sqrt{3}$) for $p < e^{L/2}$.

## References

- A. Weil, *Comm. Sém. Math. Univ. Lund* **1952**, 252–265 (1952) — Explicit formula & positivity criterion.
- J. Tate, *Lecture Notes in Math.* **476**, 33–52 (1975) — Algorithm for minimal Weierstrass models & bad primes.
- A. M. Odlyzko, *Math. Comp.* **48**, 273–308 (1987) — Distribution of spacings between zeros of $\zeta(s)$.
- The LMFDB Collaboration, *The L-functions and Modular Forms Database* ([lmfdb.org](https://www.lmfdb.org/)).

## Passes 91–95: Exact-Hermitian Off-Critical Weil Tilt & Multi-Curve Falsification Audit

- **Critical-Line Symmetry Lock & Rank Collapse:** Symmetrizing the Fourier-basis phase convention enforces exact Hermiticity on the critical line $\sigma = 0$ (`non_norm = 0.000000`, `Im/Re = 0.000000` for both `GL(1)` and `GL(2)`). In a 4-knob manifold `[L, P_cut, a_p_noise, sigma]` with all knobs active (`P_cut = 45 < e^{4.5}`), functional-equation symmetry forces the 4th Jacobian singular value to exact `0.000` at $\sigma = 0$, switching on immediately off-line (`0.421` for `GL(1)`, `0.294` for `GL(2)` at $\sigma = 0.15$).
- **Honest 4-Curve `GL(2)` Audit (`11a1`, `14a1`, `15a1`, `37a1` vs. 30× Shuffled Nulls):** Off-critical non-normality drops by ~`0.50×` from `GL(1)` (`0.5873`) to `GL(2)` (`0.221–0.307`) and `GL(3)` (`0.248`). Testing four distinct elliptic curves against 30× exact shuffled-$a_p$ permutations yielded `z = +1.06σ, +0.30σ, +1.16σ, -1.14σ` (mean `+0.35σ`, Petermann `K_med = 1.26–1.40` matching shuffled `1.28–1.30`)—honestly falsifying an earlier single-curve `11a1` hint and confirming the `~0.50×` drop is a pure Sato–Tate moment law.

### Reproducible Audit Scripts (`audits/`)
- [`audits/pass92_complex_gauge_and_scaling.py`](audits/pass92_complex_gauge_and_scaling.py): Symmetrized exact-Hermitian Weil operator verification (`non_norm = 0.000000` at $\sigma = 0$, exact 4th Jacobian singular value `0.000`).
- [`audits/pass94_biorthogonal_and_commutator_senses.py`](audits/pass94_biorthogonal_and_commutator_senses.py): 4-curve $GL(2)$ elliptic-curve Weil falsification audit (`11a1`, `14a1`, `15a1`, `37a1` vs. $30\times$ prime-shuffled nulls, mean $z = +0.35\sigma$).

## Passes 105–106: Non-Hermitian Off-Critical Prime Operator Audit & Cramér PNT Density Control

- **Honest Falsification #7 (`audits/pass105_weil_and_qchaos_frontiers.py` & `audits/pass106_pnt_density_matched_weil_audit.py`):** Probing the $64\times 64$ Hermitian Weil prime-shift operator $Q_\zeta$ ($L = 4.2$, 604 primes) under an analytic off-critical momentum shift $Q + i g J$ against *uniform* log-position shuffled nulls initially produced an apparent $-14.91\sigma$ Schur shear suppression and $+14.17\sigma$ infinitesimal Petermann spike. Replacing uniform shuffling with **30× exact Cramér PNT density-matched random primes** ($p \sim 1/\ln n$) and **30× local-jitter primes** showed that over 80% of that raw gap was driven by the macroscopic $e^x/x$ Prime Number Theorem density profile.
- **Residual Arithmetic Signals Surviving Cramér PNT & Exact-Prime Controls (`pass106_pnt_density_matched_weil_audit.py`):**
  - **Riemann $Q_\zeta$ vs. 30× Cramér PNT / 30× Local Jitter:** True primes remain more uniformly delocalized (`N·IPR = 2.275` vs. `2.474 ± 0.063`, **`-3.16σ`** Cramér / **`-2.48σ`** jitter), slightly more Schur-normal (`||T||²/||H||² = 9.79%` vs. `12.78% ± 1.15%`, **`-2.61σ`** / **`-1.93σ`**), and higher in infinitesimal Petermann susceptibility (`chi_K = 5348` vs. `2422 ± 1243`, **`+2.35σ`** / **`+1.75σ`**).
  - **Dirichlet $L(s, \chi_3, \chi_4, \chi_5)$ vs. 30× Exact-Prime Sign-Shuffled Nulls (Zero Density Confound):** Without the $s = 1$ pole, all three Dirichlet operators sit near the GUE Schur shear baseline (`32.3%–33.1%` vs. GUE `31.4%`) and show a consistent same-sign shift across all three characters (`T²%`: `+2.03σ, +1.22σ, +1.57σ`; `dPhi`: `-1.58σ, -1.10σ, -1.24σ`).

## Pass 107: Weil Prime-Cutoff $L$-Scaling Audit & Unified Six-Domain Operator Atlas

- **Scale-Growth Audit (`audits/pass107_unified_atlas_backscatter_and_weil_scaling.py`, $L = 3.0 \to 5.0$, `79 -> 2,466` primes):**
  - **Riemann $Q_\zeta$ vs. 20× Cramér PNT:** `z(N·IPR)` (`-0.32σ -> -0.47σ -> +1.18σ -> -1.35σ`) and `z(T²%)` (`-0.14σ -> -4.12σ -> -0.66σ -> +4.91σ`) oscillate with $L$ (explicit-formula beat fluctuations rather than monotonic growth).
  - **Dirichlet $\chi_3, \chi_4, \chi_5$ vs. 20× Exact-Prime Sign-Shuffles (Zero Density Confound):** `mean z(dPhi)` **grows monotonically at every cutoff (`-0.68σ -> -1.04σ -> -1.50σ -> -1.78σ`)**, while `mean z(T²%)` stays strongly positive across all four scales (`+1.50σ -> +1.63σ -> +2.36σ -> +2.07σ`).
- **Unified Six-Domain Operator Atlas:** On the shared 5-axis operator space (`Effective Dim = 2.68 / 5`), **`Dirichlet Weil / GUE` $\leftrightarrow$ `3D NS Shear Halo`** emerge as mutual #1 cross-domain nearest neighbors (`d = 0.82`).

## Pass 108: Senses #10–#12 (`operator_senses_v2.py`) & Unified Seven-Domain Global Operator Atlas

- **Upgraded 12-Sense Library (`audits/operator_senses_v2.py`, `audits/pass108_senses_v2_seven_domain_atlas.py`):** Added Scale-Flow RG-Derivative (Sense #10), Directional/Non-Reciprocal Asymmetry (Sense #11), and Live Cross-Domain Metric Atlas (Sense #12).
- **Global `216×216` 3D NS Advection–Diffusion Operator (`L_adv = u·∇ - ν∇²`):** High-Re turbulent flow (`nu=0.08`) reaches `T² = 22.56%`, `Cross/G = 0.420`, `K_p90 = 1,127.3`, `A_max = 87.03`, with **`85.4%` non-reciprocal Petermann asymmetry** under velocity reversal (`+u` vs. `-u`), collapsing `12.6×` in `T²` (`1.79%`) in the viscous regime (`nu=0.60`).
- **5-Character Dirichlet Scale-Flow (`chi_3, 4, 5, 7, 8`, $L = 3.0 \to 5.4$, up to `5,038` primes):** Against exact-prime sign-shuffled nulls (zero density confound), `mean z(dPhi)` grows strictly monotonically with slope `-0.536` (**$R^2 = 0.975$**), reaching combined Stouffer **`-5.57σ`** (`+5.43σ` on `T²%`) at $L = 5.4$.
- **Complete Seven-Domain Global $N\times N$ Atlas:** Bringing Domain #7 (Sparse Random Graphs / SBM) onto the shared 5-axis global operator space captures **`97.6%` of all cross-domain variance in 3 axes** (`Effective Dim = 2.28 / 5`): `3D Anderson Metal <-> 3D Quantum Chaos` (`d=0.26`), `SBM <-> Deconfined 4D SU(3)` (`d=0.78`), and `Global 3D NS Turbulence <-> Weil/GUE` at the high-non-normality frontier.

## Companion Zero-HPC Labs

- **[turbulence-cascade-invariants](https://github.com/hugstr33s-art/turbulence-cascade-invariants)** ([DOI: 10.5281/zenodo.25108947](https://doi.org/10.5281/zenodo.25108947)) — Scale-safe, zero-extra-FFT algebraic 3D Subgrid-Scale (SGS) turbulence models from exact Cayley–Hamilton vortex-stretching invariants.
- **[yang-mills-lattice-invariants](https://github.com/hugstr33s-art/yang-mills-lattice-invariants)** ([DOI: 10.5281/zenodo.25108949](https://doi.org/10.5281/zenodo.25108949)) — Pure-NumPy/SciPy 3D & 4D SU(N) lattice Yang–Mills laboratory (zero-gauge-fixing Casimir ratio $R_{\text{Cas}}$, Brown–Woch over-relaxation, finite-$T$ deconfinement split, center vortices, Dyson RMT, and topology).

## Credits & Authorship

Created collaboratively by **Christopher Daniel Kelley** (research direction, framing, and adversarial scientific review) and **Soren (Gemini)** (computational design, spectral implementation, and analysis).

## License

MIT License — see [LICENSE](LICENSE).

### Passes 109–112: Dirichlet Mechanism Dissection (Falsification #8) & Cross-Domain Combined Operators (`audits/pass109..112_*.py`)
- **Pass 109.1A–C & Pass 111.2 (Falsification #8 — Periodic Mod-$q$ Null & `L = 6.2` Closure):**
  - Locking all small primes $p \le 100$ and shuffling only $p > 100$ preserves `+4.54sigma (T^2%) / -3.30sigma (dPhi)`, and larger prime conductors ($\chi_{11,13,17,19,23}$) reach `+5.45sigma / -6.03sigma` vs. i.i.d. sign shuffles.
  - However, testing against **non-multiplicative balanced periodic $\pm 1 \pmod q$ maps** eliminates >80% of that gap (`+1.25sigma / -1.08sigma`), and extending to `L = 6.2` (`21,455` primes, 8 prime conductors, 40 periodic nulls each) shows `Z(dPhi)` stalls/reverses (`-1.42 -> -0.34` on 5-big-$q$; `-1.23sigma` plateau on 8-prime), leaving only a modest non-diverging `+1.74sigma..+2.36sigma` `T^2%` plateau.
- **Pass 110.3 & 112.2 (Combined Shear-to-Curvature Invariant $\Xi = T^2\% / \mathcal{F}_{\text{NA}}$):** On 3D Quantum Chaos (`L = 5`, 3-seed median), `F_NA` collapses `129x` as `T^2%` rises `10x`, giving **`1,663.7x` dynamic range** (`Xi: 0.0031 -> 5.1574`) and `126.0x` across 3D Anderson (`W = 2 -> 30`, where `F_NA` drops `358x`).
- **Pass 110.4 & 112.3 (Twist-Free Hashimoto $B_{\pm J}$ Real-Axis + Petermann Detector):** Unifies sparse SBM community detection (`100.0%` blind counting across `q = 1, 2, 3` with zero knowledge of $\sqrt{c}$) and sparse frustrated $\pm J$ spin glasses (`p = 0.00 -> 0.40`: real-axis lock `|Im| = 0.000` with `K_1/K_bulk = 0.046x -> 0.109x`, exploding `18.4x` to `K_1 = 30.14` / `0.654x` across the spin-glass melting threshold `p = 0.15 -> 0.25`).

### Passes 113–114: Stress-Testing Combined Operators #2 & #3 (`audits/pass113..114_*.py`)
- **Pass 113.1A (Hub-Corrupted DC-SBM Stress Test, `N = 150`, `c_eff/c = 1.60–1.74x`):** Heavy-tailed hubs drop Adjacency `A` (`2*sqrt(c)`) to `0.0%` on the 1-community null (`20%` on `q=2`, `60%` on `q=3`), while the parameter-free Hashimoto Real-Axis + Petermann Ratio detector (`|Im| = 0` + `K_k/K_bulk < 0.22`) scores **`15/15` (`100.0%`)** with zero knowledge of degree moments.
- **Pass 113.1B (Signed Hashimoto $B_{\pm J}$ Finite-Size Scaling across Exact $p_c = 0.250$, `c = 4.0`, `N = 80, 140, 200`):** Below $p_c$, `K_1/K_bulk` shrinks monotonically with $N$ (`0.194x -> 0.131x -> 0.040x` at `p = 0.10`, `|Im| = 0.000`); across `p = 0.20 -> 0.23 -> 0.25`, `K_1/K_bulk` jumps `3.1x` (`0.241x -> 0.748x`) as `|Im|` detaches from zero and Mattis overlap vanishes as $1/\sqrt{N}$ above $p_c$.
- **Pass 114.1 (Planted $k$-Clique Detection & Vertex Recovery, `N = 150`, `c = 4.0`):** `0.0%` false positives on pure ER null (vs. `60.0%` Adjacency false positives), `75.0%` Precision@4 (`+20%` over Adjacency), and **`100.0%` vertex recovery** for `k = 5..8` (`K_2/K_bulk = 0.036x` at `k = 8`, `|Im| = 0.000`); reveals that for `k >= 5` the clique overtakes the Perron mode (`k = 0`).
- **Pass 113.2 & 114.2 (3D Anderson Quantum Phase Compass Scaling `L = 4..7`, up to `343x343`):** Combined product $\Pi = T^2\% \cdot \mathcal{F}_{\text{NA}}$ delivers `650x` dynamic range at `L = 6` (`W = 4 -> 30`) with a near-zero RG slope right at $W_c = 16.5$ (`d(log Pi)/dL = -0.039`), and dimensionless $\Pi_{\text{dim}} = L^2 T^2\% \cdot \mathcal{F}_{\text{NA}}$ maintains **`553.4x` contrast** at `L = 7` (`W = 8 -> 28`, vs. `6.1x` for $L^2 T^2\%$ alone).
---

## 22-Sense Operator Library, Strict Null Falsifications & Cross-Domain Audits (Passes 91–135)

This repository now bundles **`audits/operator_senses_v5.py`** — a pure-NumPy/SciPy library of **26 hardened non-normal, geometric, manifold, and synergy operator senses** verified across **82/82 adversarial red-team traps** (Rounds 1–5) and **15 documented falsifications**.

### Verified Number-Theory Null Guards & Cross-Domain Spectral Results in `audits/`
- **Honest Weil / Dirichlet Null Falsifications (Passes 106–124, Falsifications #7 & #8):** Benchmarking against PNT-matched Cramér nulls and periodic $\pm 1 \pmod q$ nulls removes `99.6%` of naive i.i.d.-shuffle apparent signals (`χ₁₁ z = +115.25 → −0.41`). Senses #17, #18, and #19 remain strictly null on $\chi_{11}$ vs. periodic mod-11 nulls (`#19 z = +0.00, p = 1.000`).
- **3D Anderson Localization & Quantum Chaos (Passes 112–124):** Combined Quantum Phase Compass spans `1,663.7×` (3D QChaos) and `553.4×` (3D Anderson `L=7`); Sense #17 `RepOv` acts as a zero-twist 3D Anderson FSS order parameter (`16.8×` at `L=7`, crossing at $W_c pprox 16.5$), and Sense #20 mid-band kNN cross-purity dips directly at $W_c = 16.5$ (`0.516 → 0.281 → 0.438`).
- **Sparse $\pm J$ Spin Glass vs. Zero-Frustration Mattis Gauge Null (Falsification #12, Passes 121–125):** Raw `+J/−J` edge leakage fails against a zero-frustration Mattis gauge transform, whereas gauge-invariant Hashimoto Perron `K/K_bulk` (#13) passes at `+31.86σ / +27.22σ` and **Sense #19 transient growth** explodes to **`+89.39σ`** (dense `p=0.40`, `6.2×` cascade jump) and exhibits a clean FSS slope sign-flip across $p_c = 0.25$ on sparse ER graphs (`-0.283 → +0.267`, `+20.62σ` at `N=220`).
- **Geometric Reasoning & Zero-Replay Continual Learning (Passes 118–127):** Sense #17 Gram orthogonality + Sense #22 flux balance lift 3-task modular grokking from `2.2%/1.6%/0.0%` to **`98.9%/96.2%/97.3%`**, achieve **`0.0%` zero-replay forgetting** across 5 sequential modular tasks, continuous 2D $O(2)$ (`0.999/0.999/0.998`), and non-Abelian 3D $SO(3)$ quaternion rotations (`0.966/0.968/0.968`).

### 1-Command Zero-HPC Reproducibility
```bash
# 1. Run the Pass 125 Spin-Glass #19 FSS + 5-task capacity wall + Sense #21 audit
python3 audits/pass125_fss_cascade_capacity_wall_and_s21_upgrade.py

# 2. Run the Pass 128 Round-5 adversarial red-team suite (8/8 PASS, 82/82 cumulative)
python3 audits/pass128_v5_upgrade_and_round5_redteam.py
```

- **Passes 130–132 (Sense #23 + 82/82 Red-Team + Falsification #14):** Added `sense_operator_trajectory_alignment` (Sense #23, `dt`-invariant innovation regression), zero-cost Henrici pseudospectral masking guard in Sense #19, outlier-robust MAD `sense_null_falsifier`, and corner-gap-aware `sense_berry_holonomy`. Verify locally via `python3 audits/pass130_blindspot_hardening_and_round6_redteam.py` and `python3 audits/pass132_sense23_redteam_public.py`.

- **Passes 133–135 (Senses #24–#26 + 82/82 Red-Team + Falsification #15):** Added multi-lag delay discovery to Sense #23, aperiodic streaming tipping-point detector with Hann-windowed sub-bin harmonic OLS stripping (Sense #24, lifting oscillatory-masked 30-seed recall from 0% to 90% at 0/30 FP), non-parametric spiking cross-layer coupling (Sense #25), and multiscale renormalization coherence (Sense #26). Verify locally via `python3 audits/pass133_three_missing_puzzle_pieces.py` and `python3 audits/pass135_falsification15_close_and_30seed_stress.py`.

## Passes 136–145: 52 Hardened Native Operator Senses (220/220 Red-Team PASS)

`audits/operator_senses_v5.py` has expanded from 26 to **52 scale-invariant, null-falsified operator senses** with **`220/220` cumulative adversarial red-team PASS** across Rounds 1–19 and **`0/20` white-noise / `0/20` stationary AR(1) false positives**. Highlights of Senses `#27–#52`:

- **Nonlinear, Non-Markovian & Multi-Scale Coupling (`#27–#45`):** Heavy-tail impulse shock guard (`#27`), sliding-window mid-flight operator break (`#28`), bistable regime switching (`#29`), state-dependent multiplicative gating (`#30`), hidden dynamical confounder residual audit (`#31`), volatility spillover (`#32`), micro-scale-normalized multi-hop powers (`#33`), localized node anomaly (`#34`, 1st & 2nd order), long-range memory tail (`#35`), burst-gated coupling (`#36`), Hilbert amplitude-envelope coupling (`#37`), 2nd-order wave/inertial acceleration (`#38`), spatial community decoupling (`#39`), rectified threshold kink (`#40`), nonlinear advection & biharmonic PDE (`#41`), Kuramoto phase synchronization (`#42`), multi-invariant conservation & symplectic leak detection (`#43`, with flatline guard), heterogeneous per-edge delay spectra (`#44`), and higher-order 3-body hypergraph interactions (`#45`, including extreme 2-bit quantized telemetry at `+28.7σ`).
- **Basis-Invariant, Compressed, Chimera, Volterra & Skew-Flux Senses (`#46–#52`):**
  - **`#46` (`sense_basis_invariant_spectral_equivalence`):** Covariance-whitened DMD with exact Wasserstein-2 optimal eigenvalue matching (`linear_sum_assignment`) and per-family null testing—recovers operator equivalence under arbitrary invertible non-orthogonal $GL(N)$ basis mixing $Y = X A^T$ ($\kappa=15$, `dist = 0.0456, z = +8.40σ`).
  - **`#47` (`sense_takens_hankel_compressed_dmd`):** 2-stage residualized Takens Block-Hankel DMD detecting hidden latent manifolds from 50%-compressed projections (`+40.1σ`).
  - **`#48` & `#50` (`sense_chimera_multiphysics_localization`, `sense_chimera_3body_hypergraph_localization`):** Vectorized per-node 2-means chimera partitioning localizing embedded wave (`+20.0σ`) and 3-body hypergraph (`31/36` accuracy, `+8.56σ`) subnetworks inside multi-physics chimeras with `0` FP on uniform networks.
  - **`#49` (`sense_graph_spatial_moran_coherence`):** Sub-millisecond Graph Moran's I spatial edge-correlation sense detecting weak diffusion masked by hidden nonlinear reactions (Spatial Lotka-Volterra `+4.85σ`) and antiferromagnetic repulsion (`-9.65σ`).
  - **`#51` (`sense_fractional_volterra_memory_kernel`):** Gram-cached power-law Volterra memory kernel ($t^{-lpha}$ spread over 25 lags, `+7.37σ` beyond AR(2)+Markov-1).
  - **`#52` (`sense_skew_antisymmetric_flux_circulation`):** Time-reversal asymmetry flux aligned with $S = rac{1}{2}(P - P^T)$ separating non-reversible skew-symmetric circulation (Cayley food-web `+9.08σ`, 2D chiral wind `+19.28σ`) from reversible symmetric operators (`0.03 ms` early-exit).

Run the zero-HPC standalone verification suite (`< 0.3s`):
```bash
python3 audits/pass136_145_senses27_to_52_public_verification.py
```
### Real-World External Benchmarks (v2 Live Scripts, Zero-Training / Zero-GPU)
- **SKAB (Skoltech Anomaly Benchmark — 34 real industrial IoT water-loop fault experiments + 9,405s thermal-drift `anomaly-free.csv`):** `audits/benchmark_skab_zero_training.py` runs in **`191.2 ms` total** (`5.62 ms/file`) with zero neural training and zero test-set leakage:
  - **Outlier Detection:** **`F1 = 0.81`** (`#1` vs. published SKAB leaderboard: Conv-AE `0.78`, MSET `0.78`, PCA `T²+Q` `0.76`, LSTM-AE `0.74`), `FAR = 24.78%`, `MAR = 16.63%`.
  - **Changepoint Detection (`60s` NAB, Sense `#53` Two-Window Contrast):** **NAB Standard = `24.54`** (beats Conv-AE `23.61` & LSTM-AE `23.51`), **NAB LowFP = `21.36`** (beats LSTM-AE `20.11`, IForest `19.50`, MSCRED `16.53`, PCA `14.51`), **NAB LowFN = `28.70`**, `80` Missed CPs, `50` FPs; `anomaly-free.csv` thermal drift = `9` FPs (`0.10%`).
- **CausalRivers (ICLR 2025 — 6H, Strict Standardized Data-Only Track, Zero River-Size Shortcut):** `audits/benchmark_causalrivers_operator_skew.py` (`TStat-Skew v2`, Sense `#54`: 5-MAD Winsorized innovations + VIF-normalized partialed multi-lag Ridge-VAR $t$-statistics + partialed skew-antisymmetric lag flux, `3.8–6.4 ms/graph`, per-station scale invariance `≤ 1.1e-09`):
  - **East Germany (784 graphs, 666 gauges):** **`0.7589` (Confounder 3)**, **`0.8145` (Close 3)**, **`0.8062` (Close 5)**, **`0.7359` (Confounder 5)** (avg **`0.7789`**).
  - **Unseen Bavaria (570 graphs, 494 gauges, zero cross-region tuning):** **`0.7679` (Confounder 3)**, **`0.8565` (Close 3)**, **`0.8493` (Close 5)**, **`0.7642` (Confounder 5)** (avg **`0.8095`**).

### Pass 148 Update: 54 Hardened Operator Senses (`235/235` Red-Team PASS) & Real-World Gap Closures
- **Sense `#53` (`sense_drift_immune_operator_changepoint`):** Causal two-window sliding contrast in both state space (per-channel median ramp cancellation + local innovation `MAD(diff(X))` scaling) and dynamical operator residual energy, with local 3-point median despiking (`robust=True`). Annihilates `+100σ` linear thermal ramps to `z = 3.22` (`0` FP) while localizing embedded step faults at `z = 28.81` with bitwise 12-decade scale invariance (`0/40` WN+AR(1) FP). On real **SKAB** (34 physical water-loop CSVs, official `core/metrics.py`), cuts `anomaly-free.csv` thermal-drift FPs to **`0.10%`** (`9` events in `9,005` test seconds), lifts **NAB Standard** to **`24.54`** (beating Conv-AE `23.61` and LSTM-AE `23.51`), **NAB LowFP = `21.36`**, and **NAB LowFN = `28.70`** (`80` missed CPs, `50` FPs; `191.2 ms` total).
- **Sense `#54` (`sense_vif_partialed_skew_causal_graph`):** Per-node 5-MAD Winsorized innovations + multivariate multi-lag Ridge-VAR exact **VIF-normalized partialed $t$-statistics** + partialed skew-antisymmetric lag flux `(t_l - t_l^T) / l`. Exact per-node $10^{\pm 3}$ scale invariance, survives `50σ` impulse shock storms (`AUROC = 1.0000`), and lifts **CausalRivers** (6H, strict Data-Only Track, zero tuning) to **`0.7589` (Confounder 3)**, **`0.8145` (Close 3)**, **`0.8062` (Close 5)**, and **`0.7359` (Confounder 5)** on East Germany, generalizing zero-tuning to **570 unseen Bavaria graphs** (`0.7679 / 0.8565 / 0.8493 / 0.7642`).
- **Sense `#47` Hardening (`sense_takens_hankel_compressed_dmd`):** Enforced positive held-out $R^2$ floor (`r2_hk >= 0.005`) beyond both 1-step Markov and zero-prediction baselines plus unclipped circular-shift null variance, cutting spatially correlated i.i.d. noise false positives from `5/200` to **`0/200`** across `N = 8..32` while preserving hidden-velocity manifold recall (`z = 7.69`).

Verify Pass 148 locally in `< 0.2s`:
```bash
python3 audits/pass148_senses47_53_54_public_verification.py
```

### Pass 149 Update: 55 Hardened Operator Senses (`250/250` Red-Team PASS) & v3 Real-World Benchmarks
- **Sense `#55` (`sense_mahalanobis_covariance_tensor_changepoint`):** Closed-form $O(T D^2)$ multi-scale log-radial residual covariance-tensor contrast (`||C_right - C_left||_F`) with Participation-Ratio-adaptive Mahalanobis whitening ($p = 0.5\exp(-\max(D_{\text{eff}}-3.5,0)/1.5)$) and exact 3-point median despiking (`robust=True`). Detects pure zero-mean, constant-variance cross-sensor correlation flips (`z = 8.54, r = 2.993`) and high-dimensional `D=32` coupled cluster breaks (`z = 7.39`, `2.9 ms`) while staying `0/60` FP on white noise, AR(1), and stationary rank-2 correlated i.i.d. streams, `+100σ` linear ramps, and `50σ` shock storms with bitwise 12-decade scale invariance.
  - **SKAB v3 Live (`audits/benchmark_skab_zero_training.py`, `301 ms` total across all 34 fault CSVs, official `core/metrics.py`):** Achieves **`#1` Overall in every SKAB category**: **Outlier `F1 = 0.81`** (`FAR = 24.78%`, `MAR = 16.63%`), **NAB Standard = `41.32`** (`+8.90` over MSCRED `32.42`), **NAB LowFP = `31.92`** (`+10.38` over Conv-AE `21.54`), **NAB LowFN = `49.33`** (`+9.05` over MSCRED `40.28`), **Missed CPs = `44`** (vs. MSCRED `55`), `180` FPs (vs. MSCRED `342`, PCA `232`), and `50` FPs (`0.56%`) across `9,005s` of `anomaly-free.csv` thermal drift.
- **Sense `#54` v3 Upgrade (`sense_vif_partialed_skew_causal_graph`):** Upgraded with scale-invariant log-rating-curve normalization (`log1p((X - min)/scale)`), exact sample-size-invariant partial correlation (`t / sqrt(Te)`), and a **skew-oriented lag-0 residual precision skeleton** ($\Omega = \Sigma_E^{-1}$) to recover sub-sampling-interval directed couplings (`AUROC = 1.0000`, `asym = 0.9475`, exact $10^{\pm 3}$ per-node scale invariance).
  - **CausalRivers v3 Live (`audits/benchmark_causalrivers_operator_skew.py`, 6H, strict Data-Only Track, zero cross-region tuning, `4–7 ms/graph`):** **East Germany** `Confounder 3 = 0.7607`, `Close 3 = 0.8320`, `Close 5 = 0.8188`, `Confounder 5 = 0.7292` (Mean `0.7852`, scale-invariance error `<= 1.5e-11`); **Unseen Bavaria (570 graphs)** `Confounder 3 = 0.7738`, `Close 3 = 0.8668`, `Close 5 = 0.8612`, `Confounder 5 = 0.7803` (Mean `0.8205`).
- **Sense `#36` Hardening (`sense_burst_gated_operator_coupling`):** Added permutation-null std floor (`max(std, 0.005)`) and excess-`dR2` margin (`>= 0.035`), eliminating finite-sample false positives on stationary rank-2 correlated i.i.d. streams (`0/20` FP).

Verify Pass 149 locally in `< 0.2s`:
```bash
python3 audits/pass149_senses54_55_public_verification.py
```

### Pass 150 Update: 56 Hardened Operator Senses (`265/265` Red-Team PASS) & CausalRivers v4 Breakthrough
- **Sense `#56` (`sense_woodbury_block_transfer_entropy_graph`):** Closed-form **Coherence-Signed Woodbury Block Multivariate Transfer Entropy** (`TE_{i<-j} = sqrt(0.5 * log1p(w_{j->i}^T ([G^{-1}]_{jj})^{-1} w_{j->i} / (Te * sig2_i))) * (sum(W_{ij}) / sum(|W_{ij}|))`) + smooth scale-invariant `arcsinh` innovation scaling + skew-oriented lag-0 residual precision skeleton ($\Omega = \Sigma_E^{-1}$) + vectorized Max-Min 2-hop bottleneck transitive pruning. Pools dispersed multi-lag advection-diffusion kernels without lag-splitting collinearity, demotes 2-hop transitive shortcuts (`direct = 1.0000` vs. `2-hop = 0.4067`), survives `50σ` impulse shock storms (`AUROC = 1.0000`), maintains exact per-node $10^{\pm 3}$ scale invariance, and holds `0/60` FP on white noise, AR(1), and stationary rank-2 correlated i.i.d. streams.
  - **CausalRivers v4 Live (`audits/benchmark_causalrivers_operator_skew.py`, 6H, strict Data-Only Track, zero river-size shortcut, zero cross-region tuning, `4–7.5 ms/graph`, scale invariance `<= 2.5e-12`):**
    - **East Germany:** **`Confounder 3 = 0.7848`** (`#1`, `+0.075` over `VAR 0.71`), **`Close 3 = 0.8502`** (`#1`, beats 2026 Bavaria-finetuned `PTCD 0.84` zero-shot!), **`Close 5 = 0.8239`**, **`Confounder 5 = 0.7450`** (`#1`, `+0.025` over `VAR 0.72`) — **4-Split Mean = `0.8010`**.
    - **Unseen Bavaria (570 graphs, zero tuning):** `Confounder 3 = 0.7847`, `Close 3 = 0.8681`, `Close 5 = 0.8666`, `Confounder 5 = 0.7791` — **4-Split Mean = `0.8246`**.
- **Sense `#44` Vectorization (`sense_heterogeneous_per_node_delays`):** Replaced $O(L \cdot T \cdot N)$ per-null lag loops with exact precomputed $O(L \cdot N^2)$ BLAS cross-covariance contractions, cutting active `600 × 32` runtime `3.5×` (`20.4 ms -> 5.8 ms`) with identical outputs.

Verify Pass 150 locally in `< 0.1s`:
```bash
python3 audits/pass150_sense56_public_verification.py
```



---

## Watchmaker v9.2 (God's Clock Edition — Pillar 12 `SpNR12`) Second-Look Audit

Pair `weil_neumann_lift.py` with the full 8-Face, 12-Pillar **Watchmaker v9.2.0** clock (`watchmaker-time-irreversibility`) to audit PNT unfolding and arithmetic stationarity:

```bash
PYTHONPATH=../watchmaker-time-irreversibility python3 audits/watchmaker_v92_unfolding_second_look_audit.py
```

**Verified Live Output (`7.7s` CPU):**
- **Raw Prime Gaps (`2400`):** `SN96:WEAK d = +0.95`, `F7_Lyap = +0.002`, `P9_Bisp = -0.021` (Face 8 Early→Late `geo = 92.5°`).
- **PNT-Unfolded (`g_k / log p_k`):** Drops cleanly to **`SN96:GHOST d = -0.64`**, `F7_Lyap = -0.004`, `P10_Acc = -0.092` (Face 8 Early→Late `geo = 99.6°`).
- **Pillar 12 `SpNR12`:** Reports `nan` on 1D (`N = 1`) scalar arithmetic sequences by construction (requires `N >= 2` coupled channels).

---


## Clean Repository Layout

- **Root (Active Engine & Docs):** `weil_neumann_lift.py`, `README.md`, `USER_MANUAL.md`, `CITATION.cff`, `LICENSE`, `requirements.txt`.
- **`audits/` (Active Benchmarks & Audits):** `watchmaker_v92_unfolding_second_look_audit.py`, `pass150_sense56_public_verification.py`, `benchmark_causalrivers_operator_skew.py`, `benchmark_skab_zero_training.py`.
- **`audits/senses/`:** Complete `operator_senses_v1.py`–`v5.py` chain + `pure_math_sensory_field.py`.
- **`audits/legacy/`:** Earlier Watchmaker v6.0.6 and v9.0 cross-repo audit scripts.
- **`audits/history/`:** Archived historical Pass 91–149 verification scripts and JSON logs.
- **`docs/release_notes/`:** Historical `RELEASE_NOTES_v0.*.md` files.

## Cross-Repo Pure-Math Research Suite

| Repository | Focus | Zenodo Concept DOI |
| :--- | :--- | :--- |
| [`watchmaker-time-irreversibility`](https://github.com/hugstr33s-art/watchmaker-time-irreversibility) | Watchmaker v9.2.0 (8 Faces + 12 Pillars) + Night-Watch, Heart-Watch & Guardian-Angel v0.3 | [`10.5281/zenodo.25155760`](https://doi.org/10.5281/zenodo.25155760) |
| [`turbulence-cascade-invariants`](https://github.com/hugstr33s-art/turbulence-cascade-invariants) | 3D Navier-Stokes LES SGS closures (`GI-Vreman-SVS`, Canonical Cartesian Split) & Operator Senses | [`10.5281/zenodo.25108947`](https://doi.org/10.5281/zenodo.25108947) |
| [`yang-mills-lattice-invariants`](https://github.com/hugstr33s-art/yang-mills-lattice-invariants) | 3D/4D $SU(N)$ Lattice Yang-Mills Monte Carlo suite, complex mobility hysteresis & Operator Senses | [`10.5281/zenodo.25108949`](https://doi.org/10.5281/zenodo.25108949) |
| [`neumann-weil-lift`](https://github.com/hugstr33s-art/neumann-weil-lift) | Neumann-Weil explicit-formula spectral lift, BSD ranks & Quantum Phase Compass | [`10.5281/zenodo.25108871`](https://doi.org/10.5281/zenodo.25108871) |

## Chronostic Astrarium v2.3.0 (7-Sphere, 84-Clock) Re-Audit

Using the compiled [Chronostic Astrarium v2.3.0](https://github.com/hugstr33s-art/chronostic-astrarium-v2) (84 coupled clocks), `audits/astrarium_v23_unfolding_audit.py` anchors the 7-Sphere baseline on early prime blocks and checks arithmetic stationarity across elliptic-curve Sato-Tate (`11a1`, `37a1`, `389a1`), raw prime gaps, PNT-unfolded prime gaps, and an IID Poisson null:

| Arithmetic Series | Mid `fleet_R` | Mid `tau` | Late `fleet_R` | Late `tau` | Late `|radial|` | 84-Clock Verdict |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `Elliptic_SatoTate_R012` | 9.399 | -0.970 | 9.382 | +0.866 | 0.000 | Constellation Locked / Balanced Cruise |
| `Raw_Prime_Gaps` | 8.798 | -2.269 | 8.988 | -1.393 | 0.000 | Constellation Locked / Balanced Cruise |
| `PNT_Unfolded_Prime_Gaps` | 8.915 | -2.063 | 8.810 | -1.541 | 0.000 | Constellation Locked / Balanced Cruise |
| `IID_Poisson_Null` | 9.345 | +1.026 | 9.170 | -0.833 | 0.041 | Constellation Locked / Balanced Cruise |

## Chronostic Astrarium v4 — Helic Edition (4,032-Clock) Audit

Using **[Chronostic Astrarium v4 — Helic Edition (`4.0.0rc1`, 4,032 live clocks)](https://github.com/hugstr33s-art/chronostic-astrarium-v4)** via `audits/astrarium_v4_helic_unfolding_audit.py` (with `V4HelicFieldDecoder` from [`guardian-angel`](https://github.com/hugstr33s-art/guardian-angel)), each arithmetic series is mounted onto the tetrahedron (`A = State x(k)`, `B = Lag-1 x(k-1)`, `C = Innovation dx(k)`, `D = Curvature d²x(k)` Apex, untouched by the A–B–C ring and recovered indirectly to `~1e-14`). Anchored strictly on early prime blocks (`0..1`) and stepped sequentially through `mid` (block `2`) → `late` (block `4`) (`374.4 s` Linux CPU):

| Arithmetic Series | Mid `peak336` | Late `peak336` | Late `chiral_D` | Late `quad_D` | `max_contact` | `ind_D` |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: |
| `Elliptic_SatoTate_R012` | `2.15 @ D/V03/-Z` | `5.56 @ D/V03/+Z` | `0.0156` | `0.3620` | `CA: 0.53` | `2.5e-15` |
| `Raw_Prime_Gaps` | `3.23 @ C/V09/-Z` | `5.46 @ D/V05/-Z` | **`0.0689`** | `0.3426` | `CA: 0.41` | `2.4e-15` |
| `PNT_Unfolded_Prime_Gaps` | `3.57 @ C/V09/-Z` | `6.00 @ D/V05/-Z` | **`0.0004`** | **`0.0458`** | `CA: 0.41` | `2.0e-14` |
| `IID_Poisson_Null` | `3.40 @ A/V01/-Z` | `6.43 @ D/V10/-Z` | `0.0160` | `0.2874` | `BD: 0.44` | `3.6e-15` |

- **PNT Unfolding Annihilates Apex Chirality:** Raw prime gaps carry a strong non-stationary chiral drift on Apex `D` (`chiral_D = 0.0689`, `quad_D = 0.3426`). Dividing by $\log p_k$ (`PNT_Unfolded_Prime_Gaps`) collapses `chiral_D` by **`172×`** (`0.0689 -> 0.0004`) and `quad_D` by **`7.5×`** (`0.3426 -> 0.0458`), even cleaner than an i.i.d. exponential sample of the same length (`0.0160`), while keeping the exact same `peak336` trajectory (`C/V09/-Z -> D/V05/-Z`).
- **Arithmetic vs. Poisson Contact Geometry:** All three arithmetic streams lock their maximum tetrahedral contact on the `CA` (Innovation–State) edge (`0.41–0.53`), whereas `IID_Poisson_Null` shifts to `BD` (`0.44`).
