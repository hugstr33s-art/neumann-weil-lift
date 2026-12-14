# v0.2.0 — Uncapped BSGS BLAS Prime Scaling & GL(3) Conditioning

- **Uncapped Prime Scaling (327× beyond v0.1.1):** Exact O(sqrt(M) * N) Baby-Step / Giant-Step BLAS factorization + vectorized m=1 prime pass lifts GL(1) zeta(s) up to **L = 7.5 (234,855 primes, 193 interior zeros at RMSE = 0.00882) in 1.90s** on CPU with zero approximation.
- **Vectorized C-Speed Kernels & Fast NT:** Upgraded Archimedean kernels to `scipy.special.digamma` (`mpmath` now optional); added O(p) quadratic-residue table for elliptic-curve `a_p` (**14.5× faster**) and Jacobi triangular-cube identity for exact Ramanujan `tau(n)` (**7.2× faster**).
- **GL(3) Boundary-Ghost Fix:** SVD-conditioned interior Gram projection + interior-support ghost rejection (`w_in >= 0.25` for negative modes) eliminates the spurious `0.0` on GL(3) `Sym^2 Delta` (`w_in = 0.00008`) while preserving exact BSD Rank 0–3 central zero weights (`w_in = 0.915–0.979`).
- **Ergonomics:** Added `recommend_basis_size()`, `LiftResult.reliable_count`, and `--uncapped` CLI flag.
