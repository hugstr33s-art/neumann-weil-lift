# Release Notes — `neumann-weil-lift` v0.3.1

## Highlights
1. **Exact Tate-Minimality Weierstrass Discriminant Bad-Prime Guard (`audit_weierstrass_bad_primes`, Eq. 119):**
   - Computes exact integer $(\Delta_E, c_4)$ directly from Weierstrass coefficients $(a_1, a_2, a_3, a_4, a_6)$ and checks all sieved primes $p \le \text{max\_p}$ dividing $\Delta_E$ in $O(\pi(\text{max\_p}))$ time (never hanging on large discriminants).
   - Uses Tate's minimality criterion ($v_p(\Delta_E) < 12$ or $v_p(c_4) < 4$) to raise an explicit `ValueError` whenever a provably minimal bad prime is missing from `conductor` (closing the Pass 75 large-ramified-prime blindspot such as omitted $p = 389$ on `389a1`) while avoiding false alarms on non-minimal scaled models.
2. **Rank-4 Blind Stress Verified (`234446a1`, $N = 234,446$):**
   - Confirmed that the unmodified Eq. 117 fixed `M = 84` rule recovers `r_est = 4.0006` and `gamma_1 = 1.75217` (zero flags) identically to a 5× larger `M = 400` basis.
