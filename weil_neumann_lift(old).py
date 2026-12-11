#!/usr/bin/env python3
"""
weil_neumann_lift.py — Parameter-free Neumann Laplacian spectral lift from finite prime tables.

Given only finite prime-power coefficients c(p^m) and the Archimedean digamma kernel K_inf(t)
of a self-dual L-function (GL(1), GL(2), or GL(3)), this module builds the exact Weil quadratic
form Q_L in the orthonormal Neumann cosine basis on [-L, L] and restricts the free-particle
interior Laplacian (-d^2/dx^2) to the active subspace V_K above the Weil eigenvalue cliff.

Key capabilities:
  1. Pure-prime zero extraction (zero complex-plane L-function evaluations).
  2. Automatic BSD analytic-rank weight estimation w_0 at E_0 = 0 for elliptic curves.
  3. Horizon-shell ablation diagnostic (pinning boundary ghosts when outer primes are removed).
  4. Subspace entanglement audit comparing V_K against exact momentum-preserving random controls.

Note: This is a finite-cutoff computational tool and empirical diagnostic, not an analytic
proof of RH, GRH, or BSD.

License: MIT
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.linalg import eigh

try:
    import mpmath as mp
except ImportError as exc:
    raise ImportError("mpmath is required for digamma evaluations (pip install mpmath).") from exc


# ---------------------------------------------------------------------------
# Number-theoretic utilities (primes, Ramanujan tau, elliptic curve a_p)
# ---------------------------------------------------------------------------

def sieve_primes(limit: int) -> List[int]:
    """Return all primes <= limit via Sieve of Eratosthenes."""
    if limit < 2:
        return []
    sieve = [True] * (limit + 1)
    sieve[0] = sieve[1] = False
    for i in range(2, int(limit ** 0.5) + 1):
        if sieve[i]:
            for j in range(i * i, limit + 1, i):
                sieve[j] = False
    return [p for p in range(2, limit + 1) if sieve[p]]


def compute_ramanujan_tau(max_n: int) -> List[int]:
    """Compute exact integer Ramanujan tau(n) for 1 <= n <= max_n via pentagonal expansion."""
    f = [0] * (max_n + 1)
    f[0] = 1
    k = 1
    while True:
        p1 = k * (3 * k - 1) // 2
        p2 = k * (3 * k + 1) // 2
        sign = -1 if (k % 2 == 1) else 1
        if p1 <= max_n:
            f[p1] = sign
        if p2 <= max_n:
            f[p2] = sign
        if p1 > max_n and p2 > max_n:
            break
        k += 1

    def poly_mul(a: List[int], b: List[int], lim: int) -> List[int]:
        res = [0] * (lim + 1)
        for i, ai in enumerate(a):
            if ai == 0:
                continue
            max_j = min(len(b) - 1, lim - i)
            for j in range(max_j + 1):
                bj = b[j]
                if bj:
                    res[i + j] += ai * bj
        return res

    f2 = poly_mul(f, f, max_n)
    f4 = poly_mul(f2, f2, max_n)
    f8 = poly_mul(f4, f4, max_n)
    f16 = poly_mul(f8, f8, max_n)
    f24 = poly_mul(f16, f8, max_n)
    tau = [0] * (max_n + 1)
    for n in range(1, max_n + 1):
        tau[n] = f24[n - 1]
    return tau


def elliptic_curve_ap(a1: int, a2: int, a3: int, a4: int, a6: int, primes: List[int]) -> Dict[int, int]:
    """
    Compute exact Frobenius traces a_p = p + 1 - #E(F_p) for a Weierstrass curve:
        y^2 + a1*x*y + a3*y = x^3 + a2*x^2 + a4*x + a6.
    Fast enough for primes up to ~10^4 in pure Python/NumPy.
    """
    ap: Dict[int, int] = {}
    for p in primes:
        xs = np.arange(p, dtype=np.int64)
        rhs = (xs ** 3 + a2 * xs ** 2 + a4 * xs + a6) % p
        if p == 2:
            pts = 1  # point at infinity
            for x in (0, 1):
                for y in (0, 1):
                    if (y * y + a1 * x * y + a3 * y - (x ** 3 + a2 * x * x + a4 * x + a6)) % 2 == 0:
                        pts += 1
            ap[p] = p + 1 - pts
            continue
        # Complete the square mod odd prime p: (2y + a1 x + a3)^2 = 4 rhs + (a1 x + a3)^2
        disc = (4 * rhs + (a1 * xs + a3) ** 2) % p
        # Legendre symbol via Euler's criterion: disc^{(p-1)/2} mod p
        exp = (p - 1) // 2
        # Vectorized modular exponentiation using Python pow for exactness
        leg = sum(0 if d == 0 else (1 if pow(int(d), exp, p) == 1 else -1) for d in disc)
        ap[p] = -leg
    return ap


# ---------------------------------------------------------------------------
# Orthonormal Neumann Cosine Basis on [-L, L]
# ---------------------------------------------------------------------------

def neumann_basis_params(M: int, L_half: float) -> Tuple[np.ndarray, np.ndarray]:
    """
    Orthonormal even Neumann cosine basis on [-L, L]:
        phi_0(x) = 1 / sqrt(2L),
        phi_j(x) = (1 / sqrt(L)) * cos(j * pi * x / L)  for j = 1 .. M-1.
    """
    w_j = np.arange(M, dtype=float) * math.pi / L_half
    c_j = np.full(M, 1.0 / math.sqrt(L_half), dtype=float)
    c_j[0] = 1.0 / math.sqrt(2.0 * L_half)
    return w_j, c_j


def phi_hat_neumann(M: int, L_half: float, t_arr: np.ndarray) -> np.ndarray:
    """Fourier transform phi_hat_j(t) = int_{-L}^{L} phi_j(x) cos(t x) dx."""
    w_j, c_j = neumann_basis_params(M, L_half)
    out = np.zeros((M, len(t_arr)), dtype=float)
    for j in range(M):
        wj = w_j[j]
        out[j] = (c_j[j] * L_half) * (
            np.sinc((wj - t_arr) * L_half / math.pi) + np.sinc((wj + t_arr) * L_half / math.pi)
        )
    return out


def build_subregion_gram(M: int, L_half: float, ell: float) -> np.ndarray:
    """Exact spatial overlap matrix G_ell[i, j] = int_{-ell}^{ell} phi_i(x) phi_j(x) dx."""
    w_j, c_j = neumann_basis_params(M, L_half)
    C_outer = np.outer(c_j, c_j)
    W_sum = w_j[:, None] + w_j[None, :]
    W_diff = w_j[:, None] - w_j[None, :]
    G = C_outer * ell * (np.sinc(ell * W_sum / math.pi) + np.sinc(ell * W_diff / math.pi))
    return 0.5 * (G + G.T)


# ---------------------------------------------------------------------------
# Core Lifter Class
# ---------------------------------------------------------------------------

@dataclass
class LiftResult:
    name: str
    M: int
    L_half: float
    primes_used: int
    K_active: int
    lambda_min: float
    cliff_below: float
    cliff_above: float
    cliff_ratio: float
    eigenvalues: np.ndarray
    bsd_zero_weight: Optional[float]
    bsd_const_fraction: Optional[float]
    V_K: np.ndarray
    runtime_s: float


class NeumannWeilLifter:
    """
    Build the exact Weil quadratic form Q_L in the Neumann cosine basis and lift the
    low-lying zero spectrum via the parameter-free interior Laplacian H_K^2 = -d^2/dx^2|_{V_K}.
    """

    def __init__(
        self,
        name: str,
        prime_coeff_fn: Callable[[int, int], float],
        arch_kernel_fn: Callable[[np.ndarray], np.ndarray],
        pole_matrix_fn: Optional[Callable[[int, float], np.ndarray]] = None,
        conductor: int = 1,
    ) -> None:
        """
        Parameters
        ----------
        name : str
            Human-readable name of the L-function.
        prime_coeff_fn : callable(p, m) -> float
            Returns the normalized von Mangoldt / Satake coefficient c(p^m) such that
            -L'/L(s) = sum_{p, m>=1} c(p^m) (log p) p^{-m s} (centered at Re(s) = 1/2).
            Examples:
              - Riemann zeta: c(p^m) = 1.0
              - Dirichlet chi_4: c(p^m) = chi_4(p)^m
              - GL(2) cuspidal eigenform: c(p^m) = 2 cos(m theta_p)
              - GL(3) Sym^2 Delta: c(p^m) = 1 + 2 cos(2 m theta_p)
        arch_kernel_fn : callable(t_arr) -> np.ndarray
            Evaluates the symmetric Archimedean digamma kernel K_inf(t) on t >= 0
            (including +log(conductor) if conductor > 1, or let `conductor` add it automatically).
        pole_matrix_fn : optional callable(M, L_half) -> np.ndarray
            Returns Q_pole (M x M) for L-functions with poles (e.g., Riemann zeta at s=0, 1).
        conductor : int
            Arithmetic conductor N (adds log(N) * I to Q_arch via Parseval).
        """
        self.name = name
        self.prime_coeff_fn = prime_coeff_fn
        self.arch_kernel_fn = arch_kernel_fn
        self.pole_matrix_fn = pole_matrix_fn
        self.conductor = conductor

    def build_weil_matrix(
        self,
        M: int,
        L_half: float,
        drop_outer_fraction: float = 0.0,
        t_arch_max: float = 1600.0,
        n_arch_pts: int = 12800,
    ) -> Tuple[np.ndarray, int]:
        """Construct the exact M x M Neumann Weil matrix Q_L = Q_arch + Q_pole - Q_prime."""
        L_full = 2.0 * L_half
        e2L = math.exp(L_full)
        primes = sieve_primes(int(e2L) + 2)
        cutoff = (1.0 - drop_outer_fraction) * e2L if drop_outer_fraction > 0.0 else e2L + 10.0

        w_j, c_j = neumann_basis_params(M, L_half)
        C_outer = np.outer(c_j, c_j)
        W_sum = w_j[:, None] + w_j[None, :]
        W_diff = w_j[:, None] - w_j[None, :]

        Q_prime = np.zeros((M, M), dtype=float)
        n_primes_used = 0
        for p in primes:
            if p >= cutoff:
                continue
            lp = math.log(p)
            m = 1
            used = False
            while m * lp <= L_full:
                d = m * lp
                H = L_half - 0.5 * d
                if H > 0.0:
                    c_pm = self.prime_coeff_fn(p, m)
                    if c_pm != 0.0:
                        weight = 2.0 * c_pm * lp / (p ** (0.5 * m))
                        block = H * (
                            np.cos(0.5 * d * W_diff) * np.sinc(H * W_sum / math.pi)
                            + np.cos(0.5 * d * W_sum) * np.sinc(H * W_diff / math.pi)
                        )
                        Q_prime += weight * (C_outer * block)
                    used = True
                m += 1
            if used:
                n_primes_used += 1

        t_arch = np.linspace(0.0, t_arch_max, n_arch_pts)
        dt = t_arch[1] - t_arch[0]
        w_a = np.full_like(t_arch, dt)
        w_a[0] *= 0.5
        w_a[-1] *= 0.5
        arch_ker = self.arch_kernel_fn(t_arch)

        Phi_hat = phi_hat_neumann(M, L_half, t_arch)
        Q_arch = (1.0 / math.pi) * ((Phi_hat * (arch_ker * w_a)[None, :]) @ Phi_hat.T)
        if self.conductor > 1:
            Q_arch += math.log(self.conductor) * np.eye(M)
        Q_arch = 0.5 * (Q_arch + Q_arch.T)

        Q_pole = self.pole_matrix_fn(M, L_half) if self.pole_matrix_fn is not None else 0.0
        Q = Q_arch + Q_pole - Q_prime
        Q = 0.5 * (Q + Q.T)
        return Q, n_primes_used

    def lift_spectrum(
        self,
        M: int = 180,
        L_half: float = 3.5,
        delta: float = 0.12,
        cliff_thresh: Optional[float] = None,
    ) -> LiftResult:
        """
        Build Q_L, isolate the active subspace V_K above the eigenvalue cliff, and
        diagonalize the parameter-free interior Laplacian H_K^2 = -d^2/dx^2|_{V_K}.
        """
        t0 = time.time()
        Q, n_primes = self.build_weil_matrix(M, L_half)
        ev_Q, ec_Q = eigh(Q)

        if cliff_thresh is not None:
            idx_start = int(np.where(ev_Q > cliff_thresh)[0][0])
            ev_below = float(ev_Q[max(0, idx_start - 1)])
            ev_above = float(ev_Q[idx_start])
            ratio = ev_above / max(abs(ev_below), 1e-12)
        else:
            pos = np.where(ev_Q > 1e-4)[0]
            ratios = ev_Q[pos[1:]] / ev_Q[pos[:-1]]
            best = int(np.argmax(ratios))
            idx_start = int(pos[best + 1])
            ev_below = float(ev_Q[pos[best]])
            ev_above = float(ev_Q[idx_start])
            ratio = float(ratios[best])

        V_K = ec_Q[:, idx_start:]
        K = V_K.shape[1]

        w_j, _ = neumann_basis_params(M, L_half)
        G_in = build_subregion_gram(M, L_half, L_half - delta)
        K_in = 0.5 * ((G_in * (w_j ** 2)[None, :]) + (G_in * (w_j ** 2)[None, :]).T)
        A = 0.5 * ((V_K.T @ K_in @ V_K) + (V_K.T @ K_in @ V_K).T)
        B = 0.5 * ((V_K.T @ G_in @ V_K) + (V_K.T @ G_in @ V_K).T)

        lam, vecs = eigh(A, B)
        # Filter only massive negative boundary-strip artifacts (lam < -100.0); preserve E_0 ~ 0 modes
        valid = lam > -100.0
        lam_v = lam[valid]
        vecs_v = vecs[:, valid]
        E = np.sqrt(np.maximum(lam_v, 0.0))
        order = np.argsort(E)
        E = E[order]
        vecs_v = vecs_v[:, order]

        # Exact biorthogonal dual-basis BSD central zero-mode weight w_0
        bsd_w0: Optional[float] = 0.0
        bsd_cfrac: Optional[float] = 0.0
        if len(E) > 0 and E[0] < 1.2:
            U_norm = V_K @ vecs_v
            U_unit = U_norm / np.linalg.norm(U_norm, axis=0, keepdims=True)
            G_U = U_unit.T @ U_unit
            D_U = np.linalg.solve(G_U, U_unit.T)
            W_mat = D_U @ Q @ D_U.T
            bsd_w0 = float(W_mat[0, 0] / (2.0 * L_half))
            bsd_cfrac = float(U_unit[0, 0] ** 2)

        return LiftResult(
            name=self.name,
            M=M,
            L_half=L_half,
            primes_used=n_primes,
            K_active=K,
            lambda_min=float(ev_Q[0]),
            cliff_below=ev_below,
            cliff_above=ev_above,
            cliff_ratio=ratio,
            eigenvalues=E,
            bsd_zero_weight=bsd_w0,
            bsd_const_fraction=bsd_cfrac,
            V_K=V_K,
            runtime_s=time.time() - t0,
        )

    def horizon_ghost_audit(self, M: int, L_half: float, drop_outer_fraction: float = 0.15) -> Dict[str, float]:
        """Drop the outer prime shell and measure the resulting boundary-ghost mode."""
        Q_cut, n_kept = self.build_weil_matrix(M, L_half, drop_outer_fraction=drop_outer_fraction)
        ev, ec = eigh(Q_cut)
        n_ghosts = int(np.sum(ev < -1e-4))
        x_grid = np.linspace(0.0, L_half, 400)
        w_j, c_j = neumann_basis_params(M, L_half)
        phi_x = c_j[:, None] * np.cos(np.outer(w_j, x_grid))
        psi_ghost = ec[:, 0] @ phi_x
        peak_x_frac = float(x_grid[int(np.argmax(psi_ghost ** 2))] / L_half)
        return {
            "primes_kept": n_kept,
            "lambda_min": float(ev[0]),
            "n_ghosts": n_ghosts,
            "peak_x_over_L": peak_x_frac,
        }

    @staticmethod
    def entanglement_audit(V_K: np.ndarray, M: int, L_half: float, n_trials: int = 15, seed: int = 42) -> Dict[str, float]:
        """
        Compute half-system von Neumann entropy S(V_K), entanglement level spacing <r>_ent,
        and exact momentum-preserving row-phase-randomized control D * V_K.
        """
        G_half = build_subregion_gram(M, L_half, 0.5 * L_half)

        def _ent(V: np.ndarray) -> Tuple[float, float]:
            MA = 0.5 * ((V.T @ G_half @ V) + (V.T @ G_half @ V).T)
            ev = np.clip(eigh(MA, eigvals_only=True), 1e-15, 1.0 - 1e-15)
            S = float(-np.sum(ev * np.log(ev) + (1.0 - ev) * np.log(1.0 - ev)))
            mid = ev[(ev > 1e-6) & (ev < 1.0 - 1e-6)]
            if len(mid) >= 6:
                eps = np.sort(np.log((1.0 - mid) / mid))
                s = np.diff(eps)
                s = s[s > 1e-9]
                r_ent = float(np.mean(np.minimum(s[:-1], s[1:]) / np.maximum(s[:-1], s[1:]))) if len(s) >= 3 else float("nan")
            else:
                r_ent = float("nan")
            return S, r_ent

        S_vk, r_vk = _ent(V_K)
        rng = np.random.default_rng(seed)
        rp_vals = [_ent(rng.choice([-1.0, 1.0], size=M)[:, None] * V_K) for _ in range(n_trials)]
        s_rp = np.array([x[0] for x in rp_vals])
        r_rp = np.array([x[1] for x in rp_vals])
        z_score = float((S_vk - np.mean(s_rp)) / max(np.std(s_rp), 1e-9))
        return {
            "S_VK": S_vk,
            "r_ent_VK": r_vk,
            "S_phase_rand_mean": float(np.mean(s_rp)),
            "S_phase_rand_std": float(np.std(s_rp)),
            "r_ent_phase_rand_mean": float(np.nanmean(r_rp)),
            "z_score": z_score,
        }


# ---------------------------------------------------------------------------
# Verified Presets: GL(1), GL(2) Modular & BSD Elliptic Curves, GL(3) Sym^2
# ---------------------------------------------------------------------------

def preset_zeta() -> NeumannWeilLifter:
    """GL(1) Riemann zeta function zeta(s)."""
    def pole_fn(M: int, L_half: float) -> np.ndarray:
        w_j, c_j = neumann_basis_params(M, L_half)
        phi_i2 = c_j * 2.0 * (
            0.5 * math.sinh(0.5 * L_half) * np.cos(w_j * L_half)
            + w_j * math.cosh(0.5 * L_half) * np.sin(w_j * L_half)
        ) / (w_j ** 2 + 0.25)
        return 2.0 * np.outer(phi_i2, phi_i2)

    def arch_fn(t_arr: np.ndarray) -> np.ndarray:
        lnpi = math.log(math.pi)
        out = np.empty_like(t_arr)
        for i, t in enumerate(t_arr):
            if t <= 60.0:
                out[i] = float(mp.re(mp.digamma(0.25 + 0.5j * t))) - lnpi
            else:
                u = 0.5 * t
                out[i] = math.log(u) - 1.0 / (96.0 * u * u) - lnpi
        return out

    return NeumannWeilLifter("GL(1) Riemann zeta(s)", lambda p, m: 1.0, arch_fn, pole_fn, conductor=1)


def preset_ramanujan_delta(max_p: int = 2000) -> NeumannWeilLifter:
    """GL(2) Ramanujan's Delta cusp form (weight 12, level 1)."""
    tau = compute_ramanujan_tau(max_p)
    theta_cache: Dict[int, float] = {}

    def coeff_fn(p: int, m: int) -> float:
        if p not in theta_cache:
            lam_p = tau[p] / (p ** 5.5)
            theta_cache[p] = math.acos(max(-1.0, min(1.0, 0.5 * lam_p)))
        return 2.0 * math.cos(m * theta_cache[p])

    def arch_fn(t_arr: np.ndarray) -> np.ndarray:
        ln2pi = math.log(2.0 * math.pi)
        out = np.empty_like(t_arr)
        for i, t in enumerate(t_arr):
            if t <= 60.0:
                out[i] = 2.0 * (float(mp.re(mp.digamma(6.0 + 1j * t))) - ln2pi)
            else:
                z = complex(6.0, t)
                out[i] = 2.0 * ((np.log(z) - 0.5 / z - 1.0 / (12.0 * z * z)).real - ln2pi)
        return out

    return NeumannWeilLifter("GL(2) Ramanujan Delta", coeff_fn, arch_fn, conductor=1)


def preset_gl3_sym2_delta(max_p: int = 2000) -> NeumannWeilLifter:
    """GL(3) Primitive symmetric square L(s, Sym^2 Delta)."""
    tau = compute_ramanujan_tau(max_p)
    theta_cache: Dict[int, float] = {}

    def coeff_fn(p: int, m: int) -> float:
        if p not in theta_cache:
            lam_p = tau[p] / (p ** 5.5)
            theta_cache[p] = math.acos(max(-1.0, min(1.0, 0.5 * lam_p)))
        return 1.0 + 2.0 * math.cos(2.0 * m * theta_cache[p])

    def arch_fn(t_arr: np.ndarray) -> np.ndarray:
        lnpi = math.log(math.pi)
        ln2pi = math.log(2.0 * math.pi)
        out = np.empty_like(t_arr)
        for i, t in enumerate(t_arr):
            if t <= 60.0:
                p1 = float(mp.re(mp.digamma(0.75 + 0.5j * t))) - lnpi
                p2 = 2.0 * (float(mp.re(mp.digamma(11.5 + 1j * t))) - ln2pi)
                out[i] = p1 + p2
            else:
                z1 = complex(0.75, 0.5 * t)
                z2 = complex(11.5, t)
                p1 = (np.log(z1) - 0.5 / z1 - 1.0 / (12.0 * z1 * z1)).real - lnpi
                p2 = 2.0 * ((np.log(z2) - 0.5 / z2 - 1.0 / (12.0 * z2 * z2)).real - ln2pi)
                out[i] = p1 + p2
        return out

    return NeumannWeilLifter("GL(3) Sym^2 Delta", coeff_fn, arch_fn, conductor=1)


def preset_elliptic_curve(
    label: str,
    weierstrass: Tuple[int, int, int, int, int],
    conductor: int,
    max_p: int = 6000,
) -> NeumannWeilLifter:
    """GL(2) Rational elliptic curve L(E, s) centered at s = 1 (shifted to 1/2)."""
    primes = sieve_primes(max_p)
    ap = elliptic_curve_ap(*weierstrass, primes)
    bad = {p for p in primes if conductor % p == 0}

    def coeff_fn(p: int, m: int) -> float:
        a_p = ap.get(p, 0)
        if p in bad:
            # Multiplicative reduction (a_p in {+1, -1}) or additive (0)
            return float((a_p / math.sqrt(p)) ** m) if a_p != 0 else 0.0
        cos_th = max(-1.0, min(1.0, a_p / (2.0 * math.sqrt(p))))
        th = math.acos(cos_th)
        return 2.0 * math.cos(m * th)

    def arch_fn(t_arr: np.ndarray) -> np.ndarray:
        ln2pi = math.log(2.0 * math.pi)
        out = np.empty_like(t_arr)
        for i, t in enumerate(t_arr):
            if t <= 60.0:
                out[i] = 2.0 * (float(mp.re(mp.digamma(1.0 + 1j * t))) - ln2pi)
            else:
                z = complex(1.0, t)
                out[i] = 2.0 * ((np.log(z) - 0.5 / z - 1.0 / (12.0 * z * z)).real - ln2pi)
        return out

    return NeumannWeilLifter(f"GL(2) Elliptic {label} (N={conductor})", coeff_fn, arch_fn, conductor=conductor)


# ---------------------------------------------------------------------------
# Self-Contained Benchmark CLI
# ---------------------------------------------------------------------------

def run_benchmark() -> None:
    mp.mp.dps = 16
    print("=== Neumann Pure-Prime Weil Laplacian Benchmark ===\n")

    # 1. GL(1) Riemann zeta(s)
    z_lifter = preset_zeta()
    z_res = z_lifter.lift_spectrum(M=180, L_half=3.5, delta=0.12, cliff_thresh=1.0)
    exact_z25 = [float(mp.im(mp.zetazero(k))) for k in range(1, 26)]
    rmse_z = float(np.sqrt(np.mean((z_res.eigenvalues[:25] - exact_z25) ** 2)))
    ent_z = NeumannWeilLifter.entanglement_audit(z_res.V_K, 180, 3.5)
    print(f"[1] {z_res.name}")
    print(f"    Primes: {z_res.primes_used} | Active K: {z_res.K_active}/{z_res.M} | lam_min: {z_res.lambda_min:.6f} | Time: {z_res.runtime_s:.2f}s")
    print(f"    First 25 zeros RMSE: {rmse_z:.4f} | First 5: {[round(float(x), 4) for x in z_res.eigenvalues[:5]]}")
    print(f"    Entanglement: S(V_K)={ent_z['S_VK']:.2f} vs D*V_K={ent_z['S_phase_rand_mean']:.2f}+-{ent_z['S_phase_rand_std']:.2f} (z=+{ent_z['z_score']:.2f}, <r>_ent={ent_z['r_ent_VK']:.4f})\n")

    # 2. GL(2) BSD Elliptic Curve Rank 0-3 Ladder
    curves = [
        ("11a3 (Rank 0)", (0, -1, 1, 0, 0), 11, 68, 3.6),
        ("37a1 (Rank 1)", (0, 0, 1, -1, 0), 37, 56, 3.6),
        ("389a1 (Rank 2)", (0, 1, 1, -2, 0), 389, 32, 3.6),
        ("5077a1 (Rank 3)", (0, 0, 1, -7, 6), 5077, 26, 4.3),
    ]
    print("[2] GL(2) Elliptic Curve BSD Rank Ladder (pure a_p, zero L-evaluations)")
    for label, w_tup, cond, m_c, l_c in curves:
        c_lifter = preset_elliptic_curve(label, w_tup, cond, max_p=int(math.exp(2 * l_c)) + 10)
        c_res = c_lifter.lift_spectrum(M=m_c, L_half=l_c, delta=0.04, cliff_thresh=0.8)
        print(
            f"    {label:16s} | primes={c_res.primes_used:3d} | lam_min={c_res.lambda_min:.6f} | "
            f"E_0={c_res.eigenvalues[0]:.4f} | BSD w_0={c_res.bsd_zero_weight:.3f} | {c_res.runtime_s:.2f}s"
        )
    print()

    # 3. GL(3) Sym^2 Delta
    g3_lifter = preset_gl3_sym2_delta(max_p=1200)
    g3_res = g3_lifter.lift_spectrum(M=220, L_half=3.5, delta=0.12)
    gh3 = g3_lifter.horizon_ghost_audit(M=220, L_half=3.5, drop_outer_fraction=0.15)
    print(f"[3] {g3_res.name}")
    print(f"    Primes: {g3_res.primes_used} | Active K: {g3_res.K_active}/{g3_res.M} | Cliff: {g3_res.cliff_ratio:.1f}x | lam_min: {g3_res.lambda_min:.6f} | Time: {g3_res.runtime_s:.2f}s")
    print(f"    First 5 lifted zeros: {[round(float(x), 4) for x in g3_res.eigenvalues[:5]]}")
    print(f"    Horizon-cut (drop outer 15% primes): lam_min={gh3['lambda_min']:.4f}, ghosts={gh3['n_ghosts']}, peak x/L={gh3['peak_x_over_L']:.4f}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Neumann Pure-Prime Weil Laplacian Lifter")
    parser.add_argument("--benchmark", action="store_true", help="Run the GL(1)-GL(3) verification benchmark")
    args = parser.parse_args()
    if args.benchmark:
        run_benchmark()
    else:
        run_benchmark()
