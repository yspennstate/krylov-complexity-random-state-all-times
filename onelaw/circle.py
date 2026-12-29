"""Equally spaced eigenphases with random weights against the circular ensemble (exact formula).

Here F = n/N exactly, by rotation invariance, so the statistic is the plain E K/(N-1).
"""
import sys

import numpy as np
from scipy.linalg import hessenberg

sys.path.insert(0, "../code")
from krylov_lib import c_value, circular_profile  # noqa: E402


def one(z, w):
    """K/(N-1) for diag(z) started at sqrt(w)."""
    N = len(z)
    v = np.sqrt(w)
    v[0] -= 1.0
    R = np.eye(N) - 2.0 / (v @ v) * np.outer(v, v)
    Q = hessenberg((R * z) @ R, calc_q=True, check_finite=False)[1]
    A = Q.conj().T @ R                       # A[n, j] = <K_n, e_j>
    P = (np.abs(A) ** 2) @ w
    return float(np.arange(N) @ P / (N - 1)), P


def frozen(N, beta, R, rng):
    z = np.exp(2j * np.pi * np.arange(N) / N)
    out = []
    for _ in range(R):
        g = rng.gamma(beta / 2, size=N)
        k, P = one(z, g / g.sum())
        assert abs(P.sum() - 1 / 1) < 2 and abs(k) <= 1
        out.append(k)
    return np.mean(out), np.std(out) / np.sqrt(R)


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    for beta in (1, 2):
        print(f"beta={beta}  limit c = {c_value(beta):.5f}", flush=True)
        for N, R in ((2, 40000), (3, 40000), (25, 4000), (50, 2000), (100, 1200), (200, 600), (400, 200), (800, 40)):
            m, se = frozen(N, beta, R, rng)
            P = circular_profile(N, beta, 40000, np.random.default_rng(9))[0]
            exact = float(np.arange(N) @ P / (N - 1))
            print(f"  N={N:4d}  equally spaced {m:.4f} ({se:.4f})   circular ensemble {exact:.4f}", flush=True)
