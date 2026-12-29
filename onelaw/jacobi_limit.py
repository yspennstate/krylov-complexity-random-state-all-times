"""Limit of E K/N for beta-Jacobi, int rho(E) E int F_E^{-1}(1 - e^{-u}) mu_beta(du) dE, with a large Monte Carlo.
The mean of mu_beta is estimated once per beta. A = B = 0 must give c_beta (0.3031, 0.3762)."""
import numpy as np

rng = np.random.default_rng(2024)
du = 0.006
U = np.arange(du / 2, 16, du)


def mean_measure(beta, paths=12000, chunk=600):
    total = np.zeros_like(U)
    for _ in range(paths // chunk):
        W = rng.standard_normal((chunk, len(U)))
        W *= np.sqrt(du)
        np.cumsum(W, axis=1, out=W)
        W *= 2 / np.sqrt(beta)
        W -= (2 / beta + 1) * U
        np.exp(W, out=W)
        W /= W.sum(1, keepdims=True)
        total += W.sum(0)
    return total / paths


def limit(meas, A, B, ny=2000):
    h0 = 2 + A + B
    t = (np.arange(ny) + 0.5) * np.pi / ny
    S = np.sin(t)
    Q = (B - A) ** 2 + (A + B) ** 2 - 2 * (B - A) * (A + B) * np.cos(t)
    R0 = h0 ** 2 * S ** 2 - Q
    ok = R0 > 0
    S, Q, R0 = S[ok], Q[ok], R0[ok]
    rho = np.sqrt(R0) / (2 * np.pi * S)
    y = np.array([np.dot(meas, (h0 - np.sqrt(np.exp(-2 * U) * r + q) / s) / 2) for s, q, r in zip(S, Q, R0)])
    return np.dot(rho, y) / rho.sum()


for beta in (1, 2):
    m = mean_measure(beta)
    for A, B in ((0.0, 0.0), (0.0, 1.0), (1.0, 0.5), (3.0, 3.0)):
        print(f"beta={beta} A={A} B={B}: {limit(m, A, B):.4f}", flush=True)
