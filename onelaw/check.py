"""Is chain() right, and is it the fluctuation of the spectrum that separates random matrices from a fixed spectrum?"""
import numpy as np
from scipy.linalg import eigh_tridiagonal

import test

N = 300
rng = np.random.default_rng(1)
E = 2 * test.grid(N) - 1
w = test.weights(N, 2, rng)
a, b = test.chain(E, w)
vals, S = eigh_tridiagonal(a, b)
print("chain(): eigenvalue error", np.abs(vals - E).max(), " weight error", np.abs(S[0] ** 2 - w).max())


def gue_spectrum(rng):
    a, b = test.sample("gaussian", N, 2, rng)
    return eigh_tridiagonal(a, b, eigvals_only=True)


x = np.linspace(-2, 2, 40001)
quant = np.interp(test.grid(N), 0.5 + x * np.sqrt(4 - x * x) / (4 * np.pi) + np.arcsin(x / 2) / np.pi, x)


def statistic(spectrum, R=250, seed=11):
    """spectrum(rng) -> eigenvalues; F is averaged over neighbouring ranks."""
    rng = np.random.default_rng(seed)
    F = np.zeros((N, N))
    for _ in range(R):
        a, b = test.chain(spectrum(rng), test.weights(N, 2, rng))
        F += eigh_tridiagonal(a, b)[1] ** 2
    F /= R
    mid = np.cumsum(F, axis=0) - F / 2
    out = []
    for _ in range(R):
        a, b = test.chain(spectrum(rng), test.weights(N, 2, rng))
        S2 = eigh_tridiagonal(a, b)[1] ** 2
        out.append(np.sum(S2[0] * np.sum(mid * S2, axis=0)))
    return np.mean(out), np.std(out) / np.sqrt(R)


one = gue_spectrum(np.random.default_rng(3))
for name, f in (("semicircle quantiles (fixed)", lambda r: quant), ("one GUE spectrum (fixed)", lambda r: one),
                ("fresh GUE spectrum each time", gue_spectrum)):
    m, se = statistic(f)
    print(f"{name:32s} m = {m:.4f} ({se:.4f})   c_2 = 0.3762", flush=True)
