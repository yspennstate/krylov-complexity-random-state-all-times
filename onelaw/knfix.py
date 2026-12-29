"""K/N, and the coordinate F at the middle of the band, for a frozen and for a redrawn spectrum (beta=2)."""
import numpy as np
from scipy.linalg import eigh_tridiagonal

import test

x = np.linspace(-2, 2, 40001)
cdf = 0.5 + x * np.sqrt(4 - x * x) / (4 * np.pi) + np.arcsin(x / 2) / np.pi


def run(N, R, frozen, seed=5):
    rng = np.random.default_rng(seed)
    quant = np.interp(test.grid(N), cdf, x)
    n = np.arange(N) / N
    mid = slice(int(0.45 * N), int(0.55 * N))          # ranks with E near 0
    F = np.zeros(N)
    K = np.empty(R)
    for i in range(R):
        if frozen:
            a, b = test.chain(quant, test.weights(N, 2, rng))
        else:
            a, b = test.sample("gaussian", N, 2, rng)
        S2 = eigh_tridiagonal(a, b)[1] ** 2
        K[i] = n @ (S2 @ S2[0])
        F += S2[:, mid].mean(axis=1)
    F = np.cumsum(F / R)
    at = [F[int(t * N) - 1] for t in (0.25, 0.5, 0.75, 0.9)]
    return K.mean(), K.std() / np.sqrt(R), at


print("theory: K/N -> 0.4034; F at E=0, x = .25 .5 .75 .9:", [round(1 - np.sqrt(1 - t), 3) for t in (0.25, 0.5, 0.75, 0.9)])
for N, R in ((100, 600), (200, 400), (400, 200), (800, 60)):
    for frozen in (True, False):
        k, se, at = run(N, R, frozen)
        print(f"N={N} {'frozen ' if frozen else 'redrawn'}  K/N = {k:.4f} ({se:.4f})  F = {[round(float(v), 3) for v in at]}",
              flush=True)
