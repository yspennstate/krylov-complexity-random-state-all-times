"""Krylov position of a random state under a Gaussian beta ensemble at all times: prediction against exact
diagonalisation of the Dumitriu-Edelman chain (spectrum -> semicircle on [-2,2]). Nothing is fitted.

Prediction, with 2 eta = lam0/N the rate of the exponential time:
  2 eta int e^{-2 eta t} E K(t)/N dt = int rho(E) (1 - E^2/4) (1 - E(1-Y)^2) dE,   rate of Y: lam0 sqrt(4-E^2),
  E (1-Y)^j = sum_m a_m(mu),   mu a' = (mu/2)(w_m + w_{m+1}) - (j + mu(m+1/2)) a + kap L a,
  w the same moments of |reflection|^2 as for the circle."""
import sys
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal

from scaling_ode import bands, solve

rng = np.random.default_rng(23)


def moments(lams, kap, j, mu0=1e-3, M=30000, per_decade=400):
    def source(mu, w):                              # (mu/2)(w_m + w_{m+1}), w[0] = w_1
        full = np.concatenate([[1.0], w])
        return 0.5 * mu * (full[:M] + full[1:M + 1])

    def a_bands(mu):
        m = np.arange(M, dtype=float)
        diag = -j - mu * (m + 0.5) - kap * (m * m + (m + 1) ** 2)
        return kap * (m + 1) ** 2, diag, kap * m * m

    def forcing(mu):
        f = np.zeros(M)
        f[0] = kap
        return f

    mu = mu0
    w = solve(*bands(M, mu0, kap, "w"), 0.0, 1.0, forcing(mu0))
    a = solve(*a_bands(mu0), 0.0, 1.0, source(mu0, w))
    out = {}
    for lam in sorted(lams):
        n = max(1, int(np.ceil(np.log10(lam / mu) * per_decade)))
        h = np.log(lam / mu) / n
        old = None
        for _ in range(n):
            mu_new = mu * np.exp(h)
            c0 = 1.0 if old is None else 1.5
            rw = w if old is None else 2 * w - 0.5 * old[0]
            ra = a if old is None else 2 * a - 0.5 * old[1]
            wn = solve(*bands(M, mu_new, kap, "w"), c0, h, rw + h * forcing(mu_new))
            an = solve(*a_bands(mu_new), c0, h, ra + h * source(mu_new, wn))
            old = (w, a)
            w, a, mu = wn, an, mu_new
        out[lam] = a.sum()
    return out


def montecarlo(lam0s, beta, N, S):
    n = np.arange(N, dtype=float)
    res = np.zeros((len(lam0s), S))
    for s in range(S):
        d = rng.standard_normal(N) * np.sqrt(2.0 / (beta * N))
        off = np.sqrt(rng.chisquare(beta * (N - 1 - np.arange(N - 1))) / (beta * N))
        ev, V = eigh_tridiagonal(d, off)
        q0 = V[0]
        M = (V.T * n) @ V * np.outer(q0, q0) / N
        gap2 = (ev[:, None] - ev[None, :]) ** 2
        for i, lam0 in enumerate(lam0s):
            r2 = (lam0 / N) ** 2
            res[i, s] = np.sum(M * (r2 / (r2 + gap2)))
    return res.mean(axis=1), res.std(axis=1) / np.sqrt(S)


if __name__ == "__main__":
    start = time.time()
    lam0s = [1.0, 2.0, 4.0, 8.0]
    nodes = 15
    theta = np.arange(1, nodes + 1) * np.pi / (nodes + 1)
    wt = 2.0 / (nodes + 1) * np.sin(theta) ** 2          # rho(E) dE at E = 2 cos theta
    lam_of = {lam0: np.round(lam0 * 2 * np.sin(theta), 9) for lam0 in lam0s}
    allL = sorted({float(v) for arr in lam_of.values() for v in arr})
    for beta in (2, 1, 4):
        kap = 2.0 / beta
        a0 = moments(allL, kap, 0)
        a2 = moments(allL, kap, 2)
        pred = [float(np.sum(wt * np.sin(theta) ** 2 * (1 - np.array([a2[float(v)] for v in lam_of[l]]))))
                for l in lam0s]
        print("beta", beta, " weights sum to one:", " ".join("%.5f" % a0[v] for v in allL[::8]))
        print("  lam0        ", "  ".join("%8g" % l for l in lam0s))
        print("  prediction  ", "  ".join("%.6f" % p for p in pred), " (%.0f s)" % (time.time() - start), flush=True)
        for N, S in ((100, 1500), (400, 120)):
            mean, se = montecarlo(lam0s, beta, N, S)
            print("  N=%-4d exact" % N, "  ".join("%.6f" % m for m in mean), "\n         se   ",
                  "  ".join("%.6f" % v for v in se), " (%.0f s)" % (time.time() - start), flush=True)
