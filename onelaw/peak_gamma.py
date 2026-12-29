"""Gamma averages of the limit curve g: G_n(lam) = int g(tau) lam^(n+1) tau^n exp(-lam tau) / n! dtau, circular ensembles.
Each G_n is an average of g with a positive weight, so G_n(lam) > (long time average) shows that g has a peak above it.
The averages are (-1)^n lam^(n+1) F^(n)(lam) / n! with F = sum_m b_m, and the derivatives of b follow from the equations."""
from math import factorial

import numpy as np

from scaling_ode import bands, solve


def states(lams, kap, mu0=2e-3, M=6000, per_decade=500):
    def forcing():
        f = np.zeros(M)
        f[0] = kap
        return f

    w = solve(*bands(M, mu0, kap, "w"), 0.0, 1.0, forcing())
    a = solve(*bands(M, mu0, kap, "a"), 0.0, 1.0, np.concatenate([[1.0], w[:-1]]))
    b = solve(*bands(M, mu0, kap, "b"), 0.0, 1.0, a)
    mu, out = mu0, {}
    for lam in sorted(lams):
        n = int(np.ceil(np.log10(lam / mu) * per_decade))
        h = np.log(lam / mu) / n
        old = None
        for _ in range(n):
            mu_new = mu * np.exp(h)
            c0 = 1.0 if old is None else 1.5
            rw, ra, rb = (w, a, b) if old is None else (2 * w - 0.5 * old[0], 2 * a - 0.5 * old[1], 2 * b - 0.5 * old[2])
            wn = solve(*bands(M, mu_new, kap, "w"), c0, h, rw + h * forcing())
            an = solve(*bands(M, mu_new, kap, "a"), c0, h, ra + h * np.concatenate([[1.0], wn[:-1]]))
            bn = solve(*bands(M, mu_new, kap, "b"), c0, h, rb + h * an)
            old = (w, a, b)
            w, a, b, mu = wn, an, bn, mu_new
        out[lam] = (w, a, b)
    return out


def apply(mu, kap, which, f):
    up, diag, low = bands(len(f), mu, kap, which)
    y = diag * f
    y[:-1] += up[:-1] * f[1:]
    y[1:] += low[1:] * f[:-1]
    return y


def averages(lam, kap, w, a, b, nmax):
    M = len(w)
    m = np.arange(M, dtype=float)
    A1 = {"w": -(m + 1), "a": -(m + 1), "b": -(m + 1)}
    f0 = np.zeros(M)
    f0[0] = kap
    d = {"w": [w], "a": [a], "b": [b]}
    for k in range(nmax):
        for key in ("w", "a", "b"):
            y = d[key][k]
            if key == "w":
                src = f0 if k == 0 else 0.0
            elif key == "a":
                src = np.concatenate([[1.0 if k == 0 else 0.0], d["w"][k][:-1]])
            else:
                src = d["a"][k]
            prev = k * A1[key] * d[key][k - 1] if k else 0.0
            d[key].append((apply(lam, kap, key, y) + src - k * y + prev) / lam)
    return [(-1) ** n * lam ** (n + 1) * d["b"][n].sum() / factorial(n) for n in range(nmax + 1)]


if __name__ == "__main__":
    lams = [0.5, 1, 2, 3, 4, 6, 8]
    for beta, plateau in ((2, 0.376), (4, 0.429), (1, 0.303)):
        kap = 2.0 / beta
        st = states(lams, kap)
        print("beta", beta, "long time average", plateau)
        for lam in lams:
            g = averages(lam, kap, *st[lam], nmax=8)
            print("   lam %4.1f  " % lam + " ".join("%.4f" % v for v in g), flush=True)
