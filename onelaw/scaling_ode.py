"""Solve the self-similar hierarchy for real lambda and compare int exp(-lambda tau) g(tau) dtau with the finite N
ensemble (dense GGT matrices are replaced by the O(N) sweep of peak.py)."""
import sys
import time

import numpy as np
from scipy.linalg import solve_banded

from peak import coefficients, step, rng


def bands(M, mu, kap, which):
    """Matrix A of the right side A f + source, as (upper, diagonal, lower)."""
    m = np.arange(M, dtype=float)
    if which == "w":                               # unknowns w_1..w_M
        m = m + 1
        diag = -mu * m - 2 * kap * m * m
        up = kap * m * m
        low = kap * m * m
    else:                                          # unknowns a_0..a_{M-1}
        shift = 1.0 if which == "a" else 2.0
        diag = -shift - mu * (m + 1) - kap * (m * m + (m + 1) ** 2)
        up = kap * (m + 1) ** 2
        low = kap * m * m
    return up, diag, low


def solve(up, diag, low, c, d, rhs):
    """(c - d A) x = rhs."""
    M = len(diag)
    ab = np.zeros((3, M))
    ab[0, 1:] = -d * up[:-1]
    ab[1] = c - d * diag
    ab[2, :-1] = -d * low[1:]
    return solve_banded((1, 1), ab, rhs, overwrite_ab=True, check_finite=False)


def laplace(lams, kap, mu0=1e-3, M=40000, per_decade=600):
    """sum_m b_m(mu) at the requested mu, and the check mu sum a_m = 1."""
    zero = np.zeros(M)

    def forcing(mu):
        f = zero.copy()
        f[0] = kap                                  # w_0 = 1 enters the equation for w_1
        return f

    w = solve(*bands(M, mu0, kap, "w"), 0.0, 1.0, forcing(mu0))
    full = np.concatenate([[1.0], w[:-1]])
    a = solve(*bands(M, mu0, kap, "a"), 0.0, 1.0, full)
    b = solve(*bands(M, mu0, kap, "b"), 0.0, 1.0, a)
    out = {}
    mu = mu0
    old = None
    for lam in sorted(lams):
        n = int(np.ceil(np.log10(lam / mu) * per_decade))
        h = np.log(lam / mu) / n
        old = None                                  # BDF2 restarts when the step changes
        for _ in range(n):
            mu_new = mu * np.exp(h)
            if old is None:                         # one backward Euler step
                c0, rw, ra, rb = 1.0, w, a, b
                d = h
            else:
                c0, d = 1.5, h
                rw, ra, rb = 2 * w - 0.5 * old[0], 2 * a - 0.5 * old[1], 2 * b - 0.5 * old[2]
            wn = solve(*bands(M, mu_new, kap, "w"), c0, d, rw + d * forcing(mu_new))
            full = np.concatenate([[1.0], wn[:-1]])
            an = solve(*bands(M, mu_new, kap, "a"), c0, d, ra + d * full)
            bn = solve(*bands(M, mu_new, kap, "b"), c0, d, rb + d * an)
            old = (w, a, b)
            w, a, b, mu = wn, an, bn, mu_new
        out[lam] = (b.sum(), lam * a.sum())
    return out


def montecarlo(lams, beta, N, S, tmax):
    al, rho, last = coefficients(N, beta, S)
    psi = np.zeros((N, S), dtype=complex)
    psi[0] = 1
    pos = np.arange(N) / N
    g = np.zeros((tmax + 1, S))
    for t in range(1, tmax + 1):
        step(psi, al, rho, last)
        g[t] = pos @ (np.abs(psi) ** 2)
    tau = np.arange(tmax + 1) / N
    tail = g[tmax // 2:].mean(axis=0)
    out = {}
    for lam in lams:
        wt = np.exp(-lam * tau) / N
        wt[-1] *= 0.5
        val = wt @ g + tail * np.exp(-lam * tau[-1]) / lam
        out[lam] = (val.mean(), val.std() / np.sqrt(S))
    return out


if __name__ == "__main__":
    start = time.time()
    lams = [0.25, 1.0, 4.0, 16.0]
    for beta in (2, 1, 4):
        kap = 2.0 / beta
        print("beta", beta)
        for mu0, M, pd in ((2e-3, 20000, 300), (1e-3, 60000, 600)):
            res = laplace(lams, kap, mu0, M, pd)
            print("  hierarchy mu0=%g M=%d:" % (mu0, M),
                  "  ".join("g^(%g)=%.6f [%.5f]" % (l, *res[l]) for l in lams), " (%.0f s)" % (time.time() - start),
                  flush=True)
        for N, S in ((100, 4000), (400, 1000)):
            mc = montecarlo(lams, beta, N, S, int(10 * N))
            print("  N=%-4d MC       :" % N, "  ".join("g^(%g)=%.6f(%.6f)" % (l, *mc[l]) for l in lams),
                  " (%.0f s)" % (time.time() - start), flush=True)
