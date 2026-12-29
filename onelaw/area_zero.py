"""Is <v3'>/2 + kappa <x v2' v3'> + <v2 v3'> + <v2 v3>/2 = 0?  (x = paper variable, pi = Gamma(1+b, rate b).)
Two grids and Richardson; the terms are printed beside the sum."""
import math

import numpy as np
from scipy.linalg import solve_banded


def pieces(beta, n, lo, hi):
    b, kap = beta / 2, 2.0 / beta
    h = (hi - lo) / n
    x = lo + h * (np.arange(n) + 0.5)          # x = ln(y), paper variable = kappa*y
    y = np.exp(x)
    norm = math.lgamma(1 + b)
    p = np.exp((1 + b) * x - y - norm)
    faces = lo + h * np.arange(1, n)
    yf = np.exp(faces)
    pf = np.exp((1 + b) * faces - yf - norm)

    def solve(k):
        ab = np.zeros((3, n))
        ab[0, 1:] = -kap * pf / h ** 2
        ab[2, :-1] = -kap * pf / h ** 2
        ab[1] = p * (k + kap * y)
        ab[1, :-1] += kap * pf / h ** 2
        ab[1, 1:] += kap * pf / h ** 2
        return solve_banded((1, 1), ab, p)

    v2, v3 = solve(2), solve(3)
    d2, d3 = np.diff(v2) / h, np.diff(v3) / h              # d/dx at faces = paper x d/dx
    m2 = (v2[1:] + v2[:-1]) / 2
    face = lambda f: float(np.sum(f * pf) * h)
    # paper x = kappa y: v' d(paperx) = (dv/dlny) / (kappa y)
    t1 = face(d3 / (kap * yf)) / 2
    t2 = kap * face(d2 * d3 / (kap * yf))
    t3 = face(m2 * d3 / (kap * yf))
    t4 = float(np.sum(v2 * v3 * p) * h) / 2
    return np.array([t1, t2, t3, t4])


for beta in (0.3, 1.0, 2.0, 4.0, 8.0):
    lo, hi = -min(80.0, 250 / (1 + beta / 2)), 4.0
    a = pieces(beta, 200000, lo, hi)
    c = pieces(beta, 400000, lo, hi)
    r = c + (c - a) / 3
    print("beta %-4g terms %s  sum %+.3e  (coarse %+.1e fine %+.1e)" % (beta, np.round(r, 8), r.sum(), a.sum(), c.sum()))
