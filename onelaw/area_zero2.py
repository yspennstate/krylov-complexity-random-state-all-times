"""Pieces of the reduced identity: <v_k/x> and 3<v2 v3/x> + (b-1)/6 - 1/8 - (b/2)<v2>."""
import math

import numpy as np
from scipy.linalg import solve_banded

for beta in (1.0, 2.0, 4.0):
    b, kap = beta / 2, 2.0 / beta
    n, lo, hi = 400000, -60.0, 4.0
    h = (hi - lo) / n
    x = lo + h * (np.arange(n) + 0.5)
    y = np.exp(x)
    norm = math.lgamma(1 + b)
    p = np.exp((1 + b) * x - y - norm)
    faces = lo + h * np.arange(1, n)
    pf = np.exp((1 + b) * faces - np.exp(faces) - norm)

    def solve(k):
        ab = np.zeros((3, n))
        ab[0, 1:] = -kap * pf / h ** 2
        ab[2, :-1] = -kap * pf / h ** 2
        ab[1] = p * (k + kap * y)
        ab[1, :-1] += kap * pf / h ** 2
        ab[1, 1:] += kap * pf / h ** 2
        return solve_banded((1, 1), ab, p)

    v2, v3 = solve(2), solve(3)
    w = p / (kap * y) * h                                  # pi(dx) / x
    tail = math.exp(b * lo - norm) / b / kap               # part of int pi/x below the grid
    over = lambda f: float(np.sum(f * w)) + f[0] * tail
    mean = lambda f: float(np.sum(f * p) * h)
    m2, m3, both = over(v2), over(v3), over(v2 * v3)
    print("beta %g  <v2/x> %.9f  <v3/x> %.9f  <v2v3/x> %.9f  <v2> %.9f  <v2v3>-(<v2>-<v3>) %.1e  relation %+.3e" % (
        beta, m2, m3, both, mean(v2), mean(v2 * v3) - mean(v2) + mean(v3), 3 * both + (b - 1) / 6 - 1 / 8 - b / 2 * mean(v2)))
