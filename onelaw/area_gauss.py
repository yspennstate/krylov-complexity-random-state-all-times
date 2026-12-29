"""The area test for the Gaussian ensembles.  gbar_H(lambda) = c + A lambda + o(lambda) with c = (3/4) c1,
A = (64 / (15 pi)) A1, c1 = 2 <v_2>, A1 = 2 [ <M chi> + <v_2 (M - 1/2) v_3> ], v_k = (k + x - L)^{-1} 1,
chi = (1 - L)^{-1} v_3.  Since g_H(t) <= 2 t, a margin A + c^2/4 > 0 forces g_H above c."""
import math

import numpy as np
from scipy.linalg import solve_banded


def c_and_area(beta, n=400000, lo=None, hi=3.8):
    b, kap = beta / 2, 2.0 / beta
    lo = -min(90.0, 300 / (1 + b)) if lo is None else lo
    h = (hi - lo) / n
    x = lo + h * (np.arange(n) + 0.5)
    y = np.exp(x)                                   # x of the paper = kappa * y
    norm = math.lgamma(1 + b)
    p = np.exp((1 + b) * x - y - norm)
    faces = lo + h * np.arange(1, n)
    pf = np.exp((1 + b) * faces - np.exp(faces) - norm)

    def solve(k, potential, rhs):
        ab = np.zeros((3, n))
        ab[0, 1:] = -kap * pf / h ** 2
        ab[2, :-1] = -kap * pf / h ** 2
        ab[1] = p * (k + potential)
        ab[1, :-1] += kap * pf / h ** 2
        ab[1, 1:] += kap * pf / h ** 2
        return solve_banded((1, 1), ab, p * rhs)

    one = np.ones(n)
    v2 = solve(2, kap * y, one)
    v3 = solve(3, kap * y, one)
    chi = solve(1, 0.0, v3)
    mean = lambda f: float(np.sum(f * p) * h)
    d2, d3 = np.diff(v2) / h, np.diff(v3) / h
    mid = (v2[1:] + v2[:-1]) / 2
    weight = pf * np.exp(-faces) * h
    form = -float(np.sum(d2 * d3 * weight)) - b * float(np.sum(mid * d3 * weight))      # <v_2 M v_3>
    below = math.exp(b * lo - norm) / b
    source = mean((b * b * np.exp(-x) - b) * chi) + b * b * chi[0] * below            # <M chi>
    c1 = 2 * mean(v2)
    a1 = 2 * (source + form - mean(v2 * v3) / 2)
    return 0.75 * c1, 64 / (15 * math.pi) * a1


if __name__ == "__main__":
    print("beta        c_H          A_H       A_H + c_H^2/4")
    for beta in (0.3, 0.5, 1, 2, 4, 8, 50, 400):
        c, area = c_and_area(beta)
        print("%-5g %.6f  %+.6f  %+.6f" % (beta, c, area, area + c * c / 4))
    lo, hi = 0.1, 8.0
    for _ in range(30):
        mid = (lo + hi) / 2
        c, area = c_and_area(mid, n=200000)
        lo, hi = (lo, mid) if area + c * c / 4 > 0 else (mid, hi)
    print("sign change near beta = %.4f" % hi)
