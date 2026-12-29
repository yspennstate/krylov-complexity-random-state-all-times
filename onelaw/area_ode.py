"""The same c and A from three boundary value problems, with no Laguerre modes.

pi = law Gamma(1 + b), b = beta/2.  L1 f = kappa y^2 f'' + ((1+2 kappa) y - kappa y^2) f',  L0 f = y f'' + (1-y) f'.
v_k = (k - L1 + kappa y)^{-1} 1,   u = (1 - L1)^{-1} v_2,
c = <v_1>,   A = <(b^2/y - b) u> + <v_1 (L0 - 1) v_2>,   <.> the average under pi.
In x = log y, L1 = (kappa / p) d/dx p d/dx with p = exp((1+b) x - e^x)."""
import math

import numpy as np
from scipy.linalg import solve_banded


def c_and_area(beta, n=400000, lo=-60.0, hi=3.8):
    b, kap = beta / 2, 2.0 / beta
    h = (hi - lo) / n
    x = lo + h * (np.arange(n) + 0.5)
    y = np.exp(x)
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
    v1 = solve(1, kap * y, one)
    v2 = solve(2, kap * y, one)
    u = solve(1, 0.0, v2)
    mean = lambda f: float(np.sum(f * p) * h)
    d1, d2 = np.diff(v1) / h, np.diff(v2) / h
    mid = (v1[1:] + v1[:-1]) / 2
    weight = pf * np.exp(-faces) * h
    form = -float(np.sum(d1 * d2 * weight)) - b * float(np.sum(mid * d2 * weight))     # <v1 L0 v2>
    below = math.exp(b * lo - norm) / b                                                # int_{-inf}^{lo} e^{-x} p
    source = mean((b * b * np.exp(-x) - b) * u) + b * b * u[0] * below
    return mean(v1), source + form - mean(v1 * v2), mean(one)


if __name__ == "__main__":
    from area import terms
    for beta in (0.5, 1.0, 2.0, 4.0, 8.0):
        c, area, mass = c_and_area(beta)
        cm, am = terms(beta, 200000, 2)
        print("beta %g  mass %.10f  c %.9f (modes %.9f)  A %+.9f (modes %+.9f)" % (beta, mass, c, cm, area, am))
