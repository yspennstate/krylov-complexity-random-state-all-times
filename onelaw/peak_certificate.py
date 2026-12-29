"""Certificate for a peak of the limit curve g. With L(r) = E_{Exp(r)} g, a combination sum c_i L(r_i) with sum c_i = 1
and kernel k(tau) = sum c_i r_i exp(-r_i tau) >= 0 is an average of g with a probability density. If it exceeds the long
time average, g has a peak. The c_i are chosen by a linear programme; the rates are integers, so k >= 0 is a statement
about a polynomial in x = exp(-tau) on [0, 1], which is checked in exact rationals by Bernstein subdivision."""
from fractions import Fraction
from math import comb

import numpy as np
from scipy.optimize import linprog

from peak_bernstein import nonnegative
from peak_gamma import states

RATES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
PLATEAU = {1: 0.303, 2: 0.376, 4: 0.429}


def values(beta, **kw):
    st = states(RATES, 2.0 / beta, **kw)
    return np.array([r * st[r][2].sum() for r in RATES])


def best(L, bound):
    x = np.r_[0.0, (1 - np.cos(np.pi * np.arange(1, 6001) / 6000)) / 2]
    # k(tau)/x = sum c_i r_i x^(r_i - 1) >= small margin
    A = -np.array([[r * t ** (r - 1) for r in RATES] for t in x])
    res = linprog(-L, A_ub=A, b_ub=np.full(len(x), -1e-2), A_eq=np.ones((1, len(RATES))), b_eq=[1.0],
                  bounds=[(-bound, bound)] * len(RATES), method="highs")
    return res.x


def exact(c):
    q = [Fraction(round(v * 10 ** 8), 10 ** 8) for v in c]
    q[0] += 1 - sum(q)
    coef = [Fraction(0)] * max(RATES)
    for ci, r in zip(q, RATES):
        coef[r - 1] += ci * r
    return q, nonnegative(coef)


if __name__ == "__main__":
    for beta in (1, 2, 4):
        L = values(beta)
        print("beta", beta, "long time average", PLATEAU[beta], "\n   L", " ".join("%.5f" % v for v in L))
        for bound in (10, 50, 300):
            c = best(L, bound)
            q, ok = exact(c)
            val = sum(float(ci) * v for ci, v in zip(q, L))
            print("   bound %4d: value %.5f  excess %+.5f  sum|c| %.0f  kernel>=0 exactly: %s"
                  % (bound, val, val - PLATEAU[beta], sum(abs(float(v)) for v in q), ok), flush=True)
            print("      c =", [str(v) for v in q])
