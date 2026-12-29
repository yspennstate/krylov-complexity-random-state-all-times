"""Certificate that the limit curve g_beta of the circular ensembles rises above its long time average.

1. L(r) = E g(T), T exponential of rate r, is enclosed by peak_proof.bounds (two sided, rounding not controlled).
2. c = (1/4, ...) with sum c = 1 and k(tau) = sum c_r r exp(-r tau) >= 0 (checked in rationals), so sum c_r L(r) is an
   average of g and is at most sup g.
3. The long time average is int u dpi, where (1 + x - Lu) u = 1, Lu = kap x^2 u'' + x (1 + 2 kap - x) u', and pi is the
   Gamma law of shape beta/2+1 and rate beta/2. A polynomial U in t = 1/(1+x) with U - t LU - t >= 0 on [0, 1] (checked
   in rationals) is above u, so int U dpi bounds the average from above.

usage: python peak_theorem.py beta"""
import sys
from fractions import Fraction
from math import gamma

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linprog

import peak_proof as P
from peak_bernstein import nonnegative

RATES = [1, 2, 5]
P.MU0 = 4e-5


def kernel_coefficients(beta, approx):
    """LP on rough values of L (only the choice of c depends on them)."""
    x = (1 - np.cos(np.pi * np.arange(0, 4001) / 4000)) / 2
    A = -np.array([[r * t ** (r - 1) for r in RATES] for t in x])
    res = linprog(-np.array(approx), A_ub=A, b_ub=np.full(len(x), -1e-3), A_eq=np.ones((1, len(RATES))), b_eq=[1.0],
                  bounds=[(-10, 10)] * len(RATES), method="highs")
    c = [Fraction(round(v * 1000), 1000) for v in res.x]
    c[0] += 1 - sum(c)
    coef = [Fraction(0)] * max(RATES)
    for ci, r in zip(c, RATES):
        coef[r - 1] += ci * r
    assert nonnegative(coef), "kernel"
    return c


def mul(a, b):
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out


def column(k, kap):
    """Coefficients of t^k - t L(t^k) as a polynomial in t."""
    out = [Fraction(0)] * (k + 4)
    out[k] += 1
    one_t = [Fraction(1), Fraction(-1)]
    first = mul(mul(one_t, one_t), [Fraction(0)] * (k + 1) + [kap * k * (k + 1)])     # t * kap (1-t)^2 k(k+1) t^k
    second = mul(mul(one_t, [Fraction(-1), 2 + 2 * kap]), [Fraction(0)] * k + [Fraction(k)])
    for i, v in enumerate(first):
        out[i] -= v
    for i, v in enumerate(second):
        out[i] += v
    return out


def upper_average(beta, degree=18):
    kap = Fraction(2, beta)
    cols = [column(k, kap) for k in range(degree + 1)]
    n = max(map(len, cols))
    cols = [c + [Fraction(0)] * (n - len(c)) for c in cols]
    A = np.array([[float(v) for v in c] for c in cols]).T          # coefficient of t^i of U - t LU
    shape, rate = beta / 2 + 1, beta / 2
    mom = [quad(lambda x, k=k: rate ** shape * x ** (shape - 1) * np.exp(-rate * x) / gamma(shape) / (1 + x) ** k,
                0, np.inf, epsabs=1e-13, epsrel=1e-13)[0] for k in range(degree + 1)]
    t = (1 - np.cos(np.pi * np.arange(0, 2001) / 2000)) / 2
    V = np.vander(t, n, increasing=True)
    res = linprog(mom, A_ub=-(V @ A), b_ub=-(t + 1e-6 * (1 + 0 * t)), bounds=[(-1e3, 1e3)] * (degree + 1), method="highs")
    u = [Fraction(round(v * 10 ** 9), 10 ** 9) for v in res.x]
    u[0] += Fraction(2, 10 ** 6)                                     # room for the rounding
    poly = [sum(u[k] * cols[k][i] for k in range(degree + 1)) for i in range(n)]
    poly[1] -= 1
    assert nonnegative(poly), "supersolution"
    return sum(float(u[k]) * mom[k] for k in range(degree + 1))


if __name__ == "__main__":
    beta = int(sys.argv[1])
    avg = upper_average(beta)
    print("beta %d  long time average <= %.5f" % (beta, avg), flush=True)
    out, e_lo, e_hi = P.bounds(2.0 / beta, RATES, npts=40000)
    approx = [sum(out[r]) / 2 for r in RATES]
    c = kernel_coefficients(beta, approx)
    low = sum(float(ci) * out[r][0 if ci > 0 else 1] for ci, r in zip(c, RATES))
    for r in RATES:
        print("   L(%d) in [%.5f, %.5f]" % (r, *out[r]))
    print("   c =", [str(v) for v in c])
    print("   sup g >= %.5f, above the average by %.5f" % (low, low - avg), flush=True)
