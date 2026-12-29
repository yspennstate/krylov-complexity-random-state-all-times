"""Circular beta ensemble, random start state: E K(n) >= n E h_n with E h_n = prod_{j=N-n}^{N-1} j/(j+kap), kap = 2/beta.
Checks (a) max_n n E h_n >= (N-1)/2 for small N at beta = 7, (b) the hand bounds used for large N, (c) the smallest beta
at which the large N limit max_x x (1-x)^kap exceeds the long time average c_beta."""
from math import lgamma

import numpy as np
from scipy.optimize import brentq


def front(N, kap):
    """max over 1 <= n < N of n E h_n / (N-1)."""
    j = np.arange(N - 1, 0, -1, dtype=float)          # j = N-1, ..., 1
    h = np.cumprod(j / (j + kap))                     # E h_1, E h_2, ...
    return float(np.max(np.arange(1, N) * h) / (N - 1))


def g(kap):
    x = 1 / (1 + kap)
    return x * (1 - x) ** kap


def c(beta, terms=400_000):
    m, b = 1 + beta / 2, 0.0
    b = (m + np.sqrt(m * m + 2 * beta)) / 2
    n = np.arange(terms - 1, dtype=float)
    ratio = np.cumprod(np.concatenate(([1.0], (m + 1 + n) / (b + 2 + n))))
    t = b / (b + np.arange(terms)) * ratio
    return 1 - m / (b * (b + 1)) * (t.sum() + t[-1] * (terms - 0.5) / (b - m + 1))


kap = 2 / 7
print("beta 7: smallest ratio over N=2..2000: %.5f" % min(front(N, kap) for N in range(2, 2001)))
print("beta 7: g = %.6f; hand bound needs M >= %.1f" % (g(kap), ((kap / (1 + kap)) ** kap - 0.25) / (g(kap) - 0.5)))
for N in (2, 10, 100, 2000):
    n = np.arange(1, N)
    j = np.arange(N - 1, 0, -1, dtype=float)
    low = ((N - n - 0.5) / (N - 0.5)) ** kap
    print("N %d: smallest E h_n - ((N-n-1/2)/(N-1/2))^kap = %.2e" % (N, np.min(np.cumprod(j / (j + kap)) - low)))
bstar = brentq(lambda b: g(2 / b) - c(b), 4.5, 7)
print("large N threshold: beta* = %.4f (g = c = %.4f)" % (bstar, c(bstar)))
for beta in (6, 7, 8, 12):
    print("beta %g: g %.4f, c %.4f" % (beta, g(2 / beta), c(beta)))

# exact arithmetic for the sizes the hand estimate does not cover (beta = 7)
from fractions import Fraction

worst = None
for N in range(2, 67):
    h, best = Fraction(1), Fraction(0)
    for n in range(1, N):
        h *= Fraction(7 * (N - n), 7 * (N - n) + 2)
        best = max(best, n * h)
    ratio = best / (N - 1)
    assert ratio > Fraction(1, 2), N
    worst = ratio if worst is None else min(worst, ratio)
print("exact, N = 2..66: every max_n n E h_n exceeds (N-1)/2, smallest ratio %.5f" % float(worst))

# long time averages lie below 1/2: c <= int_0^inf e^{-u} (1 + kap u)^(-1-1/kap) du
from scipy.integrate import quad

for beta in (1, 2, 4, 7, 50):
    k = 2 / beta
    b1 = quad(lambda u: np.exp(-u) * (1 + k * u) ** (-1 - 1 / k), 0, np.inf)[0]
    b2 = quad(lambda u: np.exp(-2 * u) * (1 + k * u) ** (-1 - 1 / k), 0, np.inf)[0]
    print("beta %g: c <= %.4f (value %.4f), c_H <= %.4f" % (beta, b1, c(beta), 1.5 * b2))
