"""Certificate that the limit curve g_H of the Gaussian ensembles rises above its long time value.

gbar(r) = E g_H(T), T exponential of rate r, = (2/pi) int_0^pi sin^4 th  hbar(2 r sin th) dth, hbar(lam) = 1 - mass(lam),
mass = sum_m a_m, da/ds = (mu/2)(w_m + w_{m+1}) - (2 + mu (m+1/2)) a + kap L a, s = log mu, w_m = E (Q/(1+Q))^m.
mass is bounded below by a truncated lower solution and above by that solution plus the missing source and the flux
through the cut.  Discretisation errors are bounded; rounding is not controlled.

usage: python peak_gauss_theorem.py beta"""
import sys
from fractions import Fraction
from math import comb, e, factorial, gamma, log, pi

import numpy as np
from scipy.integrate import quad
from scipy.linalg import solve_banded
from scipy.optimize import linprog

import peak_proof as P
from peak_bernstein import nonnegative
from peak_theorem import column

RATES = [1, 3, 8, 16]
M = P.M
m = np.arange(M + 1, dtype=float)                      # sites 0..M of a
STEP, STEP_A, MU0 = 1e-3, 2e-4, 2e-4


def moment_bound(kap, mu, sites, k=4):
    """P(xi >= n) <= E (xi)_k / (n)_k with E (xi)_k = k! E Q^k <= k! prod_{j<=k} (1 + kap (j+1)) / mu^k."""
    D = np.prod([1 + kap * (j + 1) for j in range(1, k + 1)])
    out = np.ones(len(sites))
    big = sites >= k
    fall = np.prod([sites[big] - i for i in range(k)], axis=0)
    out[big] = np.minimum(factorial(k) * D / mu ** k / fall, 1.0)
    return out


def missing_tail(kap, mu, k=4):
    """mu * sum_{n > M} P(xi >= n), bounded by the k-th and by the first moment."""
    D = np.prod([1 + kap * (j + 1) for j in range(1, k + 1)])
    fall = np.prod([M - i for i in range(k - 1)])      # sum_{n>M} 1/(n)_k = 1/((k-1) (M)_{k-1})
    return min(mu * factorial(k) * D / mu ** k / ((k - 1) * fall), 1 + 2 * kap)


def mass_bounds(beta):
    kap = 2.0 / beta
    coarse = P.grid(MU0, 2 * max(RATES), STEP, fine_start=1e-6)
    mus = P.grid(MU0, 2 * max(RATES), STEP_A, fine_start=1e-6)
    wl_sys, wu_sys = P.w_system(kap, False), P.w_system(kap, True)
    stat = wl_sys.implicit(MU0, 1e12, 1e12 * wl_sys.src)
    WL = P.integrate(wl_sys, coarse, np.clip(stat - 1e-9, 0, 1))
    WU = P.integrate(wu_sys, coarse, np.ones(M))
    cache = {}

    def values(which, W, k):
        """Interpolant of W at mus[k] and its error bound, computed in blocks of fine points."""
        block = k // 1000
        if (which, block) not in cache:
            for old in [key for key in cache if key[0] == which]:
                del cache[old]
            q = mus[block * 1000:(block + 1) * 1000]
            v, kw = P.hermite(coarse, W[0], W[1], q)
            cache[which, block] = (v, W[2][kw + 1])
        v, err = cache[which, block]
        return v[k % 1000], err[k % 1000]
    up, low = kap * (m + 1) ** 2, kap * m * m
    diag = -(up + low)
    n_w = np.arange(1, M + 1, dtype=float)

    def lower_w(k):
        w = np.zeros(M + 2)
        w[0] = 1
        v, err = values("lo", WL, k)
        w[1:M + 1] = np.maximum(v - err, 0)
        return w                                       # w_{M+1} = 0

    def upper_w(k):
        w = np.ones(M + 2)
        v, err = values("up", WU, k)
        w[1:M + 1] = np.minimum(np.minimum(v + err, moment_bound(kap, mus[k], n_w)), 1)
        w[M + 1] = min(w[M], moment_bound(kap, mus[k], np.array([M + 1.0]))[0])
        return w

    def apply(mu, a):
        y = (diag - 2 - mu * (m + 0.5)) * a
        y[:-1] += up[:-1] * a[1:]
        y[1:] += low[1:] * a[:-1]
        return y

    # The straight line between the nodes solves the equation of a up to (i) its defect against a source which is
    # below the true one on the whole step, (ii) the difference of the two sources, (iii) the flux into site M+1.
    # The system contracts l1 with rate 2.  mass >= line - int (i); mass <= line + int (i + ii + iii).
    a = np.zeros(M + 1)                                # below the true a at MU0
    err_def, err_all = 0.0, 1.0
    out_lo, out_up = np.zeros(len(mus)), np.ones(len(mus))
    wl_prev, wu_prev = lower_w(0), upper_w(0)
    for k in range(1, len(mus)):
        mu0_, mu1 = mus[k - 1], mus[k]
        h = log(mu1 / mu0_)
        wl_new = lower_w(k)
        # w decreases in mu: on the step  mu0 w_lower(mu1) <= mu w <= mu1 w_upper(mu0)
        src = 0.5 * mu0_ * (wl_new[:M + 1] + wl_new[1:])
        src_up = 0.5 * mu1 * (wu_prev[:M + 1] + wu_prev[1:])
        ab = np.zeros((3, M + 1))
        ab[0, 1:] = -h / 2 * up[:-1]
        ab[1] = 1 - h / 2 * (diag - 2 - mu1 * (m + 0.5))
        ab[2, :-1] = -h / 2 * low[1:]
        rhs = a + h / 2 * (apply(mu0_, a) + 2 * src)
        b = solve_banded((1, 1), ab, rhs, overwrite_ab=True, check_finite=False)
        slope = (b - a) / h
        d0 = slope - (apply(mu0_, a) + src)
        d1 = slope - (apply(mu1, b) + src)
        # A(mu(th)) a(th) differs from the chord of its end values by at most this
        bend = (mu1 - mu0_) * np.sum((m + 0.5) * (np.abs(b - a) / 4 + h / 8 * np.maximum(np.abs(a), np.abs(b))))
        defect = np.maximum(np.abs(d0), np.abs(d1)).sum() + bend
        missing = np.sum(src_up - src) + missing_tail(kap, mu0_)
        flux = kap * (M + 1) ** 2 * max(abs(a[M]), abs(b[M]))
        decay = np.exp(-2 * h)
        err_def = err_def * decay + h * defect
        err_all = err_all * decay + h * (defect + missing + flux)
        a, wl_prev, wu_prev = b, wl_new, upper_w(k)
        out_lo[k] = max(a.sum() - err_def, 0)
        out_up[k] = min(a.sum() + err_all, 1)
    return mus, out_lo, out_up


def smooth_bounds(beta, rates):
    mus, lo, up = mass_bounds(beta)
    s = np.log(mus)
    out = {}
    for r in rates:
        n = 20000
        th = (np.arange(n) + 0.5) * pi / n
        lam = 2 * r * np.sin(th)
        k = np.clip(np.searchsorted(s, np.log(np.maximum(lam, mus[0]))), 0, len(s) - 1)
        inside = lam >= mus[0]
        slack = np.where(inside, np.abs(np.log(np.maximum(lam, mus[0])) - s[k]) / e, 1.0)
        h_lo = np.clip(np.where(inside, 1 - up[k] - slack, 0), 0, 1)
        h_up = np.clip(np.where(inside, 1 - lo[k] + slack, 1), 0, 1)
        weight = (2 / pi) * np.sin(th) ** 4 * (pi / n)
        quad_err = 2 * (pi / n) / 4 * (4 + 1 / e)      # midpoint rule, |d/dth (sin^4 th hbar)| <= 4 + 1/e
        out[r] = (float(weight @ h_lo) - quad_err, float(weight @ h_up) + quad_err)
    return out


def upper_average(beta, degree=18):
    """g_H(infinity) = (3/2) int u2 dpi, (2 + x - L) u2 = 1."""
    kap = Fraction(2, beta)
    cols = []
    for k in range(degree + 1):
        c = column(k, kap)
        c[k + 1] += 1                                  # (1 + t) U - t LU
        cols.append(c)
    n = max(map(len, cols))
    cols = [c + [Fraction(0)] * (n - len(c)) for c in cols]
    A = np.array([[float(v) for v in c] for c in cols]).T
    shape, rate = beta / 2 + 1, beta / 2
    mom = [quad(lambda x, k=k: rate ** shape * x ** (shape - 1) * np.exp(-rate * x) / gamma(shape) / (1 + x) ** k,
                0, np.inf, epsabs=1e-13, epsrel=1e-13)[0] for k in range(degree + 1)]
    t = (1 - np.cos(np.pi * np.arange(0, 2001) / 2000)) / 2
    V = np.vander(t, n, increasing=True)
    res = linprog(mom, A_ub=-(V @ A), b_ub=-(t + 1e-6), bounds=[(-1e3, 1e3)] * (degree + 1), method="highs")
    u = [Fraction(round(v * 10 ** 9), 10 ** 9) for v in res.x]
    u[0] += Fraction(2, 10 ** 6)
    poly = [sum(u[k] * cols[k][i] for k in range(degree + 1)) for i in range(n)]
    poly[1] -= 1
    assert nonnegative(poly), "supersolution"
    return 1.5 * sum(float(u[k]) * mom[k] for k in range(degree + 1))


def certificate(approx):
    x = (1 - np.cos(np.pi * np.arange(0, 4001) / 4000)) / 2
    A = -np.array([[r * t ** (r - 1) for r in RATES] for t in x])
    res = linprog(-np.array(approx), A_ub=A, b_ub=np.full(len(x), -1e-2), A_eq=np.ones((1, len(RATES))), b_eq=[1.0],
                  bounds=[(-10, 10)] * len(RATES), method="highs")
    q = [Fraction(round(v * 1000), 1000) for v in res.x]
    q[0] += 1 - sum(q)
    coef = [Fraction(0)] * max(RATES)
    for qi, r in zip(q, RATES):
        coef[r - 1] += qi * r
    assert nonnegative(coef), "kernel"
    return q


if __name__ == "__main__":
    beta = int(sys.argv[1])
    avg = upper_average(beta)
    print("beta %d  long time value <= %.5f" % (beta, avg), flush=True)
    out = smooth_bounds(beta, RATES)
    q = certificate([sum(out[r]) / 2 for r in RATES])
    low = sum(float(qi) * out[r][0 if qi > 0 else 1] for qi, r in zip(q, RATES))
    for r in RATES:
        print("   gbar(%d) in [%.5f, %.5f]" % (r, *out[r]))
    print("   q =", [str(v) for v in q])
    print("   max g_H >= %.5f, above the long time value by %.5f" % (low, low - avg), flush=True)
