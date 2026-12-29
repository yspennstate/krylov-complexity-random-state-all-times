"""Two sided bounds for L(lam) = E Y_lam (circular ensembles) and the resulting lower bound for the peak of g.

p(s), s = log mu, is the law of the Markov chain on 0,1,2,... which steps m -> m-1 at rate kap m^2, m -> m+1 at rate
kap (m+1)^2, and at rate mu (m+1) jumps to a uniform point of {0..m}.  w_m = P(X >= m) solves
    w' = kap m^2 (w_{m+1} - 2 w_m + w_{m-1}) - mu m w_m ,   w_0 = 1.
L(lam) = int e^{s - log lam} E h_s(X_s) ds, where h_s(m) is the probability that the chain without the jumps, started
at m at time s and killed at rate mu (m+1), survives until log lam.  Both w and h are truncated at M from above and
from below (comparison principle), integrated by the trapezoidal rule, interpolated by cubic Hermite polynomials, and
the defect of the interpolant is bounded through its Bernstein coefficients; the systems are contractions in the sup
norm, so the integral of the defect bounds the error.  Double precision, rounding not controlled."""
from math import comb, log

import numpy as np
from scipy.linalg import solve_banded

M = 600
RATES = [1, 2, 3, 4, 5, 6, 8, 10, 12, 16]
MU0 = 2e-4
B7 = np.array([[comb(j, k) / comb(6, k) if k <= j else 0.0 for k in range(7)] for j in range(7)])
m = np.arange(1, M + 1, dtype=float)                   # sites 1..M for w
n0 = np.arange(M + 1, dtype=float)                     # sites 0..M for h


class Tri:
    """A(mu) f + src, A = walk - mu D, tridiagonal."""

    def __init__(self, up, diag, low, D, src):
        self.up, self.diag, self.low, self.D, self.src = up, diag, low, D, src

    def walk(self, f):                                 # works on (..., n)
        y = self.diag * f
        y[..., :-1] += self.up[:-1] * f[..., 1:]
        y[..., 1:] += self.low[1:] * f[..., :-1]
        return y

    def rhs(self, mu, f):
        return self.walk(f) - mu * self.D * f + self.src

    def implicit(self, mu, c, b):                      # (1 - c A(mu)) x = b
        ab = np.zeros((3, len(self.D)))
        ab[0, 1:] = -c * self.up[:-1]
        ab[1] = 1 - c * (self.diag - mu * self.D)
        ab[2, :-1] = -c * self.low[1:]
        return solve_banded((1, 1), ab, b, overwrite_ab=True, check_finite=False)


def w_system(kap, upper):
    diag = -2 * kap * m * m
    if upper:                                          # w_{M+1} = w_M >= truth
        diag[-1] = -kap * M * M
    src = np.zeros(M)
    src[0] = kap
    return Tri(kap * m * m, diag, kap * m * m, m, src)


def h_system(kap, upper):
    """Generator of the walk on 0..M: up kap (n+1)^2, down kap n^2, killing mu (n+1)."""
    up, low = kap * (n0 + 1) ** 2, kap * n0 * n0
    diag = -(up + low)
    if upper:                                          # h_{M+1} := h_M >= truth
        diag[-1] += up[-1]
    return Tri(up, diag, low, n0 + 1, np.zeros(M + 1))


def integrate(system, mus, y0):
    """Trapezoidal rule along mus in tau = |s - s_start|, dy/dtau = A(mu) y + src. Returns nodes, dy/dtau and the
    running bound of the sup norm error of the Hermite interpolant."""
    Y, D, E = np.empty((len(mus), len(y0))), np.empty((len(mus), len(y0))), np.zeros(len(mus))
    Y[0] = y0
    D[0] = system.rhs(mus[0], y0)
    for k in range(len(mus) - 1):
        a, b = mus[k], mus[k + 1]
        t = log(b / a)                                 # signed step in s
        h = abs(t)
        y = system.implicit(b, h / 2, Y[k] + h / 2 * D[k] + h / 2 * system.src)
        d = system.rhs(b, y)
        Y[k + 1], D[k + 1] = y, d
        y0k, c1 = Y[k], h * D[k]
        c2 = 3 * (y - y0k) - 2 * c1 - h * d
        c3 = 2 * (y0k - y) + c1 + h * d
        C = np.stack([y0k, c1, c2, c3])                # y(th) = sum C_j th^j
        res = np.zeros((7, len(y0)))
        res[:4] = -system.walk(C)
        res[0] += c1 / h - system.src
        res[1] += 2 * c2 / h
        res[2] += 3 * c3 / h
        for j, coef in enumerate((1.0, t, t * t / 2, t ** 3 / 6)):     # mu(th) = a exp(t th)
            res[j:j + 4] += a * coef * system.D * C
        size = np.max(system.D * np.sum(np.abs(C), axis=0))
        rem = max(a, b) * h ** 4 / 24 * size
        E[k + 1] = E[k] + h * (np.abs(B7 @ res).max() + rem)
    return Y, D, E


def grid(a, b, h, fine_start=None):
    """Points from log a to log b with steps h, refined geometrically at the start."""
    s = [log(a)]
    step = fine_start or h
    sgn = 1 if b > a else -1
    while sgn * (log(b) - s[-1]) > 1e-12:
        step = min(step, h, abs(log(b) - s[-1]))
        s.append(s[-1] + sgn * step)
        step *= 1.02
    return np.exp(np.array(s))


def hermite(mus, Y, D, q):
    """Values of the interpolant of (mus, Y) at the points q (mus increasing)."""
    s, sq = np.log(mus), np.log(q)
    k = np.clip(np.searchsorted(s, sq, side="right") - 1, 0, len(s) - 2)
    h = (s[k + 1] - s[k])[:, None]
    th = ((sq - s[k])[:, None]) / h
    return ((1 + 2 * th) * (1 - th) ** 2 * Y[k] + th * (1 - th) ** 2 * h * D[k]
            + th ** 2 * (3 - 2 * th) * Y[k + 1] + th ** 2 * (th - 1) * h * D[k + 1]), k


def bounds(kap, lams, npts=6000):
    mus = grid(MU0, max(lams), 2e-3, fine_start=1e-6)
    wl_sys, wu_sys = w_system(kap, False), w_system(kap, True)
    stat = wl_sys.implicit(MU0, 1e12, 1e12 * wl_sys.src)          # stationary solution, a lower bound for w
    WL = integrate(wl_sys, mus, np.clip(stat - 1e-9, 0, 1))       # just below the stationary solution
    WU = integrate(wu_sys, mus, np.ones(M))
    out = {}
    for lam in lams:
        back = grid(lam, MU0, 2e-3, fine_start=1e-7)
        ends = {False: 1 - (n0 / (M + 1)) ** 6, True: np.ones(M + 1)}
        res = {}
        for upper in (False, True):
            Y, D, E = integrate(h_system(kap, upper), back, ends[upper])
            res[upper] = (back[::-1], Y[::-1], -D[::-1], E[::-1])     # dy/ds = -dy/dtau
        # quadrature points, dense in z = mu / lam ; phi(s) = E h_s(X_s) increases with s
        z = np.linspace(MU0 / lam, 1.0, npts)
        q = lam * z
        lo_v, up_v = np.empty(npts), np.empty(npts)
        for start in range(0, npts, 1000):
            qs = q[start:start + 1000]
            for upper, store in ((False, lo_v), (True, up_v)):
                mm, Y, D, E = res[upper]
                # derivative in s of h is -(A h)
                hv, k = hermite(mm, Y, D, qs)
                eh = E[k]                                          # error accumulated from lam down to the point
                W, D_w, E_w = (WU if not upper else WL)
                wv, kw = hermite(mus, W, D_w, qs)
                ew = E_w[kw + 1]
                drop = hv[:, :-1] - hv[:, 1:]
                val = hv[:, 0] - np.sum(wv * drop, axis=1)
                err = eh + ew * np.abs(drop).sum(axis=1)
                if upper:                                  # h decreasing: E h(X) <= E h(min(X, M))
                    store[start:start + 1000] = np.minimum(val + err, 1)
                else:                                      # drop the event X > M
                    tail = (np.abs(hv[:, -1]) + eh) * (wv[:, -1] + ew)
                    store[start:start + 1000] = np.maximum(val - err - tail, 0)
        dz = np.diff(z)
        # L = int_0^1 phi(lam z) dz, phi increasing: left sums bound below, right sums bound above
        L_lo = np.sum(dz * lo_v[:-1])
        L_hi = np.sum(dz * up_v[1:]) + z[0]
        out[lam] = (L_lo, L_hi)
    return out, WL[2][-1], WU[2][-1]
