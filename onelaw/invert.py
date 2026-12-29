"""The universal curves in real time. circle: g(tau) = lim E K(N tau)/N. gauss: h(tau) = E[1-(1-Y)^2], from which
E K(t)/N = int rho(E) (1-E^2/4) h(t/(N sqrt(4-E^2))) dE.
The hierarchy is integrated along mu in [mu0, c] and then up the line c + i omega; a few terms of the large
lambda expansion are removed before the Fourier integral."""
import sys
import time
from math import factorial

import numpy as np
from scipy.linalg import solve_banded


def tri(M, mu, kap, kind):
    m = np.arange(M, dtype=float)
    if kind == "w":
        m = m + 1
        return kap * m * m, -mu * m - 2 * kap * m * m, kap * m * m
    if kind in ("a", "b"):                                   # circle
        shift = 1.0 if kind == "a" else 2.0
        diag = -shift - mu * (m + 1)
    else:                                                    # gauss, j = 2
        diag = -2.0 - mu * (m + 0.5)
    return kap * (m + 1) ** 2, diag - kap * (m * m + (m + 1) ** 2), kap * m * m


def solve(bands, c0, d, rhs):
    up, diag, low = bands
    M = len(diag)
    ab = np.zeros((3, M), dtype=np.result_type(diag, d, rhs))
    ab[0, 1:] = -d * up[:-1]
    ab[1] = c0 - d * diag
    ab[2, :-1] = -d * low[1:]
    return solve_banded((1, 1), ab, rhs.astype(ab.dtype), overwrite_ab=True, overwrite_b=True, check_finite=False)


class Hierarchy:
    def __init__(self, kap, Mmax, gauss, Mline=600):
        self.kap, self.M, self.Mmax, self.gauss, self.Mline = kap, Mmax, Mmax, gauss, Mline

    def rhs_vectors(self, mu, state, c0, d, old):
        """One implicit step: (c0 - d A(mu)) new = history + d * source."""
        M, kap = self.M, self.kap
        hist = [state[i] if old is None else 2 * state[i] - 0.5 * old[i] for i in range(len(state))]
        f = np.zeros(M, dtype=np.result_type(d, float))
        f[0] = d * kap
        w = solve(tri(M, mu, kap, "w"), c0, d, hist[0] + f)
        full = np.concatenate([[1.0], w])
        if self.gauss:
            src = 0.5 * mu * (full[:M] + full[1:M + 1])
            a = solve(tri(M, mu, kap, "g"), c0, d, hist[1] + d * src)
            return [w, a]
        a = solve(tri(M, mu, kap, "a"), c0, d, hist[1] + d * full[:M])
        b = solve(tri(M, mu, kap, "b"), c0, d, hist[2] + d * a)
        return [w, a, b]

    def start(self, mu0):
        zero = [np.zeros(self.M)] * (2 if self.gauss else 3)
        return self.rhs_vectors(mu0, zero, 0.0, 1.0, None)

    def transform(self, mu, state):
        """int_0^oo exp(-mu tau) (g or h)(tau) dtau."""
        if self.gauss:
            return (1 - state[1].sum()) / mu
        return state[2].sum()

    def shrink(self, mu, states):
        """Moments beyond a multiple of 1/|mu| are negligible."""
        M = int(min(self.Mmax, 60.0 / abs(mu) + self.Mline))
        if M < 0.8 * self.M:
            self.M = M
            states = [None if s is None else [v[:M] for v in s] for s in states]
        return states

    def line(self, c, omega_max, h, mu0=5e-4, per_decade=400):
        self.M = self.Mmax
        state, old, mu = self.start(mu0), None, mu0
        n = int(np.ceil(np.log10(c / mu0) * per_decade))
        step = np.log(c / mu0) / n
        for _ in range(n):
            mu_new = mu * np.exp(step)
            state, old = self.shrink(mu_new, [state, old])
            new = self.rhs_vectors(mu_new, state, 1.0 if old is None else 1.5, step, old)
            state, old, mu = new, state, mu_new
        steps = int(round(omega_max / h))
        omega = np.arange(steps + 1) * h
        vals = np.zeros(steps + 1, dtype=complex)
        vals[0] = self.transform(c, state)
        state, old = [s.astype(complex) for s in state], None
        for k in range(1, steps + 1):
            mu = c + 1j * omega[k]
            d = 1j * h / mu
            new = self.rhs_vectors(mu, state, 1.0 if old is None else 1.5, d, old)
            state, old = new, state
            vals[k] = self.transform(mu, state)
        return omega, vals


def large_lambda(kap, K, gauss):
    """c_k, the coefficient of lambda^-k of the transform, k <= K."""
    size = K + 4
    w = np.zeros((K + 3, size))
    w[0, 0] = 1
    for k in range(K + 2):
        for m in range(1, k + 2):
            w[k + 1, m] = (k * w[k, m] + kap * m * m * (w[k, m + 1] - 2 * w[k, m] + w[k, m - 1])) / m

    def L(f):
        m = np.arange(size - 1, dtype=float)
        out = np.zeros(size)
        out[:-1] = (m + 1) ** 2 * f[1:] - (m * m + (m + 1) ** 2) * f[:-1]
        out[1:-1] += m[1:] ** 2 * f[:-2]
        return out

    m = np.arange(size, dtype=float)
    c = np.zeros(K + 1)
    if gauss:
        a = np.zeros(size)
        a[0] = 1.0                                           # order mu^0
        tot = [a.sum()]
        for k in range(K):
            src = np.zeros(size)
            src[:-1] = 0.5 * (w[k + 1, :-1] + w[k + 1, 1:])
            a = (src + (k - 2) * a + kap * L(a)) / (m + 0.5)
            a[k + 3:] = 0
            tot.append(a.sum())
        for k in range(2, K + 1):                            # (1 - sum a)/lambda
            c[k] = -tot[k - 1]
        return c
    a = np.zeros(size)
    b = np.zeros(size)
    for k in range(K):
        na = (w[k] + (k - 1) * a + kap * L(a)) / (m + 1)
        nb = (a + (k - 2) * b + kap * L(b)) / (m + 1)
        a, b = na, nb
        a[k + 3:] = 0
        b[k + 3:] = 0
        c[k + 1] = b.sum()
    return c


def invert(taus, omega, vals, c, coeff, shift=1.0):
    """coeff[k]: large lambda coefficients. They are re-expanded in (lambda+shift)^-k and removed."""
    K = len(coeff) - 1
    d = np.zeros(K + 1)
    for k in range(1, K + 1):
        # lambda^-k = sum_j binom(k+j-1, j) shift^j (lambda+shift)^-(k+j)
        for j in range(0, K - k + 1):
            d[k + j] += coeff[k] * factorial(k + j - 1) / factorial(j) / factorial(k - 1) * shift ** j
    lam = c + 1j * omega
    rem = vals - sum(d[k] * (lam + shift) ** (-k) for k in range(1, K + 1))
    wts = np.full(len(omega), omega[1])
    wts[0] *= 0.5
    wts[-1] *= 0.5
    out = np.exp(c * taus) / np.pi * np.real(np.exp(1j * np.outer(taus, omega)) @ (rem * wts))
    out += sum(d[k] * taus ** (k - 1) * np.exp(-shift * taus) / factorial(k - 1) for k in range(1, K + 1))
    return out


if __name__ == "__main__":
    start = time.time()
    taus = np.linspace(0, 6, 601)
    store = {"taus": taus}
    for gauss in (False, True):
        for beta in (2, 1, 4):
            kap = 2.0 / beta
            coeff = large_lambda(kap, 6, gauss)
            curves = []
            for Mmax, Mline, h, om in ((30000, 600, 0.02, 60.0), (60000, 1200, 0.01, 80.0)):
                omega, vals = Hierarchy(kap, Mmax, gauss, Mline).line(0.3, om, h, mu0=30.0 / Mmax)
                curves.append(invert(taus, omega, vals, 0.3, coeff))
                print("  one resolution done (%.0f s)" % (time.time() - start), flush=True)
            name = ("h" if gauss else "g") + str(beta)
            store[name] = curves[1]
            diff = np.abs(curves[0] - curves[1])[1:]
            print(name, "c_k", " ".join("%.4g" % v for v in coeff[1:]),
                  "| two resolutions differ by at most %.2e" % diff.max(), "(%.0f s)" % (time.time() - start))
            print("   tau", " ".join("%6.2f" % t for t in taus[[10, 25, 50, 75, 100, 150, 300, 600]]))
            print("      ", " ".join("%6.4f" % curves[1][i] for i in [10, 25, 50, 75, 100, 150, 300, 600]), flush=True)
            np.savez("curves.npz", **store)
