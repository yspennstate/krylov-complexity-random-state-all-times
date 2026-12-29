"""End to end test with a lopsided convex potential V = x^2/2 + t x^3/3 + g x^4/4 (V'' >= 1 - t^2/(3g) > 0).

Prediction: the law of the Gaussian theorem with lambda = 2 pi rho(E) lambda0 and the shares of the equilibrium chain
a(u) = c_{1-u}, b(u) = b_{1-u}. Measured on Metropolis samples of the Jacobi entries, density
prod b_n^{beta(N-1-n)-1} exp(-beta N tr V(J)/2). Also the block noise: with A, B the sums of e^{2iqn} a_n and
e^{2iqn} b_n over a block, E = c - 2 b cos q, beta N h(E) E|A - 2 e^{iq} B|^2 / (4 l) -> 1, and the same with
+ 2 e^{iq} B and h(2c - E).
"""
import sys
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal

import universality as un

T, G = 2.0, 2.0


def filling(s, start=(0.0, 0.5)):
    """c, b of the equilibrium measure of mass s: <V'> = 0 and s = b <V' cos>."""
    c, b = start if s > 0.3 else (0.0, np.sqrt(max(s, 1e-12)))
    for _ in range(60):
        f1 = c + T * (c * c + 2 * b * b) + G * (c ** 3 + 6 * c * b * b)
        f2 = b * b * (1 + 2 * T * c + 3 * G * c * c + 3 * G * b * b) - s
        J = np.array([[1 + 2 * T * c + G * (3 * c * c + 6 * b * b), 4 * T * b + 12 * G * c * b],
                      [b * b * (2 * T + 6 * G * c), 2 * b * (1 + 2 * T * c + 3 * G * c * c) + 12 * G * b ** 3]])
        step = np.linalg.solve(J, [f1, f2])
        c, b = c - step[0], abs(b - step[1])
        if np.abs(step).max() < 1e-13:
            break
    return c, b


def h_factor(E, c, b):
    return 1 + T * (E + c) + G * (E * E + E * c + c * c + 2 * b * b)


GRID = np.r_[np.linspace(0, 1, 2001)]                   # filling s from 0 to 1
_c, _b = np.zeros_like(GRID), np.zeros_like(GRID)
prev = (0.0, 0.0)
for i, s in enumerate(GRID):
    if s > 0:
        _c[i], _b[i] = filling(s, prev if s > 0.3 else (0.0, 0.5))
        prev = (_c[i], _b[i])
profile = lambda s: (np.interp(s, GRID, _c), np.interp(s, GRID, _b))


def prediction(lam0, lams, table, nodes=60):
    c1, b1 = profile(1.0)
    th = (np.arange(nodes) + 0.5) * np.pi / nodes
    energies = c1 + 2 * b1 * np.cos(th)
    weights = 2 * b1 * np.sin(th) * np.pi / nodes
    w = np.linspace(0, 1, 3001)
    ygrid = np.linspace(0, 1, len(table[0]))
    total = mass = 0.0
    for E, wt in zip(energies, weights):
        lo, hi = 0.0, 1.0                      # x_E: the first u at which E leaves the support
        for _ in range(60):
            mid = (lo + hi) / 2
            c, b = profile(1 - mid)
            lo, hi = (mid, hi) if 4 * b * b > (E - c) ** 2 else (lo, mid)
        xE = lo
        u = xE * (1 - w ** 2)
        c, b = profile(1 - u)
        gap = 4 * b * b - (E - c) ** 2
        f = np.empty_like(w)
        f[1:] = 2 * xE * w[1:] / (np.pi * np.sqrt(np.maximum(gap[1:], 1e-14)))
        f[0] = f[1]
        cum = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(w))]
        rho = cum[-1]
        F = 1 - cum / rho
        lam = 2 * np.pi * rho * lam0
        j = np.clip(np.searchsorted(lams, lam) - 1, 0, len(lams) - 2)
        t = (lam - lams[j]) / (lams[j + 1] - lams[j])
        P = (1 - t) * np.interp(F, ygrid, table[j]) + t * np.interp(F, ygrid, table[j + 1])
        total += wt * rho * np.sum((P[1:] + P[:-1]) / 2 * (u[:-1] - u[1:]))
        mass += wt * rho
    direct = h_factor(energies, c1, b1) * np.sqrt(4 * b1 ** 2 - (energies - c1) ** 2) / (2 * np.pi)
    return total / mass, mass, float(np.sum(direct * weights))


def energy_a(n, a, b):
    x = a[n]
    value = x * x / 2 + T / 3 * (x ** 3 + 3 * (b[n - 1] ** 2 + b[n] ** 2) * x)
    d = x ** 2 + b[n - 1] ** 2 + b[n] ** 2
    q = d * d
    if n > 0:
        q += 2 * (b[n - 1] * (a[n - 1] + x)) ** 2
    if b[n]:
        q += 2 * (b[n] * (x + a[n + 1])) ** 2
    return value + G / 4 * q


def energy_b(n, a, b):
    value = b[n] * b[n] + T * b[n] ** 2 * (a[n] + a[n + 1])
    q = (a[n] ** 2 + b[n - 1] ** 2 + b[n] ** 2) ** 2 + (a[n + 1] ** 2 + b[n] ** 2 + b[n + 1] ** 2) ** 2
    q += 2 * (b[n] * (a[n] + a[n + 1])) ** 2 + 2 * (b[n - 1] * b[n]) ** 2 + 2 * (b[n] * b[n + 1]) ** 2
    return value + G / 4 * q


def sample(N, samples, beta, rng, lam0s=(1.0, 4.0), burn=400, thin=6, blocks=False):
    a = [float(profile(1 - n / N)[0]) for n in range(N)]
    b = [float(profile((N - 1 - n) / N)[1]) for n in range(N - 1)] + [0.0]
    step = 2.0 / np.sqrt(beta / 2 * N)
    power = [beta * (N - 1 - n) - 1 for n in range(N - 1)]
    half = beta * N / 2
    nn = np.arange(N) / N
    vals, A, B = {l: [] for l in lam0s}, [], []
    for sweep in range(burn + samples * thin):
        z = rng.standard_normal(2 * N) * step
        logu = np.log(rng.random(2 * N))
        for n in range(N):
            old, e0 = a[n], energy_a(n, a, b)
            a[n] = old + float(z[n])
            if logu[n] > -half * (energy_a(n, a, b) - e0):
                a[n] = old
        for n in range(N - 1):
            old, e0 = b[n], energy_b(n, a, b)
            w_old = min(1.0, 3 * old + 0.05)
            new = abs(old + float(z[N + n]) * w_old)
            w_new = min(1.0, 3 * new + 0.05)
            hast = np.log(w_old / w_new) - 0.5 * ((new - old) / step) ** 2 * (1 / w_new ** 2 - 1 / w_old ** 2)
            b[n] = new
            if logu[N + n] > -half * (energy_b(n, a, b) - e0) + power[n] * np.log(new / old) + hast:
                b[n] = old
        if sweep >= burn and (sweep - burn) % thin == 0:
            if blocks:
                A.append(a[:])
                B.append(b[:N - 1])
            if (sweep - burn) % (5 * thin) == 0:
                ev, V = eigh_tridiagonal(np.array(a), np.array(b[:N - 1]))
                if beta != 2:                       # the Dirichlet weights are those of the chain's own first row
                    pass
                C = V * V[0]
                for l in lam0s:
                    K = 1.0 / (1.0 + (N * (ev[:, None] - ev[None, :]) / l) ** 2)
                    vals[l].append(nn @ np.einsum("nj,nj->n", C @ K, C))
    out = {}
    for l, v in vals.items():
        v = np.array(v)
        m = v[: len(v) // 8 * 8].reshape(8, -1).mean(axis=1)
        out[l] = (v.mean(), m.std(ddof=1) / np.sqrt(8))
    return out, np.array(A), np.array(B)


def block_check(A, B, N, beta):
    A = A - A.mean(axis=0)
    B = B - B.mean(axis=0)
    ell = 40
    for u0 in (0.25, 0.6):
        start = int(u0 * N) - ell // 2
        c, b = profile(1 - (start + ell // 2) / N)
        n = np.arange(start, start + ell)
        for q in (0.7, 1.9):
            E, mirror = c - 2 * b * np.cos(q), c + 2 * b * np.cos(q)
            phase = np.exp(2j * q * n)
            values = []
            for sign, energy in ((-1, E), (1, mirror)):
                L = A[:, n] @ phase + sign * 2 * np.exp(1j * q) * (B[:, n] @ phase)
                values.append(np.mean(np.abs(L) ** 2) * beta * N * h_factor(energy, c, b) / (4 * ell))
            print("block u %.2f q %.1f E %+.3f mirror %+.3f: beta N h(E) |A-2e^{iq}B|^2/4l = %.3f, "
                  "same with +2e^{iq}B and h(mirror) = %.3f; h(E)/h(mirror) %.3f"
                  % (u0, q, E, mirror, values[0], values[1], h_factor(E, c, b) / h_factor(mirror, c, b)))


if __name__ == "__main__":
    t0 = time.time()
    c1, b1 = profile(1.0)
    print("V = x^2/2 + %g x^3/3 + %g x^4/4, full filling: c %.4f b %.4f" % (T, G, c1, b1), flush=True)
    lams = np.r_[0.02, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.3, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0,
                 12.0, 14.0, 17.0, 20.0, 24.0, 28.0]
    un.beta, un.rng = 2.0, np.random.default_rng(21)
    table = [un.y_law(lam, draws=4000) for lam in lams]
    preds = {}
    for l in (1.0, 4.0):
        p, mass, mass2 = prediction(l, lams, table)
        preds[l] = p
        print("lam0 %g predicted %.5f (mass %.5f, density integral %.5f) (%.0f s)" % (l, p, mass, mass2, time.time() - t0), flush=True)
    rng = np.random.default_rng(22)
    for N, samples, blocks in ((200, 1000, False), (400, 2000, True), (800, 200, False)):
        out, A, B = sample(N, samples, 2.0, rng, blocks=blocks)
        for l in (1.0, 4.0):
            print("lam0 %g N %d measured %.5f +- %.5f difference %+.5f (%.0f s)"
                  % (l, N, out[l][0], out[l][1], out[l][0] - preds[l], time.time() - t0), flush=True)
        if blocks:
            block_check(A, B, N, 2.0)
