"""Is the formula of the Gaussian ensembles universal? Test on the quartic matrix model V = x^2/2 + g x^4/4, beta = 2.

Prediction at an exponential time of rate lam0/N:
  K/N = int rho(E) int_0^{x_E} P(Y_{2 pi rho(E) lam0} > F_E(x)) dx dE,
with rho the equilibrium density, F_E(x) the share of states of energy E on the sites below xN of the Krylov chain
(local hopping b(u)^2 = R(1-u), s = R + 3 g R^2), and Y the law of the Gaussian theorem (weight 1/2 + Q).
Sampling: Metropolis on the Jacobi entries, density prod b_n^{beta(N-1-n)-1} exp(-beta N tr V(J)/2).
"""
import sys
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal

beta, lam0 = 2.0, 1.0
rng = np.random.default_rng(5)


def y_law(lam, grid=2000, draws=3000):
    """P(Y_lam > y) on y = k/grid, from the Markov chain of the circular model with weight 1/2 + Q."""
    x = np.exp(-lam / grid)
    R = np.full(draws, x)
    Rs = np.empty((grid, draws))
    Rs[grid - 1] = R
    for k in range(grid - 2, -1, -1):
        s = rng.beta(1.0, beta * (grid - 1 - k) / 2, size=draws)
        cross = np.sqrt(s * R) * np.exp(2j * np.pi * rng.random(draws))
        R = x * (s + R + 2 * cross.real) / (1 + 2 * cross.real + s * R)
        Rs[k] = R
    step = np.clip(1 - (lam / grid) * 0.5 * (1 + Rs) / np.maximum(1 - Rs, lam / grid), 0, 1)
    surv = np.cumprod(step, axis=0).mean(axis=1)
    return np.r_[1.0, surv]


def prediction(g, lams, table, nodes=80):
    Rof = (lambda s: s) if g == 0 else (lambda s: (np.sqrt(1 + 12 * g * s) - 1) / (6 * g))
    b0 = np.sqrt(Rof(1.0))
    th = (np.arange(nodes) + 0.5) * np.pi / nodes
    E = 2 * b0 * np.cos(th)
    weight = 2 * b0 * np.sin(th) * np.pi / nodes
    total, mass = 0.0, 0.0
    w = np.linspace(0, 1, 4001)
    ygrid = np.linspace(0, 1, len(table[0]))
    for e, wt in zip(E, weight):
        xE = 1 - (e ** 2 / 4 + 3 * g * e ** 4 / 16)
        u = xE * (1 - w ** 2)
        gap = 4 * Rof(1 - u) - e ** 2
        f = np.empty_like(w)
        f[1:] = 2 * xE * w[1:] / (np.pi * np.sqrt(gap[1:]))
        f[0] = f[1]
        cum = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(w))]
        rho = cum[-1]
        F = 1 - cum / rho                     # share below u, u from x_E (w=0) down to 0 (w=1)
        lam = 2 * np.pi * rho * lam0
        j = np.clip(np.searchsorted(lams, lam) - 1, 0, len(lams) - 2)
        t = (lam - lams[j]) / (lams[j + 1] - lams[j])
        P = (1 - t) * np.interp(F, ygrid, table[j]) + t * np.interp(F, ygrid, table[j + 1])
        total += wt * rho * np.sum((P[1:] + P[:-1]) / 2 * (u[:-1] - u[1:]))
        mass += wt * rho
    return total / mass, mass


def energy_a(n, a, b, g):
    """Terms of tr V(J) which contain a[n]; b is padded so that b[-1] = b[N-1] = 0."""
    s = a[n] * a[n] / 2
    if g:
        d = a[n] ** 2 + b[n - 1] ** 2 + b[n] ** 2
        t = d * d
        if n > 0:
            t += 2 * (b[n - 1] * (a[n - 1] + a[n])) ** 2
        if b[n]:
            t += 2 * (b[n] * (a[n] + a[n + 1])) ** 2
        s += g / 4 * t
    return s


def energy_b(n, a, b, g):
    """Terms of tr V(J) which contain b[n]."""
    s = b[n] * b[n]
    if g:
        t = (a[n] ** 2 + b[n - 1] ** 2 + b[n] ** 2) ** 2 + (a[n + 1] ** 2 + b[n] ** 2 + b[n + 1] ** 2) ** 2
        t += 2 * (b[n] * (a[n] + a[n + 1])) ** 2
        t += 2 * (b[n - 1] * b[n]) ** 2 + 2 * (b[n] * b[n + 1]) ** 2
        s += g / 4 * t
    return s


def sample(g, N, samples, burn=400, thin=10):
    Rof = (lambda s: s) if g == 0 else (lambda s: (np.sqrt(1 + 12 * g * s) - 1) / (6 * g))
    a = [0.0] * N
    b = [float(np.sqrt(Rof((N - 1 - n) / N))) for n in range(N - 1)] + [0.0]      # b[-1] is the last entry, zero
    step = 2.0 / np.sqrt(N)
    power = [beta * (N - 1 - n) - 1 for n in range(N - 1)]
    half = beta * N / 2
    vals, accepted, tried = [], 0, 0
    nn = np.arange(N) / N
    for sweep in range(burn + samples * thin):
        z = rng.standard_normal(2 * N) * step
        logu = np.log(rng.random(2 * N))
        for n in range(N):
            old, e0 = a[n], energy_a(n, a, b, g)
            a[n] = old + float(z[n])
            if logu[n] > -half * (energy_a(n, a, b, g) - e0):
                a[n] = old
            else:
                accepted += 1
        for n in range(N - 1):
            old, e0 = b[n], energy_b(n, a, b, g)
            new = abs(old + float(z[N + n]) * min(1.0, 3 * old + 0.05))
            # multiplicative width near zero needs its Hastings factor
            w_old, w_new = min(1.0, 3 * old + 0.05), min(1.0, 3 * new + 0.05)
            hast = np.log(w_old / w_new) - 0.5 * ((new - old) / step) ** 2 * (1 / w_new ** 2 - 1 / w_old ** 2)
            b[n] = new
            if logu[N + n] > -half * (energy_b(n, a, b, g) - e0) + power[n] * np.log(new / old) + hast:
                b[n] = old
            else:
                accepted += 1
        tried += 2 * N - 1
        if sweep >= burn and (sweep - burn) % thin == 0:
            ev, V = eigh_tridiagonal(np.array(a), np.array(b[:N - 1]))
            C = V * V[0]
            K = 1.0 / (1.0 + (N * (ev[:, None] - ev[None, :]) / lam0) ** 2)
            vals.append(nn @ np.einsum("nj,nj->n", C @ K, C))
    vals = np.array(vals)
    blocks = vals[: len(vals) // 10 * 10].reshape(10, -1).mean(axis=1)
    return vals.mean(), blocks.std(ddof=1) / np.sqrt(10), accepted / tried


if __name__ == "__main__":
    t = time.time()
    lams = np.r_[0.02, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.3, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0]
    table = [y_law(lam) for lam in lams]
    print("law of Y tabulated (%.0f s)" % (time.time() - t), flush=True)
    for g in (0.0, 1.0, 4.0):
        p, mass = prediction(g, lams, table)
        print("g %.1f prediction %.5f (mass %.5f)" % (g, p, mass), flush=True)
        for N, samples in ((100, 300), (200, 200), (400, 80)):
            m, se, acc = sample(g, N, samples)
            print("g %.1f N %3d measured %.5f +- %.5f  acceptance %.2f  difference %+.5f (%.0f s)"
                  % (g, N, m, se, acc, m - p, time.time() - t), flush=True)
