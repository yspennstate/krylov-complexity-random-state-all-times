"""Figure for the beta -> 0 limit: G(s) = expected time spent in state 1 up to s by the birth-death chain with rates
m -> m+1: m and m -> m-1: (m-1)^2/m, against (2/beta) E K(n)/N at n = N beta s / 2 from the sampled circuit."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal

HERE = os.path.dirname(os.path.abspath(__file__))


def G(s, M=3000):
    m = np.arange(1, M + 1, dtype=float)
    up = m.copy()
    up[-1] = 0
    diag = (up * m + (m - 1) ** 2) / m                      # total rate out of m
    off = -(m[:-1] ** 2) / np.sqrt(m[:-1] * m[1:])
    t, V = eigh_tridiagonal(diag, off)
    w = V[0] ** 2                                            # spectral weights at state 1
    t = np.clip(t, 1e-12, None)
    return np.array([np.sum(w * -np.expm1(-t * x) / t) for x in np.atleast_1d(s)])


def circuit(beta, N, smax, draws, seed):
    """(s, (2/beta) E K/N) by applying the staircase of two mode gates to the excitation."""
    rng = np.random.default_rng(seed)
    steps = int(round(N * beta * smax / 2))
    sites = steps + 2
    k = np.arange(sites - 1)
    r2 = rng.beta(1.0, beta * (N - 1 - k) / 2, (draws, sites - 1))
    a = (np.sqrt(r2) * np.exp(2j * np.pi * rng.random((draws, sites - 1)))).T
    rho = np.sqrt(1 - r2).T
    psi = np.zeros((sites, draws), complex)
    psi[0] = 1
    pos = np.arange(sites)
    out = [0.0]
    for n in range(1, steps + 1):
        for j in range(min(n, sites - 2), -1, -1):           # gates above the light cone act on zeros
            x, y = psi[j].copy(), psi[j + 1]
            psi[j] = np.conj(a[j]) * x + rho[j] * y
            psi[j + 1] = rho[j] * x - a[j] * y
        out.append(((pos @ np.abs(psi) ** 2).mean()) / N / (beta / 2))
    return np.arange(steps + 1) / (N * beta / 2), np.array(out)


s = np.linspace(0, 6, 241)
g = G(s)
assert np.abs(g - G(s, 4000)).max() < 2e-4
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(s, g, color="k", label=r"$G(s)$, birth and death chain")
ax.plot(s, s, color="0.6", lw=0.8, ls=":")
ax.axhline(np.pi ** 2 / 6, color="0.4", lw=0.8)
ax.text(0.1, np.pi ** 2 / 6 + 0.03, r"$\pi^2/6$", fontsize=9)
for beta, N, col in ((0.04, 2000, "C1"), (0.01, 16000, "C0")):
    t, v = circuit(beta, N, 4.0, 600, 20261225)
    ax.plot(t, v, color=col, lw=1, label=r"$\beta=%g$, $N=%d$" % (beta, N))
    for x in (1.0, 2.0, 4.0):
        print("beta %g N %d s %g: circuit %.4f, G %.4f" % (beta, N, x, np.interp(x, t, v), G(x)[0]))
ax.set_ylim(0, 1.9)
ax.set_xlim(0, 6)
ax.set_xlabel(r"$s=2\tau/\beta$")
ax.set_ylabel(r"$2g_\beta/\beta$")
ax.legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "..", "figs", "f27.pdf"))
fig.savefig(os.path.join(HERE, "hot_figure.png"), dpi=100)
print("G(6) = %.4f, G(40) = %.4f, zeta(2) = %.4f" % (G(6)[0], G(40, 4000)[0], np.pi ** 2 / 6))
