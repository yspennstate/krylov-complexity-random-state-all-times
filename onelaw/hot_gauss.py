"""beta -> 0 limit for the Gaussian ensembles. G_H(s) = 2 int_0^s P_1, the chain with weights m - 1/2 (up rate
m^2/(m-1/2), down rate (m-1)^2/(m-1/2)); the curve (2/beta) g_H(beta s / 2) should tend to
(4/pi) int_0^pi sin^4(th) G_H(s / (2 sin th)) dth, with limit pi^2/4.  Check against the tridiagonal model."""
import numpy as np
from scipy.linalg import eigh_tridiagonal

M = 4000
m = np.arange(1, M + 1, dtype=float)
w = m - 0.5
up = m * m
up[-1] = 0
t, V = eigh_tridiagonal((up + (m - 1) ** 2) / w, -(m[:-1] ** 2) / np.sqrt(w[:-1] * w[1:]))
t = np.clip(t, 1e-12, None)
spec = V[0] ** 2 / w[0]                                        # F(L) = sum spec / (L + t)
th = (np.arange(2000) + 0.5) * np.pi / 2000


def G(x):
    return np.array([np.sum(spec * -np.expm1(-t * u) / t) for u in np.atleast_1d(x)])


grid = np.linspace(0, 400, 8001)
Gg = G(grid)


def curve(s):
    return 4 / np.pi * np.mean(np.sin(th) ** 4 * np.interp(s / (2 * np.sin(th)), grid, Gg)) * np.pi


def sample(beta, N, sites, svals, draws, seed):
    rng = np.random.default_rng(seed)
    pos = np.arange(sites)
    out = np.zeros(len(svals))
    for _ in range(draws):
        a = rng.normal(0, np.sqrt(2 / (beta * N)), sites)
        b = np.sqrt(rng.chisquare(beta * (N - 1 - pos[:-1])) / (beta * N))
        e, U = eigh_tridiagonal(a, b)
        for i, s in enumerate(svals):
            psi = U @ (np.exp(-1j * e * (N * beta * s / 2)) * U[0])
            out[i] += pos @ np.abs(psi) ** 2
    return out / draws / N / (beta / 2)


print("G_H'(0) = %.4f" % spec.sum())
s = np.array([0.5, 1.0, 2.0, 4.0])
lim = np.array([curve(x) for x in s])
print("limit curve at s =", s, np.round(lim, 4), " final value pi^2/4 = %.4f" % (np.pi ** 2 / 4))
for beta, N, sites in ((0.04, 2000, 500), (0.01, 16000, 700)):
    print("beta %g N %d sampled:" % (beta, N), np.round(sample(beta, N, sites, s, 150, 7), 4))
d = np.diff([curve(x) for x in np.linspace(0, 40, 81)])
print("increasing on [0,40]: %s" % bool((d > 0).all()))
print("beta 0.004 N 100000 sampled:", np.round(sample(0.004, 100_000, 1800, s, 100, 9), 4))
