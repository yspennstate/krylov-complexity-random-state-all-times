"""Test of the general statement on chains that are no random matrix ensemble.

b_n = r(n/N) + noise, a_n = noise, r = sqrt(1-y), N Var a = tau_a(y), N Var b = tau_bb(y).
Prediction: at energy E, in u with y = x_E (1 - e^{-2u}), the profile is e^{W(v) - v/2} e^{-u} du / mass,
dv/du = tau_a + 4 tau_bb, and long-time K/N is its mean of y averaged over the semicircle.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal

rng = np.random.default_rng(11)


def predict(tau_a, tau_bb, paths=2000, du=0.005, umax=14.0, ne=48):
    u = np.arange(du / 2, umax, du)
    th = (np.arange(ne) + 0.5) * np.pi / ne          # E = 2 cos th, semicircle weight sin^2 th
    wE = np.sin(th) ** 2
    out = []
    for t in th:
        xe = np.sin(t) ** 2
        y = xe * (1 - np.exp(-2 * u))
        dv = (tau_a(y) + 4 * tau_bb(y)) * du
        W = rng.standard_normal((paths, len(u))) * np.sqrt(dv)
        np.cumsum(W, axis=1, out=W)
        W -= np.cumsum(dv) / 2 + u
        np.exp(W, out=W)
        out.append(np.mean(W @ y / W.sum(1)))
    return np.dot(wE, out) / wE.sum()


def simulate(tau_a, tau_bb, kind, N, reps):
    y = np.arange(N) / N
    r = np.sqrt(1 - y[1:])
    vals = []
    for _ in range(reps):
        if kind == "signs":
            za, zb = rng.choice((-1.0, 1.0), N), rng.choice((-1.0, 1.0), N - 1)
        else:
            za, zb = rng.uniform(-np.sqrt(3), np.sqrt(3), N), rng.uniform(-np.sqrt(3), np.sqrt(3), N - 1)
        a = za * np.sqrt(tau_a(y) / N)
        b = np.abs(r + zb * np.sqrt(tau_bb(y[1:]) / N))
        _, V = eigh_tridiagonal(a, b)
        P = V ** 2
        vals.append(np.dot(P[0], y @ P))
    return np.mean(vals), np.std(vals) / np.sqrt(reps)


zero = lambda y: 0.0 * y
cases = [("signs on the diagonal only, variance 4/N", lambda y: 4 + 0 * y, zero, "signs"),
         ("uniform noise on the hoppings only, variance 1/N", zero, lambda y: 1 + 0 * y, "uniform"),
         ("diagonal variance 8y/N", lambda y: 8 * y, zero, "signs"),
         ("both, variances 3(1-y)/N and 2y/N", lambda y: 3 * (1 - y), lambda y: 2 * y, "uniform")]
for name, ta, tb, kind in cases:
    line = f"{name}: predicted {predict(ta, tb):.4f} |"
    for N, reps in ((400, 300), (1600, 30), (6400, 3)):
        m, se = simulate(ta, tb, kind, N, reps)
        line += f" N={N}: {m:.4f}+-{se:.4f}"
        print(line, flush=True) if N == 6400 else None
