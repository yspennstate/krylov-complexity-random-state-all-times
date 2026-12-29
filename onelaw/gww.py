"""Krylov position of a random state under a Gross-Witten-Wadia distributed unitary, in both phases.

Ensemble |Delta|^beta exp(-(beta N t/2) sum cos theta_j), Dirichlet(beta/2) weights. Its Verblunsky coefficients
alpha_k = r_k e^{i phi_k}: given the moduli the phase increments are independent von Mises with parameter
(beta N t/2) r_k r_{k-1}, with r_{-1} = 1, phi_{-1} = pi. The moduli are sampled by Metropolis.

Prediction for a geometric time of parameter x = 1 - lam0/N:
  P(X >= xN) -> e^{-lam0 x/2} int rho(theta) P(Y_{2 pi rho(theta) lam0} > F_theta(x)) dtheta,
Y the diffusion of the GAUSSIAN ensembles, rho_s the equilibrium density of mass s, F = 1 - rho_{1-x}/rho.
The measurement uses the Hessenberg matrix of the unitary and its eigenvectors, not the identity.
"""
import sys
import time

import numpy as np
from scipy.special import i0e

import universality as un

beta = 2.0


def rho_s(theta, s, t):
    """Equilibrium density of mass s for the weight t cos(theta)."""
    S, C2 = np.abs(np.sin(theta / 2)), np.cos(theta / 2) ** 2
    s = np.asarray(s, float)
    if t == 0:
        return s / (2 * np.pi)
    gapped = t / np.pi * S * np.sqrt(np.clip(s / t - C2, 0, None))
    return np.where(s >= t, (s - t * np.cos(theta)) / (2 * np.pi), gapped)


def prediction(t, lam0, lams, table, nodes=400, factor=True):
    theta = -np.pi + (np.arange(nodes) + 0.5) * 2 * np.pi / nodes
    wt = 2 * np.pi / nodes
    w = np.linspace(0, 1, 2001)
    ygrid = np.linspace(0, 1, len(table[0]))
    total = mass = 0.0
    for th in theta:
        rho = float(rho_s(th, 1.0, t))
        if rho <= 0:
            continue
        xE = 1 - min(1.0, t * np.cos(th / 2) ** 2)
        x = xE * (1 - w ** 2)                              # clustered at the turning point
        F = np.clip(1 - rho_s(th, 1 - x, t) / rho, 0, 1)
        lam = 2 * np.pi * rho * lam0
        j = np.clip(np.searchsorted(lams, lam) - 1, 0, len(lams) - 2)
        u = (lam - lams[j]) / (lams[j + 1] - lams[j])
        P = (1 - u) * np.interp(F, ygrid, table[j]) + u * np.interp(F, ygrid, table[j + 1])
        if factor:
            P = P * np.exp(-lam0 * x / 2)
        total += wt * rho * np.sum((P[1:] + P[:-1]) / 2 * (x[:-1] - x[1:]))
        mass += wt * rho
    return total / mass, mass


class Chain:
    def __init__(self, N, t, rng):
        self.N, self.rng = N, rng
        self.k0 = beta * N * t / 2
        k = np.arange(N - 1)
        self.power = beta * (N - k - 1) / 2 - 1
        s = 1 - k / N
        a = np.sqrt(np.clip(1 - s / t, 0, None)) if t > 0 else 0 * s
        self.r = np.r_[1.0, np.maximum(a, 1.0 / np.sqrt(beta * N * s)), 1.0]   # r_{-1}, r_0..r_{N-2}, r_{N-1}
        self.r = np.minimum(self.r, 0.999)
        self.r[0] = self.r[-1] = 1.0
        self.step = 1.6 / np.sqrt(beta * N * (s + t))

    def log_i0(self, z):
        return np.log(i0e(z)) + z

    def sweep(self, times):
        r, N = self.r, self.N
        for _ in range(times):
            for parity in (0, 1):
                i = np.arange(1 + parity, N, 2)                  # positions of r_0..r_{N-2} in self.r
                old = r[i]
                new = np.abs(old + self.step[i - 1] * self.rng.standard_normal(len(i)))
                ok = (new < 1) & (new > 0)
                safe = np.where(ok, new, 0.5)

                def logp(v):
                    return (np.log(v) + self.power[i - 1] * np.log1p(-v * v)
                            + self.log_i0(self.k0 * v * r[i - 1]) + self.log_i0(self.k0 * v * r[i + 1]))

                accept = ok & (np.log(self.rng.random(len(i))) < logp(safe) - logp(old))
                r[i] = np.where(accept, safe, old)

    def alpha(self):
        r = self.r
        psi = self.rng.vonmises(0.0, self.k0 * r[1:] * r[:-1]) if self.k0 > 0 else \
            self.rng.uniform(-np.pi, np.pi, self.N)
        return r[1:] * np.exp(1j * (np.pi + np.cumsum(psi)))


def hessenberg(alpha):
    """G_kl = -conj(alpha_l) alpha_{k-1} prod_{j=k}^{l-1} rho_j (k <= l), G_{l+1,l} = rho_l, alpha_{-1} = -1."""
    N = len(alpha)
    rho = np.sqrt(np.clip(1 - np.abs(alpha) ** 2, 0, None))
    prev = np.r_[-1.0 + 0j, alpha[:-1]]
    G = np.zeros((N, N), complex)
    for k in range(N):
        prods = np.r_[1.0, np.cumprod(rho[k:N - 1])]
        G[k, k:] = -np.conj(alpha[k:]) * prev[k] * prods
    G[np.arange(1, N), np.arange(N - 1)] = rho[:-1]
    return G


def measure(N, t, lam0s, samples, rng):
    chain = Chain(N, t, rng)
    chain.sweep(1500)
    nn = np.arange(N) / N
    vals = {l: [] for l in lam0s}
    for _ in range(samples):
        chain.sweep(15)
        ev, V = np.linalg.eig(hessenberg(chain.alpha()))
        C = V * np.linalg.solve(V, np.eye(N)[:, 0])          # C[n, j] = <e_n, P_j e_0>
        for l in lam0s:
            x = 1 - l / N
            K = (1 - x) / (1 - x * ev[:, None] * np.conj(ev)[None, :])
            vals[l].append(np.real(nn @ np.einsum("nj,nj->n", C @ K, np.conj(C))))
    return {l: (np.mean(v), np.std(v, ddof=1) / np.sqrt(len(v))) for l, v in vals.items()}


if __name__ == "__main__":
    t0 = time.time()
    lams = np.r_[0.02, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.6, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0]
    un.beta, un.rng = beta, np.random.default_rng(31)
    table = [un.y_law(lam, grid=1000, draws=3000) for lam in lams]
    rng = np.random.default_rng(32)
    for t in (0.0, 0.5, 2.0):
        preds = {}
        for l in (1.0, 4.0):
            p, mass = prediction(t, l, lams, table)
            bare, _ = prediction(t, l, lams, table, factor=False)
            preds[l] = p
            print("t %.1f lam0 %g predicted %.5f (without the factor %.5f, mass %.4f)" % (t, l, p, bare, mass), flush=True)
        for N, samples in ((100, 1200), (200, 500), (400, 120)):
            out = measure(N, t, (1.0, 4.0), samples, rng)
            for l in (1.0, 4.0):
                print("t %.1f lam0 %g N %d measured %.5f +- %.5f difference %+.5f (%.0f s)"
                      % (t, l, N, out[l][0], out[l][1], out[l][0] - preds[l], time.time() - t0), flush=True)
