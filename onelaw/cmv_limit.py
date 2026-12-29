"""Mean position of the CMV walker for the Gross-Witten-Wadia ensemble, t = 0, 0.5, 2, against the Hamiltonian form of
the law (gww.prediction with factor=False). Uses the exact identity of cmv_check.py."""
import time

import numpy as np

import gww
import universality as un


def walker_mean(alpha, x, theta):
    N = len(alpha)
    z = np.sqrt(x) * np.exp(1j * theta)
    h = np.empty((N, len(theta)), complex)
    h[-1] = z * alpha[-1]
    ca = np.conj(alpha)
    for k in range(N - 2, -1, -1):
        h[k] = z * (alpha[k] + h[k + 1]) / (1 + ca[k] * h[k + 1])
    a2 = np.abs(h) ** 2
    p = (1 - x) / (1 - a2)
    S = np.ones_like(p)
    np.cumprod(1 - p[:-1], axis=0, out=S[1:])
    ReF = np.real((1 + h[0]) / (1 - h[0]))
    n = np.arange(N)
    weight = np.where(n % 2 == 1, x ** (-(n - 1) / 2), x ** (-n / 2))[:, None] * p * S
    weight[::2] *= a2[::2]
    return (n[:, None] * weight * ReF).sum(axis=0).mean() / N, weight.sum(axis=0) @ ReF / len(theta)


if __name__ == "__main__":
    t0 = time.time()
    lams = np.r_[0.02, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.6, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0]
    un.beta, un.rng = gww.beta, np.random.default_rng(31)
    table = [un.y_law(lam, grid=1000, draws=3000) for lam in lams]
    rng = np.random.default_rng(41)
    for t in (0.0, 0.5, 2.0):
        preds = {l: gww.prediction(t, l, lams, table, factor=False)[0] for l in (1.0, 4.0)}
        for N, samples in ((200, 300), (800, 80)):
            chain = gww.Chain(N, t, rng) if t > 0 else None
            if chain:
                chain.sweep(1500)
            values = {l: [] for l in (1.0, 4.0)}
            mass = {l: [] for l in (1.0, 4.0)}
            for _ in range(samples):
                if chain:
                    chain.sweep(8)
                    alpha = chain.alpha()
                else:                                       # circular ensemble: independent coefficients
                    b = gww.beta * (N - 1 - np.arange(N)) / 2
                    r2 = np.ones(N)
                    r2[:-1] = rng.beta(1.0, b[:-1])
                    alpha = np.sqrt(r2) * np.exp(2j * np.pi * rng.random(N))
                theta = (np.arange(96) + rng.random()) * 2 * np.pi / 96
                for l in (1.0, 4.0):
                    m, total = walker_mean(alpha, 1 - l / N, theta)
                    values[l].append(m)
                    mass[l].append(total + l / N)
            for l in (1.0, 4.0):                       # total probability is exactly 1 in expectation: ratio estimator
                v, w = np.array(values[l]), np.array(mass[l])
                est = v.mean() / w.mean()
                err = np.std(v - est * w, ddof=1) / np.sqrt(len(v)) / w.mean()
                print("t %.1f lam0 %g N %d walker %.5f +- %.5f predicted %.5f (%.0f s)"
                      % (t, l, N, est, err, preds[l], time.time() - t0), flush=True)
