"""Cheap measurement for gww.py. The exact identity P(X >= n) = E int Re F prod_{k<n}(1 - p_k) dtheta/2pi needs one
backward pass of the Schur algorithm, so no eigenvectors. First it is checked against the Hessenberg matrix."""
import time

import numpy as np

import gww
import universality as un


def survival(alpha, x, theta):
    """alpha: (N,); returns Re F(z) and P(X >= n)-factors prod_{k<n}(1-p_k), n = 0..N-1, for each theta."""
    N = len(alpha)
    z = np.sqrt(x) * np.exp(1j * theta)
    h = np.empty((N, len(theta)), complex)
    h[N - 1] = z * alpha[N - 1]
    ca = np.conj(alpha)
    for k in range(N - 2, -1, -1):
        h[k] = z * (alpha[k] + h[k + 1]) / (1 + ca[k] * h[k + 1])
    p = (1 - x) / (1 - np.abs(h) ** 2)
    surv = np.ones((N, len(theta)))
    np.cumprod(1 - p[:-1], axis=0, out=surv[1:])
    return np.real((1 + h[0]) / (1 - h[0])), surv


def mean_position(N, t, lam0s, samples, rng, points=96):
    chain = gww.Chain(N, t, rng)
    chain.sweep(1500)
    num = {l: np.zeros(samples) for l in lam0s}
    den = {l: np.zeros(samples) for l in lam0s}
    for i in range(samples):
        chain.sweep(8)
        alpha = chain.alpha()
        theta = (np.arange(points) + rng.random()) * 2 * np.pi / points
        for l in lam0s:
            w, surv = survival(alpha, 1 - l / N, theta)
            num[l][i] = np.mean(w * surv[1:].sum(axis=0)) / N
            den[l][i] = np.mean(w)
    out = {}
    for l in lam0s:                                 # E mean(Re F) = 1 exactly; used as a control variate
        v = num[l] - np.cov(num[l], den[l])[0, 1] / np.var(den[l], ddof=1) * (den[l] - 1)
        out[l] = (v.mean(), v.std(ddof=1) / np.sqrt(samples))
    return out


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(5)
    for t in (0.5, 2.0):                            # identity against the matrix itself, one chain of 40 sites
        chain = gww.Chain(40, t, rng)
        chain.sweep(200)
        alpha, x = chain.alpha(), 0.8
        theta = (np.arange(4096) + 0.5) * 2 * np.pi / 4096
        w, surv = survival(alpha, x, theta)
        left = np.sum(np.mean(w * surv[1:], axis=1))
        ev, V = np.linalg.eig(gww.hessenberg(alpha))
        C = V * np.linalg.solve(V, np.eye(40)[:, 0])
        K = (1 - x) / (1 - x * ev[:, None] * np.conj(ev)[None, :])
        right = np.real(np.arange(40) @ np.einsum("nj,nj->n", C @ K, np.conj(C)))
        print("t %.1f identity %.10f matrix %.10f" % (t, left, right), flush=True)

    lams = np.r_[0.02, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.6, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0, 17.0, 20.0]
    un.beta, un.rng = gww.beta, np.random.default_rng(31)
    table = [un.y_law(lam, grid=1000, draws=3000) for lam in lams]
    rng = np.random.default_rng(33)
    for t in (0.5, 2.0):
        preds = {}
        for l in (1.0, 4.0):
            preds[l], _ = gww.prediction(t, l, lams, table)
            bare, _ = gww.prediction(t, l, lams, table, factor=False)
            print("t %.1f lam0 %g predicted %.5f (without the factor %.5f)" % (t, l, preds[l], bare), flush=True)
        for N, samples in ((100, 600), (200, 400), (400, 250), (800, 100)):
            if time.time() - t0 > 100:
                break
            out = mean_position(N, t, (1.0, 4.0), samples, rng)
            for l in (1.0, 4.0):
                print("t %.1f lam0 %g N %d measured %.5f +- %.5f difference %+.5f (%.0f s)"
                      % (t, l, N, out[l][0], out[l][1], out[l][0] - preds[l], time.time() - t0), flush=True)
