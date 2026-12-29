"""Does the curve change if the start state has equal weight on every eigenvector (maximally entangled state)
instead of being random? Same spectra, both states, exact diagonalisation."""
import time

import numpy as np
from scipy.linalg import eigh_tridiagonal, hessenberg

rng = np.random.default_rng(7)


def spectrum(N, beta):
    d = rng.standard_normal(N) * np.sqrt(2.0 / (beta * N))
    off = np.sqrt(rng.chisquare(beta * (N - 1 - np.arange(N - 1))) / (beta * N))
    ev, V = eigh_tridiagonal(d, off)
    return ev, V[0] ** 2


def chain_vectors(ev, w):
    """Eigenvectors in the Krylov basis of the state with weights w: column j belongs to ev[j]."""
    v = np.sqrt(w)
    r = v.copy()
    r[0] -= 1.0
    Q = np.eye(len(ev)) - 2.0 * np.outer(r, r) / (r @ r)      # Q e_0 = v
    T, Z = hessenberg((Q * ev) @ Q, calc_q=True)             # Z leaves e_0 fixed
    return Z.T @ Q


if __name__ == "__main__":
    start = time.time()
    lam0s = [1.0, 2.0, 4.0, 8.0]
    for beta in (2, 1):
        for N, S in ((100, 1000), (400, 60)):
            res = {name: np.zeros((len(lam0s), S)) for name in ("random", "equal")}
            n = np.arange(N, dtype=float)
            for s in range(S):
                ev, w = spectrum(N, beta)
                gap2 = (ev[:, None] - ev[None, :]) ** 2
                for name, weights in (("random", w / w.sum()), ("equal", np.full(N, 1.0 / N))):
                    C = chain_vectors(ev, weights)
                    q0 = C[0]
                    assert abs(np.sum(q0 ** 2 * ev) - np.sum(weights * ev)) < 1e-10
                    M = (C.T * n) @ C * np.outer(q0, q0) / N
                    for i, lam0 in enumerate(lam0s):
                        r2 = (lam0 / N) ** 2
                        res[name][i, s] = np.sum(M * (r2 / (r2 + gap2)))
            for name in res:
                print("beta", beta, "N=%-4d %-7s" % (N, name), "  ".join("%.6f" % v for v in res[name].mean(axis=1)),
                      "  se<=%.6f" % (res[name].std(axis=1).max() / np.sqrt(S)), " (%.0f s)" % (time.time() - start),
                      flush=True)
