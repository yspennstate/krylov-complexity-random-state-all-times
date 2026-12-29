"""Is the long-time profile of a random state the same law for every rigid spectrum, in the coordinate F?

F_j(n) is the plain average over weight samples of the mass of eigenvector j on the first n Krylov sites (the share of
the density of states carried by the chain up to n). The statistic is the mean of F under the weighted profile,
    m = E sum_j w_j sum_n F_j(n) |<K_n, e_j>|^2 ,
and the conjecture is m -> c_beta (0.303146, 0.376186), the circular constant. Plain averaging over j gives 1/2.
"""
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal, hessenberg

C = {1: 0.303146, 2: 0.376186, 4: 0.428872}


def weights(N, beta, rng):
    g = rng.gamma(beta / 2, size=N)
    return g / g.sum()


def chain(E, w):
    """Tridiagonal form of diag(E) started at sqrt(w)."""
    v = np.sqrt(w)
    v[0] -= 1.0
    vv = v @ v
    H = np.diag(E)
    Hv = E * v
    k = 2.0 / vv
    H = H - k * np.outer(v, Hv) - k * np.outer(Hv, v) + k * k * (v @ Hv) * np.outer(v, v)
    T = hessenberg(H, check_finite=False, overwrite_a=True)
    return np.diag(T).copy(), np.abs(np.diag(T, -1))


def grid(N):
    return (np.arange(N) + 0.5) / N


def quantiles(N, cdf, lo, hi):
    x = np.linspace(lo, hi, 20001)
    return np.interp(grid(N), cdf(x), x)


def sample(kind, N, beta, rng):
    """Diagonal and off-diagonal of the chain."""
    if kind == "gaussian":
        a = rng.standard_normal(N) * np.sqrt(2 / (beta * N))
        b = np.sqrt(rng.chisquare(beta * np.arange(N - 1, 0, -1)) / (beta * N))
        return a, b
    if kind == "jacobi":
        def mat(m):
            x = rng.standard_normal((N, m))
            if beta == 2:
                x = x + 1j * rng.standard_normal((N, m))
            return x
        X, Y = mat(2 * N), mat(N)
        A = X @ X.conj().T
        L = np.linalg.cholesky(A + Y @ Y.conj().T)
        Li = np.linalg.inv(L)
        E = np.linalg.eigvalsh(Li @ A @ Li.conj().T)
        return chain(E, weights(N, beta, rng))
    if kind == "picket":
        E = 2 * grid(N) - 1
    elif kind == "uneven":          # density proportional to 1 + 8 E^2
        E = quantiles(N, lambda x: 0.5 + (x + 8 * x ** 3 / 3) / (2 * (1 + 8 / 3)), -1, 1)
    elif kind == "twobands":
        u = grid(N)
        E = np.where(u < 0.5, -1 + u, u)
    elif kind == "poisson":
        E = np.sort(rng.uniform(-1, 1, N))
    else:
        raise ValueError(kind)
    return chain(E, weights(N, beta, rng))


def run(kind, N, beta, R, seed):
    rng = np.random.default_rng(seed)
    F = np.zeros((N, N))
    for _ in range(R):
        a, b = sample(kind, N, beta, rng)
        S = eigh_tridiagonal(a, b)[1]
        F += S ** 2
    F /= R
    if kind in ("gaussian", "jacobi", "poisson"):          # random spectrum: also average over neighbouring ranks
        h = 3
        c = np.cumsum(np.pad(F, ((0, 0), (h + 1, h)), mode="edge"), axis=1)
        F = (c[:, 2 * h + 1:] - c[:, :-2 * h - 1]) / (2 * h + 1)
    mid = np.cumsum(F, axis=0) - F / 2
    out = np.empty(R)
    for i in range(R):
        a, b = sample(kind, N, beta, rng)
        S2 = eigh_tridiagonal(a, b)[1] ** 2
        out[i] = np.sum(S2[0] * np.sum(mid * S2, axis=0))
    return out.mean(), out.std() / np.sqrt(R)


if __name__ == "__main__":
    kinds = sys.argv[1].split(",")
    for kind in kinds:
        for beta in (1, 2):
            row = []
            for N, R in ((100, 300), (200, 160), (400, 60)):
                m, se = run(kind, N, beta, R, 7)
                row.append(f"N={N}: {m:.4f}({se:.4f})")
            print(f"{kind:9s} beta={beta}  c={C[beta]:.4f}  " + "  ".join(row), flush=True)
