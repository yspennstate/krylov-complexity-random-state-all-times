"""Random tridiagonal Gaussian beta matrices, exact time averages.  gbar_N(lambda) = lambda int e^{-lambda tau}
K(N tau)/N dtau = sum_{jk} a_jk lambda^2 / (lambda^2 + N^2 (E_j - E_k)^2).  Claim: gbar(lambda) = c + 0*lambda + ...
with c_H = 0.341117, 0.403371, 0.445593 for beta = 1, 2, 4."""
import numpy as np
from scipy.linalg import eigh_tridiagonal


def run(beta, N, draws, lams, seed=5):
    rng = np.random.default_rng(seed)
    pos = np.arange(N) / N
    out = np.zeros((draws, len(lams) + 1))
    for d in range(draws):
        a = rng.normal(0, np.sqrt(2 / (beta * N)), N)
        b = np.sqrt(rng.chisquare(beta * (N - 1 - np.arange(N - 1))) / (beta * N))
        e, U = eigh_tridiagonal(a, b)
        X = (U.T * pos) @ U
        A = np.outer(U[0], U[0]) * X
        out[d, 0] = np.trace(A)
        gap = N * (e[:, None] - e[None, :])
        for i, lam in enumerate(lams):
            out[d, i + 1] = np.sum(A * (lam * lam / (lam * lam + gap * gap)))
    return out.mean(0), out.std(0) / np.sqrt(draws)


if __name__ == "__main__":
    lams = (0.125, 0.25, 0.5, 1.0)
    for beta, c in ((1, 0.341117), (2, 0.403371), (4, 0.445593)):
        for N, draws in ((400, 200), (1200, 30)):
            m, e = run(beta, N, draws, lams)
            diff = m[1:] - m[0]
            print("beta %d N %4d  late %.5f (+-%.5f, limit %.5f)  gbar(l) - late at l=%s: %s" % (
                beta, N, m[0], e[0], c, lams, np.round(diff, 5)))
