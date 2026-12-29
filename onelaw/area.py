"""Limit Krylov curve g_beta of the circular ensembles through Laguerre modes of the diffusion.

With w = mu Q / kappa (kappa = 2/beta) the density of w is e^{-w} sum a_n L_n, and E[Z; w] = e^{-w} sum b_n L_n, where
Z_mu = int_0^mu exp(-int_nu^mu (1+Q)) dnu and  gbar(lambda) = lambda int e^{-lambda t} g(t) dt = b_0(lambda)/lambda.
   mu a' = A a + mu D a,            mu b' = B b + mu (a - diag(n+1) b),
both tridiagonal, a(0) = (-beta/2)_n / n!, b(0) = 0.  So a = sum a_k mu^k, b = sum b_k mu^k with
   (k - A) a_k = D a_{k-1},         (k - B) b_k = a_{k-1} - diag(n+1) b_{k-1},
and gbar(lambda) = c + area*lambda + ...,  c = (b_1)_0 = late value,  area = (b_2)_0 = int_0^inf (g - c)."""
import numpy as np
from scipy.linalg import solve_banded


def terms(beta, M, K):
    kap = 2.0 / beta
    n = np.arange(M, dtype=float)

    def solve(k, lower, diag, upper, rhs):
        ab = np.zeros((3, M))
        ab[0, 1:] = -upper[:-1]
        ab[1] = k - diag
        ab[2, :-1] = -lower[1:]
        return solve_banded((1, 1), ab, rhs)

    A = (n * (kap * (n - 1) - 1), n - 2 * kap * n * n, kap * n * (n + 1))
    B = (n * (kap * n - 1), n - kap * (2 * n * n + 2 * n + 1), kap * (n + 1) ** 2)
    a = np.ones(M)
    a[1:] = np.cumprod((n[1:] - 1 - beta / 2) / n[1:])
    b = np.zeros(M)
    out = []
    for k in range(1, K + 1):
        b = solve(k, *B, a - (n + 1) * b)
        a = solve(k, *A, -n * a)
        out.append(b[0])
    return out


if __name__ == "__main__":
    for beta in (0.05, 0.2, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
        rows = [terms(beta, M, 2) for M in (2000, 20000, 200000)]
        c, area = rows[-1]
        print("beta %-5g late %.10f area %+.10f   changes with size: %.1e %.1e   late/(pi^2 beta/12) %.4f" % (
            beta, c, area, abs(rows[2][0] - rows[1][0]), abs(rows[2][1] - rows[1][1]), c / (np.pi ** 2 * beta / 12)))
