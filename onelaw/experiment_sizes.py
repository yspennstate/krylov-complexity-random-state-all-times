"""Small coined quantum walks with random coins: how close is the measured mean position to the limit law,
and how much does it vary from one circuit to the next? Exact for each circuit (eigendecomposition)."""
import numpy as np

BETA = 2
LIMIT = {1.0: 0.3642, 4.0: 0.2724}            # lim E Z / N at t = 0 (Theorem on the two-sided chain)


def cmv(alpha):
    N = len(alpha)
    rho = np.sqrt(np.clip(1 - np.abs(alpha) ** 2, 0, None))
    L, M = np.eye(N, dtype=complex), np.eye(N, dtype=complex)
    for k in range(N):
        target = L if k % 2 == 0 else M
        if k < N - 1:
            target[k:k + 2, k:k + 2] = [[np.conj(alpha[k]), rho[k]], [rho[k], -alpha[k]]]
        else:
            target[k, k] = np.conj(alpha[k])
    return L @ M


def site_law(U, x):
    """P(Z = n) for a geometric time T, P(T = s) = (1 - x) x^s, starting at site 0."""
    w, V = np.linalg.eig(U)
    V = np.linalg.qr(V)[0] if np.abs(V.conj().T @ V - np.eye(len(w))).max() > 1e-8 else V
    w = np.diag(V.conj().T @ U @ V)
    C = V * V[0].conj()                        # amplitude at site n is sum_j C[n, j] w_j^s
    K = (1 - x) / (1 - x * np.outer(w, w.conj()))
    return np.real(np.einsum("nj,jl,nl->n", C, K, C.conj()))


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    print("sites  lambda0  mean steps  circuits  <Z>/N     st.err   spread per circuit  limit")
    for N, R in ((16, 4000), (32, 2000), (64, 600), (128, 150)):
        for lam in (1.0, 4.0):
            x = 1 - lam / N
            vals = []
            for _ in range(R):
                b = BETA * (N - 1 - np.arange(N)) / 2
                r2 = np.ones(N)
                r2[:-1] = rng.beta(1.0, b[:-1])
                alpha = np.sqrt(r2) * np.exp(2j * np.pi * rng.random(N))
                p = site_law(cmv(alpha), x)
                assert abs(p.sum() - 1) < 1e-8
                vals.append(np.arange(N) @ p / N)
            v = np.array(vals)
            print("%5d  %7g  %10.1f  %8d  %.4f   %.4f   %.4f              %.4f"
                  % (N, lam, x / (1 - x), R, v.mean(), v.std(ddof=1) / np.sqrt(R), v.std(ddof=1), LIMIT[lam]), flush=True)
