"""The area identity for one Hamiltonian and one start state.

K(t) = <n> on the Krylov chain of (H, psi).  lambda int e^{-lambda t} K dt - Kbar
  = sum_{a != b} c_a c_b n_ab lambda^2/(lambda^2 + (E_a-E_b)^2).
Scaled: lambda = ell/N and the difference is divided by N.  Level repulsion should make it o(ell);
independent levels should make it linear in ell.  Equal weights, so Kbar = (N-1)/2 exactly.
"""
import numpy as np

rng = np.random.default_rng(3)


def position_matrix(E, c):
    """n_ab in the eigenbasis: Lanczos on diag(E) from c, with full reorthogonalisation twice"""
    N = len(E)
    Q = np.zeros((N, N))
    Q[:, 0] = c / np.linalg.norm(c)
    for n in range(1, N):
        v = E * Q[:, n - 1]
        for _ in range(2):
            v -= Q[:, :n] @ (Q[:, :n].T @ v)
        Q[:, n] = v / np.linalg.norm(v)
    return (Q * np.arange(N)) @ Q.T


def gue(N):
    a = rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N))
    return np.linalg.eigvalsh((a + a.conj().T) / (2 * np.sqrt(N)))


def independent(N):
    """independent levels with the semicircle density"""
    u = rng.beta(1.5, 1.5, N)
    return np.sort(4 * u - 2)


def run(levels, N, samples, ells, taus):
    area = np.zeros(len(ells))
    curve = np.zeros(len(taus))
    for _ in range(samples):
        E = levels(N)
        c = np.full(N, N ** -0.5)
        n = position_matrix(E, c)
        W = c[:, None] * c[None, :] * n
        diag = np.trace(W)
        assert abs(diag - (N - 1) / 2) < 1e-6 * N
        om2 = (E[:, None] - E[None, :]) ** 2
        for i, ell in enumerate(ells):
            lam = ell / N
            area[i] += (np.sum(W * lam ** 2 / (lam ** 2 + om2)) - diag) / N
        for i, tau in enumerate(taus):
            ph = np.exp(1j * E * tau * N)
            curve[i] += np.real(np.conj(ph) @ (W @ ph)) / N
    return area / samples, curve / samples


if __name__ == "__main__":
    ells = [0.0625, 0.125, 0.25, 0.5, 1.0]
    taus = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 6.0]
    for name, levels in (("GUE", gue), ("independent", independent)):
        for N in (100, 200, 400):
            a, k = run(levels, N, 12, ells, taus)
            print(name, "N", N)
            print("   area/ell   " + "  ".join("ell=%g: %+.5f" % (l, x / l) for l, x in zip(ells, a)))
            print("   K(tau N)/N " + "  ".join("%g: %.4f" % (t, x) for t, x in zip(taus, k)), flush=True)
