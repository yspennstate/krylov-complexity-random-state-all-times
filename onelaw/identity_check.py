"""The two exact identities against direct time evolution, for arbitrary (non random-matrix) chains.
Jacobi:  2 eta int e^{-2 eta t} |c_t(n)|^2 dt = int (Im m_0 / pi) p_n prod_{k<n}(1-p_k) dE,  p_k = eta|m_k|^2/Im m_k
Unitary: (1-x) sum_t x^t |c_t(n)|^2        = int (Re F / 2pi)  p_n prod_{k<n}(1-p_k) dth,  p_k = (1-x)/(1-|h_k|^2)"""
import numpy as np

rng = np.random.default_rng(3)


def first_success(p):
    surv = np.cumprod(np.concatenate([np.ones((1,) + p.shape[1:]), 1 - p[:-1]]), axis=0)
    return p * surv


def jacobi(N, eta):
    a = rng.uniform(-1, 1, N)
    b = rng.uniform(0.3, 1.2, N - 1)
    H = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
    ev, V = np.linalg.eigh(H)
    amp = V * V[0]                                             # c_t(n) = sum_j amp[n,j] e^{-i t ev_j}
    gap = ev[:, None] - ev[None, :]
    left = np.einsum("nj,nk,jk->n", amp, amp, (2 * eta) ** 2 / ((2 * eta) ** 2 + gap ** 2))
    # E = tan(theta) substitution for the integral over the line
    M = 200000
    th = (np.arange(M) + 0.5) / M * np.pi - np.pi / 2
    E, weight = np.tan(th), np.pi / M / np.cos(th) ** 2
    z = E + 1j * eta
    m = np.zeros((N, M), dtype=complex)
    m[N - 1] = 1 / (a[N - 1] - z)
    for k in range(N - 2, -1, -1):
        m[k] = 1 / (a[k] - z - b[k] ** 2 * m[k + 1])
    pi = first_success(eta * np.abs(m) ** 2 / m.imag)
    right = (pi * (m[0].imag / np.pi * weight)).sum(axis=1)
    return left, right, pi.sum(axis=0)


def unitary(N, x, M=4096):
    r = rng.uniform(0, 0.8, N - 1)
    al = np.concatenate([r * np.exp(2j * np.pi * rng.random(N - 1)), [np.exp(2j * np.pi * rng.random())]])
    rho = np.sqrt(np.clip(1 - np.abs(al) ** 2, 0, None))
    G = np.zeros((N, N), dtype=complex)
    for n in range(N):
        prod = 1.0
        for k in range(n, -1, -1):
            G[k, n] = -np.conj(al[n]) * (al[k - 1] if k else -1.0) * prod
            if k:
                prod *= rho[k - 1]
        if n + 1 < N:
            G[n + 1, n] = rho[n]
    psi = np.zeros(N, dtype=complex)
    psi[0] = 1
    left = np.zeros(N)
    w = 1 - x
    while w > 1e-16:
        left += w * np.abs(psi) ** 2
        psi = G @ psi
        w *= x
    z = np.sqrt(x) * np.exp(2j * np.pi * (np.arange(M) + 0.5) / M)
    h = np.zeros((N, M), dtype=complex)
    h[N - 1] = z * al[N - 1]
    for k in range(N - 2, -1, -1):
        h[k] = z * (al[k] + h[k + 1]) / (1 + np.conj(al[k]) * h[k + 1])
    pi = first_success((1 - x) / (1 - np.abs(h) ** 2))
    ReF = ((1 + h[0]) / (1 - h[0])).real
    right = (pi * ReF).mean(axis=1)
    return left, right, pi.sum(axis=0)


if __name__ == "__main__":
    for N, eta in ((2, 0.3), (7, 0.2), (30, 0.1)):
        left, right, tot = jacobi(N, eta)
        print("Jacobi  N=%-3d eta=%.2f  max |difference| %.2e   sum of left %.12f   sum of p prod in [%.12f, %.12f]"
              % (N, eta, np.abs(left - right).max(), left.sum(), tot.min(), tot.max()))
    for N, x in ((2, 0.8), (7, 0.9), (30, 0.95)):
        left, right, tot = unitary(N, x)
        print("unitary N=%-3d x=%.2f    max |difference| %.2e   sum of left %.12f   sum of p prod in [%.12f, %.12f]"
              % (N, x, np.abs(left - right).max(), left.sum(), tot.min(), tot.max()))
