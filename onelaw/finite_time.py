"""E K(t) for the circular beta ensemble with Dirichlet weights, from the Hessenberg (GGT) form of Killip-Nenciu.
Question: is E K(t) equal to its plateau for every t >= N when beta = 2?"""
import sys

import numpy as np

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 5)


def batch(N, beta, S):
    k = np.arange(N - 1)
    r2 = rng.beta(1.0, beta * (N - 1 - k) / 2, size=(S, N - 1))
    al = np.empty((S, N), dtype=complex)
    al[:, :-1] = np.sqrt(r2) * np.exp(2j * np.pi * rng.random((S, N - 1)))
    al[:, -1] = np.exp(2j * np.pi * rng.random(S))
    rho = np.sqrt(np.clip(1 - np.abs(al) ** 2, 0, None))
    G = np.zeros((S, N, N), dtype=complex)
    for n in range(N):
        prod = np.ones(S)
        for k in range(n, -1, -1):
            prev = al[:, k - 1] if k > 0 else -1.0
            G[:, k, n] = -np.conj(al[:, n]) * prev * prod
            if k > 0:
                prod = prod * rho[:, k - 1]
        if n + 1 < N:
            G[:, n + 1, n] = rho[:, n]
    return G


def run(N, beta, samples, T, size=20000):
    pos = np.arange(N)
    tot = np.zeros(T + 1)
    sq = np.zeros(T + 1)
    for _ in range(samples // size):
        G = batch(N, beta, size)
        psi = np.zeros((size, N), dtype=complex)
        psi[:, 0] = 1
        for t in range(1, T + 1):
            psi = np.einsum("sij,sj->si", G, psi)
            K = (np.abs(psi) ** 2) @ pos
            tot[t] += K.sum()
            sq[t] += (K * K).sum()
    S = samples // size * size
    mean = tot / S
    return mean, np.sqrt(np.clip(sq / S - mean ** 2, 0, None) / S)


if __name__ == "__main__":
    G = batch(5, 2, 4)
    print("unitarity defect", float(np.abs(np.conj(G).transpose(0, 2, 1) @ G - np.eye(5)).max()))
    for N, S in ((2, 400000), (3, 1000000), (4, 1000000), (6, 600000)):
        mean, se = run(N, 2, S, 3 * N)
        print("N", N, "beta 2: E K(t), t=1..", 3 * N)
        print("  ", " ".join("%.4f" % m for m in mean[1:]))
        print("   se about %.4f; mean over t in [N, 3N]: %.4f" % (se[1:].max(), mean[N:].mean()))
