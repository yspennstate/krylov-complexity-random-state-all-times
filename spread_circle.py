"""Spread between single circular matrices of the mean position at a geometric time (test of Theorem 7)."""
import numpy as np

rng = np.random.default_rng(77)
lam = 4.0
for beta in (2, 1):
    for N in (100, 200, 400, 800):
        samples = 100 if N < 800 else 60
        x = np.exp(-lam / N)
        vals = np.empty(samples)
        for s in range(samples):
            k = np.arange(N - 1)
            r2 = rng.beta(1.0, beta * (N - 1 - k) / 2)
            al = np.sqrt(r2) * np.exp(2j * np.pi * rng.random(N - 1))
            rho = np.sqrt(1 - r2)
            U = np.eye(N, dtype=complex)
            for j in range(N - 1):
                a, r = al[j], rho[j]
                left, right = U[:, j].copy(), U[:, j + 1].copy()
                U[:, j] = left * np.conj(a) + right * r
                U[:, j + 1] = left * r - right * a
            U[:, N - 1] *= np.exp(2j * np.pi * rng.random())
            ev, V = np.linalg.eig(U)
            C = V * np.linalg.solve(V, np.eye(N, 1))[:, 0]
            K = (1 - x) / (1 - x * np.outer(ev, np.conj(ev)))
            P = np.einsum("nj,nj->n", C @ K, np.conj(C)).real
            vals[s] = np.arange(N) @ P / N
        sd = vals.std(ddof=1)
        print("beta %d N %4d mean %.5f std %.5f std*sqrt(N) %.4f" % (beta, N, vals.mean(), sd, sd * np.sqrt(N)), flush=True)
