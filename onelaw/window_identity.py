"""Range B of the proof below the transition: W_a - I = sum (u G + v conj G) up to a small error, for any small
slowly varying coefficients at the critical weight. Also shows the size of the error without the phase U_k."""
import numpy as np

t, theta, N, n = 0.5, 2.0, 200000, 4000
z = np.exp(1j * theta)
kappa = np.sin(theta) / (2 * (1 - np.cos(theta)))
rng = np.random.default_rng(7)
E12, E21, I, sz = np.array([[0, 1], [0, 0]]), np.array([[0, 0], [1, 0]]), np.eye(2), np.diag([1, -1])
for size in (0.04, 0.02, 0.01):
    step = size * 0.004
    path = size * np.exp(0.7j) + np.cumsum(step * (rng.standard_normal(n + 2) + 1j * rng.standard_normal(n + 2)))
    alpha = lambda k: path[k + 1]                               # k = -1 .. n
    s = t + (n / 2 - np.arange(n)) / N
    for phase in (kappa, 0.0):
        M, angle, total = np.eye(2, dtype=complex), 0.0, np.zeros((2, 2), complex)
        b = n - 1
        for k in range(b, -1, -1):
            a = alpha(k)
            U = np.diag([np.exp(1j * phase * angle), np.exp(-1j * phase * angle)])
            d = 1 / (s[k] - t * np.cos(theta))
            u = d * U @ (z ** (-(b - k)) * E12) @ M
            v = d * U @ (z ** (b - k) * E21) @ M
            G = s[k] * a / (1 - abs(a) ** 2) - t / 2 * (alpha(k - 1) + alpha(k + 1))
            total += u * G + v * np.conj(G)
            F = a * z ** (-(b - k)) * E12 + np.conj(a) * z ** (b - k) * E21
            M = (I + F) @ M / np.sqrt(1 - abs(a) ** 2)
            angle += abs(a) ** 2
        W = np.diag([np.exp(1j * phase * angle), np.exp(-1j * phase * angle)]) @ M
        r = np.abs(path[1:-1])
        print("size %.2f, phase %s: |W-I| %.4f  |W-I-sum| %.4f   sum r^2 %.3f  sum r^3 %.4f  sum r|da| %.4f  max r %.3f"
              % (size, "kappa" if phase else "zero ", np.linalg.norm(W - I), np.linalg.norm(W - I - total),
                 (r ** 2).sum(), (r ** 3).sum(), (r[:-1] * np.abs(np.diff(path[1:-1]))).sum(), r.max()))
