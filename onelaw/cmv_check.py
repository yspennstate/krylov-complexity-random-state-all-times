"""Position of the walker on the two-sided (CMV) chain of a unitary, at a geometric time.

Claimed, exact for every unitary with a cyclic vector: with z = sqrt(x) e^{i theta}, h_n = z f_n(z),
p_n = (1-x)/(1-|h_n|^2), S_n = prod_{j<n}(1-p_j),
  P(site 2k-1) = x^{1-k} int Re F p_{2k-1} S_{2k-1} dtheta/2pi,
  P(site 2k)   = x^{-k}  int Re F |h_{2k}|^2 p_{2k} S_{2k} dtheta/2pi   (+ 1-x at site 0).
Left side: the CMV matrix L M built from the same coefficients, evolved directly."""
import numpy as np

rng = np.random.default_rng(3)


def cmv(alpha):
    """C = L M with L = Theta_0 + Theta_2 + ..., M = 1 + Theta_1 + Theta_3 + ...; |alpha_{N-1}| = 1."""
    N = len(alpha)
    L, M = np.eye(N, dtype=complex), np.eye(N, dtype=complex)
    for n, a in enumerate(alpha):
        A = L if n % 2 == 0 else M
        if n == N - 1:
            A[n, n] = np.conj(a)
        else:
            r = np.sqrt(1 - abs(a) ** 2)
            A[n:n + 2, n:n + 2] = [[np.conj(a), r], [r, -a]]
    return L @ M


worst = 0.0
for trial in range(12):
    N = int(rng.integers(5, 12))
    alpha = np.sqrt(rng.random(N)) * 0.9 * np.exp(2j * np.pi * rng.random(N))
    alpha[-1] = np.exp(2j * np.pi * rng.random())
    x = float(rng.uniform(0.3, 0.8))
    U = cmv(alpha)
    T = int(np.ceil(np.log(1e-15) / np.log(x)))
    for matrix, name in ((U, "C"), (U.T, "C^T")):
        v = np.zeros(N, complex)
        v[0] = 1
        left = np.zeros(N)
        for t in range(T):
            left += (1 - x) * x ** t * np.abs(v) ** 2
            v = matrix @ v
        theta = (np.arange(4096) + 0.5) * 2 * np.pi / 4096
        z = np.sqrt(x) * np.exp(1j * theta)
        h = np.empty((N, len(theta)), complex)
        h[-1] = z * alpha[-1]
        for k in range(N - 2, -1, -1):
            h[k] = z * (alpha[k] + h[k + 1]) / (1 + np.conj(alpha[k]) * h[k + 1])
        p = (1 - x) / (1 - np.abs(h) ** 2)
        S = np.ones_like(p)
        S[1:] = np.cumprod(1 - p[:-1], axis=0)
        ReF = np.real((1 + h[0]) / (1 - h[0]))
        right = np.empty(N)
        for n in range(N):
            if n % 2:
                right[n] = x ** (-(n - 1) / 2) * np.mean(ReF * p[n] * S[n])
            else:
                right[n] = x ** (-n / 2) * np.mean(ReF * np.abs(h[n]) ** 2 * p[n] * S[n])
        right[0] += 1 - x
        err = np.abs(left - right).max()
        if name == "C":
            worst = max(worst, err)
        if trial < 3:
            print("N %d x %.3f %-3s largest difference %.1e, left total %.12f right total %.12f"
                  % (N, x, name, err, left.sum(), right.sum()))
print("largest difference over 12 matrices (C): %.1e" % worst)
