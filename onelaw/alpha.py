"""q(x) = E|alpha_k|^2 * beta (N-k)/2 at k = x N, for equally spaced phases with random weights.

The circular beta-ensemble has q = 1 (up to 1/N) for every x.
"""
import numpy as np
from scipy.linalg import hessenberg


def alpha_squared(N, beta, rng):
    z = np.exp(2j * np.pi * np.arange(N) / N)
    g = rng.gamma(beta / 2, size=N)
    v = np.sqrt(g / g.sum())
    v[0] -= 1.0
    R = np.eye(N) - 2.0 / (v @ v) * np.outer(v, v)
    H = hessenberg((R * z) @ R, check_finite=False, overwrite_a=True)
    return 1.0 - np.abs(np.diag(H, -1)) ** 2


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    xs = (0.05, 0.25, 0.5, 0.75, 0.9)
    for beta in (1, 2):
        for N, R in ((100, 2000), (200, 800), (400, 250), (800, 40)):
            A = np.array([alpha_squared(N, beta, rng) for _ in range(R)])
            k = np.arange(N - 1)
            q = A * beta * (N - k) / 2
            out = []
            for x in xs:
                block = q[:, int((x - 0.04) * N):int((x + 0.04) * N)].mean(axis=1)
                out.append(f"x={x}: {block.mean():.3f}({block.std() / np.sqrt(R):.3f})")
            print(f"beta={beta} N={N:4d}  " + "  ".join(out), flush=True)
