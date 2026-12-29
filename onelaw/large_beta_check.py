"""Numerical test of the inequalities behind the large beta peak. With y = Q/(1+Q), w_m = E y^m solves
    mu w_m' = -mu m w_m + kap m^2 (w_{m+1} - 2 w_m + w_{m-1}),   w_0 = 1,   w_m(0+) = 1,   kap = 2/beta.
Claimed: e^(-m mu) <= w_m <= e^(-m mu) + kap m^2 mu;  z2 = E(1-y)^2 <= mu^2/(1-kap);
mu - mu^2/(2 (1-kap)) <= z1 = E(1-y) <= mu.
Implicit midpoint in s = log mu, cut at m = M with w_{M+1} = w_M (small memory, a few seconds)."""
import numpy as np
from scipy.linalg import solve_banded

M = 1500


def solve(kap, mu_end, steps=4000, mu0=1e-5):
    m = np.arange(1, M + 1, dtype=float)
    s = np.linspace(np.log(mu0), np.log(mu_end), steps + 1)
    w = 1.0 - m * mu0                      # w_m near 0: 1 - m mu + ...
    w = np.clip(w, 0, 1)
    worst = {"lower": 0.0, "upper": 0.0, "z2": 0.0, "z1lo": 0.0, "z1up": 0.0}
    out = []
    for k in range(steps):
        h = s[k + 1] - s[k]
        mu = np.exp(0.5 * (s[k] + s[k + 1]))
        d = -mu * m - 2 * kap * m * m
        d[-1] += kap * m[-1] ** 2
        up = kap * m[:-1] ** 2
        lo = kap * m[1:] ** 2
        Aw = d * w
        Aw[:-1] += up * w[1:]
        Aw[1:] += lo * w[:-1]
        Aw[0] += kap
        rhs = w + 0.5 * h * Aw
        rhs[0] += 0.5 * h * kap
        ab = np.zeros((3, M))
        ab[0, 1:] = -0.5 * h * up
        ab[1] = 1 - 0.5 * h * d
        ab[2, :-1] = -0.5 * h * lo
        w = solve_banded((1, 1), ab, rhs)
        x = np.exp(s[k + 1])
        if x > 1e-3 and k % 20 == 0:
            j = np.arange(1, 9)
            base = np.exp(-j * x)
            z1, z2 = 1 - w[0], 1 - 2 * w[0] + w[1]
            worst["lower"] = max(worst["lower"], float(np.max(base - w[:8])))
            worst["upper"] = max(worst["upper"], float(np.max(w[:8] - base - kap * j * j * x)))
            worst["z2"] = max(worst["z2"], (z2 - x * x / (1 - kap)) / (x * x))
            worst["z1lo"] = max(worst["z1lo"], (x - x * x / (2 * (1 - kap)) - z1) / x)
            worst["z1up"] = max(worst["z1up"], (z1 - x) / x)
            out.append((x, z1 / x, z2 / x ** 2))
    return worst, out


if __name__ == "__main__":
    for beta in (5, 8, 20, 100):
        worst, out = solve(2.0 / beta, 3.0)
        print("beta %-4d largest violation: " % beta + "  ".join("%s %.1e" % kv for kv in worst.items()), flush=True)
    th = (np.arange(20000) + 0.5) * np.pi / 20000

    def g0(tau):
        u = np.mod(tau / (2 * np.sin(th)), 2.0)
        tri = np.where(u < 1, u, 2 - u)
        return float(np.sum(np.sin(th) ** 4 * (1 - (1 - tri) ** 2)) * (2 / np.pi) * (np.pi / 20000))

    taus = np.linspace(0, 12, 1201)
    vals = [g0(t) for t in taus]
    k = int(np.argmax(vals))
    print("Gaussian without noise: g(2) = %.5f, largest value %.5f at tau = %.2f, late average 0.5" % (g0(2.0), vals[k], taus[k]))
