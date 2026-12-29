"""E K/N in the limit for the four chains of the table: semicircle quadrature in E, sampling with antithetic paths in
u = -log(1 - F_E), where dv/du = tau_a + 4 tau_b."""
import numpy as np

rng = np.random.default_rng(7)
du = 0.004
u = np.arange(du / 2, 12, du)
M = 24
th = np.pi * np.arange(1, M + 1) / (M + 1)
energy, weight = 2 * np.cos(th), 2 * np.sin(th) ** 2 / (M + 1)

cases = [("tau_a=8y", lambda y: 8 * y), ("tau_a=3(1-y), tau_b=2y", lambda y: 3 * (1 - y) + 8 * y)]
for name, rate_of in cases:
    total, var = 0.0, 0.0
    for E, w in zip(energy[:M // 2], weight[:M // 2]):
        xE = 1 - E * E / 4
        y = xE * (1 - np.exp(-2 * u))
        rate = rate_of(y)
        v = np.cumsum(rate * du) - rate * du / 2
        means = []
        for _ in range(20):
            B = np.cumsum(rng.standard_normal((500, len(u))) * np.sqrt(rate * du), axis=1)
            vals = []
            for sign in (1, -1):
                X = sign * B - v / 2 - u
                np.exp(X, out=X)
                vals.append((X @ y) / X.sum(1))
            means.append(((vals[0] + vals[1]) / 2).mean())
        total += 2 * w * np.mean(means)                # the energies E and -E give the same value
        var += (2 * w) ** 2 * np.var(means) / len(means)
    print(name, "limit of E K/N = %.5f +- %.5f" % (total, np.sqrt(var)), flush=True)
print("constant clock 4 (first two rows): 9/2 - 6 log 2 =", round(4.5 - 6 * np.log(2), 5))
