"""Quantum walk on a tree at an exponential time = a mixture over energies of classical walks moving away from the root.

m_v = resolvent of the branch at v; at v the walker stops with probability eta/(eta + sum t^2 Im m_w), otherwise it
moves to the child w with probability proportional to t_vw^2 Im m_w. Check: eta |G(o,v)|^2 = Im m_o * P(stop at v).
"""
import numpy as np

rng = np.random.default_rng(3)
n = 40
parent = [-1] + [int(rng.integers(0, v)) for v in range(1, n)]
t = np.r_[0.0, rng.uniform(0.3, 1.5, n - 1)]
a = rng.normal(0, 1.0, n)
H = np.diag(a)
for v in range(1, n):
    H[v, parent[v]] = H[parent[v], v] = t[v]

worst = 0.0
for E, eta in ((0.3, 0.05), (-1.1, 0.4), (2.0, 0.01)):
    z = E + 1j * eta
    m = np.zeros(n, dtype=complex)
    below = np.zeros(n, dtype=complex)
    flux = np.zeros(n)
    for v in range(n - 1, -1, -1):          # children carry larger labels
        m[v] = 1.0 / (a[v] - z - below[v])
        if v:
            below[parent[v]] += t[v] ** 2 * m[v]
            flux[parent[v]] += t[v] ** 2 * m[v].imag
    reach = np.zeros(n)
    reach[0] = 1.0
    for v in range(1, n):
        p = parent[v]
        reach[v] = reach[p] * t[v] ** 2 * m[v].imag / (eta + flux[p])
    stop = reach * eta / (eta + flux)
    G = np.linalg.solve(H - z * np.eye(n), np.eye(n)[0])
    worst = max(worst, np.abs(eta * np.abs(G) ** 2 - m[0].imag * stop).max())
    print("E %+.2f eta %.2f: total stopping probability %.15f" % (E, eta, stop.sum()))
print("largest difference %.2e" % worst)
