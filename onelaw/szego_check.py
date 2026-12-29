"""Check p_n = sqrt(2/(1-alpha_{2n-1})) Re g_{2n}, g_k = e^{-ik theta/2} phi_k, for the Jacobi matrix given by the
Geronimus relations."""
import numpy as np

rng = np.random.default_rng(1)
src = open("jacobi_checks.py", encoding="utf-8").read()
exec(src[src.index("def jacobi_matrix"):src.index("# (1) moments")])

N = 12
worst = 0.0
for _ in range(500):
    al = rng.uniform(-0.6, 0.6, (2 * N - 1, 1))
    a, b = jacobi_matrix(al)
    a, b = a[:, 0], b[:, 0]
    th = rng.uniform(0.2, np.pi - 0.2)
    x, z = 2 * np.cos(th), np.exp(1j * th)
    p = [1.0, (x - a[0]) / b[0]]
    for n in range(1, N - 1):
        p.append(((x - a[n]) * p[n] - b[n - 1] * p[n - 1]) / b[n])
    phi, phis = 1.0 + 0j, 1.0 + 0j
    g = []
    for k in range(2 * N - 2):
        g.append(np.exp(-1j * k * th / 2) * phi)
        rho = np.sqrt(1 - al[k, 0] ** 2)
        phi, phis = (z * phi - al[k, 0] * phis) / rho, (phis - al[k, 0] * z * phi) / rho
    for n in range(1, 8):
        ratio = p[n] / g[2 * n].real * np.sqrt(1 - al[2 * n - 1, 0])
        worst = max(worst, abs(ratio - np.sqrt(2)))
print("500 random chains: largest deviation of the factor from sqrt 2:", worst)
