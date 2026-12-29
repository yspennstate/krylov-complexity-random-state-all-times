"""Two tests of the beta-Jacobi statement, x in (-2, 2).

(a) Far side of the cut: Y' = 1/(mu/2 + (1-alpha)/(2(1+alpha) mu R)), R the resolvent of a fresh tail at fixed x,
    should be Cauchy with centre and half width read off the clean periodic chain.
(b) E K/N from exact diagonalisation against the limit formula  int rho(x) E F_x^{-1}(1 - e^{-u}) mu_beta(du) dx.
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal

rng = np.random.default_rng(7)
src = open("jacobi_checks.py", encoding="utf-8").read()
exec(src[src.index("def kn"):src.index("# (1) moments")])

# (a) tail at fixed x, coefficients of the ensemble of size N seen from site m
N, A, B, x, yc, samples = 4000, 1.0, 0.5, 2 * np.cos(1.4), 0.3, 3000
mu = np.sqrt(x + 2)
for beta in (1, 2, 4):
    m = int(yc * N)
    al = kn(N, beta, A * beta * N / 2, B * beta * N / 2, samples)
    a, b = jacobi_matrix(al[2 * m:])
    d = x - a[-1]
    for n in range(len(a) - 2, -1, -1):
        d = x - a[n] - b[n] ** 2 / d
    R = 1 / d
    alpha = al[2 * m - 1]
    Y = 1 / (mu / 2 + (1 - alpha) / (2 * (1 + alpha) * mu * R))
    # clean periodic chain at level yc
    h = 2 * (1 - yc) + A + B
    e, o = (B - A) / h, -(A + B) / h
    a_p = (1 - o) * e - (1 + o) * e
    b2 = (1 - o) * (1 - e ** 2) * (1 + o)
    w = x - a_p
    Rc = (w - 1j * np.sqrt(4 * b2 - w * w)) / (2 * b2)
    Rf = 1 / (x - 2 * e - 2 * (1 - e ** 2) * (1 + o) * Rc)   # the fresh tail starts with alpha_{-1} = -1
    Yc = 1 / (mu / 2 + (1 - o) / (2 * (1 + o) * mu * Rf))
    q = np.quantile(Y, [0.25, 0.5, 0.75])
    u = 0.5 + np.arctan((Y - Yc.real) / abs(Yc.imag)) / np.pi
    ks = np.max(np.abs(np.sort(u) - (np.arange(samples) + 0.5) / samples))
    print(f"(a) beta={beta}: quartiles {np.round(q, 3)}   Cauchy {np.round(Yc.real + abs(Yc.imag) * np.array([-1, 0, 1]), 3)}"
          f"   Kolmogorov distance {ks:.3f} (5% level {1.36 / np.sqrt(samples):.3f})", flush=True)

# (b) long time complexity
def limit_value(beta, A, B, ny=400, paths=4000):
    h0 = 2 + A + B
    du = 0.005
    U = np.arange(du / 2, 14, du)
    W = np.cumsum(rng.standard_normal((paths, len(U))) * np.sqrt(du), axis=1)
    weight = np.exp(2 / np.sqrt(beta) * W - 2 / beta * U - U)
    meas = (weight / weight.sum(1, keepdims=True)).mean(0)   # mean of mu_beta on the grid U
    s = 1 - np.exp(-U)
    th = (np.arange(ny) + 0.5) * np.pi / ny
    total = mass = 0.0
    for t in th:
        S = np.sin(t)
        Q = (B - A) ** 2 + (A + B) ** 2 - 2 * (B - A) * (A + B) * np.cos(t)
        R0 = h0 ** 2 * S ** 2 - Q
        if R0 <= 0:
            continue
        rho_th = np.sqrt(R0) / (2 * np.pi * S)      # density of states per unit theta on (0, pi)
        y = (h0 - np.sqrt((1 - s) ** 2 * R0 + Q) / S) / 2
        total += rho_th * np.dot(meas, y) * np.pi / ny
        mass += rho_th * np.pi / ny
    return total / mass, mass


for A, B in ((1.0, 0.5), (0.0, 1.0), (0.0, 0.0), (3.0, 3.0)):
    for beta in (1, 2):
        lim, mass = limit_value(beta, A, B)
        line = f"(b) A={A} B={B} beta={beta}: limit {lim:.4f} (mass {mass:.4f})  "
        for N, reps in ((200, 200), (800, 40), (1600, 12)):
            vals = []
            for _ in range(reps):
                al = kn(N, beta, A * beta * N / 2 + beta / 2 - 1, B * beta * N / 2 + beta / 2 - 1, 1)
                d, e = jacobi_matrix(al)
                _, V = eigh_tridiagonal(d[:, 0], e[:, 0])
                P = V ** 2
                vals.append(np.dot(P[0], np.arange(N) @ P) / N)
            line += f" N={N}: {np.mean(vals):.4f}+-{np.std(vals) / np.sqrt(reps):.4f}"
        print(line, flush=True)
