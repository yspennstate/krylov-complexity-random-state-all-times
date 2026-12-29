"""Checks of the two exact facts used by the general theorem.

(1) J a Jacobi matrix, A = J - i eta on the sites >= m, G(z) = <e0,(A - z)^-1 e0>. At real E
       Im G(E) = (1 - |w|^2) / (|v|^2 |e^{2 i phi} - w|^2),   |w| < 1,
    v = C^-1 (p_m, b_m p_{m-1}) = |v| (cos phi, sin phi), det C = 1, and (1+w, i(1-w)) ~ C^-1 (R, -1),
    R the resolvent of the sites >= m at E + i eta. Any C of determinant one.
(2) |smoothed int f d sigma - smoothed int f d sigma_eta| <= eta/s + (error of Poisson smoothing of f at height s).
"""
import numpy as np

rng = np.random.default_rng(5)
worst, largest_w = 0.0, 0.0
for trial in range(2000):
    N = int(rng.integers(6, 60))
    m = int(rng.integers(1, N - 1))
    a = rng.normal(0, 0.3, N)
    b = np.r_[0.0, rng.uniform(0.5, 1.5, N - 1)]
    E, eta = rng.uniform(-2, 2), 10 ** rng.uniform(-3, 0)
    J = np.diag(a) + np.diag(b[1:], 1) + np.diag(b[1:], -1)
    Pi = np.diag((np.arange(N) >= m).astype(float))
    G = np.linalg.solve(J - 1j * eta * Pi - E * np.eye(N), np.eye(N)[0])[0]
    p = [1.0, (E - a[0]) / b[1]]
    for n in range(1, m):
        p.append(((E - a[n]) * p[n] - b[n] * p[n - 1]) / b[n + 1])
    Psi = np.array([p[m], b[m] * p[m - 1]])
    R = np.linalg.solve(J[m:, m:] - (E + 1j * eta) * np.eye(N - m), np.eye(N - m)[0])[0]
    C = rng.normal(size=(2, 2))
    if np.linalg.det(C) < 0:
        C[:, 1] *= -1
    C /= np.sqrt(np.linalg.det(C))
    x, y = np.linalg.solve(C, np.array([R, -1.0]))
    r = y / x
    w = (1j - r) / (1j + r)
    v = np.linalg.solve(C, Psi)
    z = np.exp(2j * np.arctan2(v[1], v[0]))
    formula = (1 - abs(w) ** 2) / (np.dot(v, v) * abs(z - w) ** 2)
    worst = max(worst, abs(formula / G.imag - 1))
    largest_w = max(largest_w, abs(w))
print(f"(1) 2000 random chains: largest relative error {worst:.1e}, largest |w| {largest_w:.6f}")

# (2) Gaussian chain, beta = 1
N = 400
a = rng.normal(0, np.sqrt(2 / N), N)
b = np.sqrt(rng.chisquare(np.arange(N - 1, 0, -1)) / N)
J = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
ev, V = np.linalg.eigh(J)
w = V[0] ** 2
m = N // 2
Pi = np.diag((np.arange(N) >= m).astype(float))
x = np.linspace(-6, 6, 240001)
s = 2e-4
rho = np.zeros_like(x)
for k in range(0, len(x), 20000):
    rho[k:k + 20000] = (w[None, :] * s / np.pi / ((x[k:k + 20000, None] - ev[None, :]) ** 2 + s * s)).sum(1)
smooth = lambda f: np.sum(f(x) * rho) * (x[1] - x[0])
dx = x[1] - x[0]
for f_name, f in (("|sin(N E / 3)|", lambda t: np.abs(np.sin(N * t / 3))), ("cos(N E)^2", lambda t: np.cos(N * t) ** 2)):
    for eps in (1.0, 0.1, 0.01, 0.001):
        eta = eps / N
        lam, U = np.linalg.eig(J - 1j * eta * Pi)
        c = U[0] * np.linalg.solve(U, np.eye(N)[0])
        dens = np.zeros_like(x)
        for k in range(0, len(x), 20000):
            t = x[k:k + 20000]
            dens[k:k + 20000] = (c[None, :] / (lam[None, :] - t[:, None] - 1j * s)).sum(1).imag / np.pi
        print(f"(2) f = {f_name:15s} eps={eps:6.3f}: smoothed int f d sigma {smooth(f):.4f}  smoothed int f d sigma_eta {np.sum(f(x) * dens) * dx:.4f}"
              f"  masses {rho.sum() * dx:.4f} {dens.sum() * dx:.4f}")
