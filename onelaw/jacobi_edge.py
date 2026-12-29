"""Mean and variance of X near the turning point (F = 0.86) as N grows. Uses the functions of jacobi_checks.py."""
import numpy as np

src = open("jacobi_checks.py", encoding="utf-8").read()
exec(src.split("# (1) moments")[0])
exec(src[src.index("def theory"):src.index("# (2) constant")])

A, B, th, y = 1.0, 0.5, 1.4, 0.88
Delta, rho, F = theory(y, A, B, th)
x = 2 * np.cos(th)
for beta in (1, 2):
    v = 4 / beta * np.log(1 / (1 - F))
    for N, samples in ((1000, 800), (4000, 800), (16000, 300)):
        a, b = jacobi_matrix(kn(N, beta, A * beta * N / 2, B * beta * N / 2, samples))
        width = max(int(0.004 * N), 30)
        m = int(y * N)
        p_prev, p, acc = np.zeros(samples), np.ones(samples), np.zeros(samples)
        for n in range(m + width):
            p_prev, p = p, ((x - a[n]) * p - (b[n - 1] * p_prev if n else 0.0)) / b[n]
            if n >= m - width:
                acc += p * p / (2 * width)
        X = np.log(acc * 2 * np.pi * rho * np.sqrt(Delta))
        print(f"beta={beta} N={N:5d}: mean X {X.mean():.3f} +- {X.std() / np.sqrt(samples):.3f} (v/2 = {v / 2:.3f})   "
              f"var X {X.var():.3f} (v = {v:.3f})", flush=True)
