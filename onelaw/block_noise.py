"""Check the noise of the quartic chain at wavenumber 2q: over a block of l sites around u N,
   N beta h E|sum e^{2iqn} (a_n - <a_n>)|^2 / (2 l) -> 1,    N beta h E|sum e^{2iqn} (b_n - <b_n>)|^2 * 2 / l -> 1,
h = 1 + g (E^2 + 2 b(u)^2), E = 2 b(u) cos q, and the two sums are uncorrelated."""
import numpy as np

import universality as un

beta, g, N = 2.0, 4.0, 400
un.beta = beta
un.rng = rng = np.random.default_rng(3)
R = lambda s: (np.sqrt(1 + 12 * g * s) - 1) / (6 * g)

a = [0.0] * N
b = [float(np.sqrt(R((N - 1 - n) / N))) for n in range(N - 1)] + [0.0]
step = 2.0 / np.sqrt(N)
power = [beta * (N - 1 - n) - 1 for n in range(N - 1)]
half = beta * N / 2
A, B = [], []
for sweep in range(400 + 6000 * 3):
    z = rng.standard_normal(2 * N) * step
    logu = np.log(rng.random(2 * N))
    for n in range(N):
        old, e0 = a[n], un.energy_a(n, a, b, g)
        a[n] = old + float(z[n])
        if logu[n] > -half * (un.energy_a(n, a, b, g) - e0):
            a[n] = old
    for n in range(N - 1):
        old, e0 = b[n], un.energy_b(n, a, b, g)
        w_old = min(1.0, 3 * old + 0.05)
        new = abs(old + float(z[N + n]) * w_old)
        w_new = min(1.0, 3 * new + 0.05)
        hast = np.log(w_old / w_new) - 0.5 * ((new - old) / step) ** 2 * (1 / w_new ** 2 - 1 / w_old ** 2)
        b[n] = new
        if logu[N + n] > -half * (un.energy_b(n, a, b, g) - e0) + power[n] * np.log(new / old) + hast:
            b[n] = old
    if sweep >= 400 and (sweep - 400) % 3 == 0:
        A.append(a[:])
        B.append(b[:N - 1])

A, B = np.array(A), np.array(B)
A -= A.mean(axis=0)
B -= B.mean(axis=0)
ell = 40
print("samples", len(A))
for u in (0.0, 0.25, 0.6):
    start = max(int(u * N), 5) if u == 0.0 else int(u * N) - ell // 2
    mid = start + ell // 2
    bu = np.sqrt(R(1 - mid / N))
    n = np.arange(start, start + ell)
    for q in (0.6, 1.2, 2.2):
        E = 2 * bu * np.cos(q)
        h = 1 + g * (E * E + 2 * bu * bu)
        phase = np.exp(2j * q * n)
        sa, sb = A[:, n] @ phase, B[:, n] @ phase
        ra = N * beta * h * np.mean(np.abs(sa) ** 2) / (2 * ell)
        rb = N * beta * h * np.mean(np.abs(sb) ** 2) * 2 / ell
        cross = abs(np.mean(sa * np.conj(sb))) / np.sqrt(np.mean(np.abs(sa) ** 2) * np.mean(np.abs(sb) ** 2))
        print("u %.2f q %.1f h %.3f  a ratio %.3f  b ratio %.3f  |a-b corr| %.3f" % (mid / N, q, h, ra, rb, cross))
