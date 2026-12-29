"""The two noise points of one period of the averaged chain, and the identity
   |1 - p^2|^2 / ((1 - alpha^2)(1 - |p|^2)^2) = sin^2(theta) / Delta   for each of them."""
import numpy as np

rng = np.random.default_rng(3)
worst, count, show = 0.0, 0, 0
while count < 3000:
    A, B = rng.uniform(0, 3, 2)
    y, th = rng.uniform(0, 1), rng.uniform(0.05, np.pi - 0.05)
    h = 2 * (1 - y) + A + B
    e, o = (B - A) / h, -(A + B) / h
    Delta = np.sin(th) ** 2 - (e * e + o * o + 2 * e * o * np.cos(th))
    if Delta < 1e-3:
        continue
    count += 1
    z = np.exp(1j * th)
    M = lambda al: np.array([[1, -al], [-al, 1]], complex)
    R = np.array([[z, 0], [0, 1]], complex)
    G = R @ M(o) @ R @ M(e)          # one period as a Moebius map
    r = np.roots([G[1, 0], G[1, 1] - G[0, 0], -G[0, 1]])
    c = r[np.argmin(np.abs(r))]
    p = (c - e) / (1 - e * c)
    q = c / z
    for pt, al in ((p, e), (q, o)):
        val = abs(1 - pt ** 2) ** 2 / ((1 - al ** 2) * (1 - abs(pt) ** 2) ** 2)
        worst = max(worst, abs(val / (np.sin(th) ** 2 / Delta) - 1))
    if show < 3:
        print("theta", round(th, 3), "e", round(e, 3), "o", round(o, 3), "c", np.round(c, 4), "p", np.round(p, 4), "q", np.round(q, 4), "|c|", round(abs(c), 4))
        show += 1
print("cases", count, "largest relative error", worst)
