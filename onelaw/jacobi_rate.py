"""The noise rate for Jacobi Verblunsky coefficients against -(4/beta) d/dy log(1 - F).

alpha_e = (B-A)/w, alpha_o = -(A+B)/w, w = 2(1-y)+A+B. Rate per unit y of the variance of log|phi|^2:
2 (var psi_e |omega_e|^2 + var psi_o |omega_o|^2) N with var psi = 2 / (beta N w (1 - alpha^2)) and
|omega|^2 = 1 + (tr(sigma_1 T) / (2 sin vartheta))^2, T the period ending with that coefficient.
"""
import numpy as np
from scipy.integrate import quad

S1 = np.array([[0, 1], [1, 0]])


def step(alpha, z):
    return np.array([[z, -alpha], [-alpha * z, 1]]) / np.sqrt(1 - alpha * alpha)


def coeffs(y, A, B):
    w = 2 * (1 - y) + A + B
    return (B - A) / w, -(A + B) / w, w


def disc(y, A, B, th):
    e, o, _ = coeffs(y, A, B)
    return np.sin(th) ** 2 - (e * e + o * o + 2 * e * o * np.cos(th))


def rate(y, A, B, th, beta):
    e, o, w = coeffs(y, A, B)
    z = np.exp(1j * th)
    total = 0.0
    for last, first in ((o, e), (e, o)):
        T = step(last, z) @ step(first, z) / z
        cos_v = np.trace(T).real / 2
        u = np.trace(S1 @ T).real / (2 * np.sqrt(1 - cos_v ** 2))
        total += (2 / (beta * w * (1 - last * last))) * (1 + u * u)
    return 2 * total


rng = np.random.default_rng(0)
worst, done = 0.0, 0
while done < 2000:
    A, B, th, y = rng.uniform(0, 3), rng.uniform(0, 3), rng.uniform(0.05, 3.09), rng.uniform(0, 0.99)
    if disc(y, A, B, th) < 1e-2:
        continue
    # end of the band in y
    lo, hi = y, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if disc(mid, A, B, th) > 0 else (lo, mid)
    # substitution t = sqrt(end - y') removes the square-root singularity at the band end
    g = lambda t: 2 * t * np.sin(th) / (np.pi * np.sqrt(max(disc(lo - t * t, A, B, th), 1e-300)))
    tail = quad(g, 0, np.sqrt(lo - y), limit=200)[0]
    nu = np.sin(th) / (np.pi * np.sqrt(disc(y, A, B, th)))
    worst = max(worst, abs(rate(y, A, B, th, 2) / ((4 / 2) * nu / tail) - 1))
    done += 1
print(f"{done} random (A, B, theta, y): largest relative difference {worst:.1e}")
