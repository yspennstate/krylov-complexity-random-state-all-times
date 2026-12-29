"""The second variation for any polynomial V, not only even ones. Constant chain a = c, b; perturbation at wave
number 2q: da_n = alpha e^{2iqn}, db_n = gamma e^{2iqn}, g = 2 e^{-iq} gamma. Claimed, per site,
    d2 tr V(J) + (2 s / b^2) |gamma|^2 = [ h(c + 2b cos q) |alpha + g|^2 + h(c - 2b cos q) |alpha - g|^2 ] / 2,
with s = b <V'(c+2b cos) cos> and h(y) = <(V'(y) - V'(c + 2b cos t)) / (y - c - 2b cos t)>.
Left side: second differences of tr V on a periodic chain, no use of the proof."""
import numpy as np

L = 48
rng = np.random.default_rng(1)
t = 2 * np.pi * (np.arange(4000) + 0.5) / 4000


def trV(a, b, coef):
    J = np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1)
    J[0, -1] += b[-1]
    J[-1, 0] += b[-1]
    ev = np.linalg.eigvalsh(J)
    return sum(cm * np.sum(ev ** (m + 1)) for m, cm in enumerate(coef))


def second(da, db, c, b0, coef, eps=2.5e-4):
    a, b = np.full(L, c), np.full(L, b0)
    return (trV(a + eps * da, b + eps * db, coef) - 2 * trV(a, b, coef) + trV(a - eps * da, b - eps * db, coef)) / eps ** 2


worst = 0.0
for trial in range(24):
    deg = [3, 4, 6][trial % 3]                       # V of degree 3, 4, 6 with random coefficients
    coef = rng.normal(0, 0.4, deg)                    # V(x) = sum coef[m] x^(m+1)
    c, b0 = rng.uniform(-0.6, 0.6), rng.uniform(0.3, 0.8)
    j = int(rng.integers(1, 23))
    q = np.pi * j / L
    alpha, gamma = complex(*rng.normal(0, 1, 2)), complex(*rng.normal(0, 1, 2))
    n = np.arange(L)
    wave = np.exp(2j * q * n)
    za, zb = alpha * wave, gamma * wave
    # a Hermitian form of a complex perturbation is the sum over its real and imaginary parts
    lhs = (second(za.real, zb.real, c, b0, coef) + second(za.imag, zb.imag, c, b0, coef)) / L
    dV = lambda x: sum(cm * (m + 1) * x ** m for m, cm in enumerate(coef))
    x = c + 2 * b0 * np.cos(t)
    s = b0 * np.mean(dV(x) * np.cos(t))
    h = lambda y: np.mean((dV(y) - dV(x)) / (y - x))
    g = 2 * np.exp(-1j * q) * gamma
    lhs += 2 * s / b0 ** 2 * abs(gamma) ** 2
    rhs = (h(c + 2 * b0 * np.cos(q) + 0.0) * abs(alpha + g) ** 2 + h(c - 2 * b0 * np.cos(q)) * abs(alpha - g) ** 2) / 2
    err = abs(lhs - rhs) / max(abs(rhs), 1.0)
    worst = max(worst, err)
    if trial < 9:
        print("deg %d c %+.3f b %.3f q %.3f  left %+.6f right %+.6f" % (deg, c, b0, q, lhs, rhs))
print("largest relative difference over 24 random cases: %.1e" % worst)
