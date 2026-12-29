"""Scaling limit g(tau) = lim E K(N tau)/N of the circular beta ensemble, from the self-similar hierarchy
   mu w_m' = -mu m w_m + kap m^2 (w_{m+1} - 2 w_m + w_{m-1}),            w_0 = 1
   mu a_m' = w_m - (1 + mu (m+1)) a_m + kap (L a)_m
   mu b_m' = a_m - (2 + mu (m+1)) b_m + kap (L b)_m,                      kap = 2/beta
   (L f)_m = m^2 f_{m-1} + (m+1)^2 f_{m+1} - (m^2 + (m+1)^2) f_m,
and int_0^oo exp(-lambda tau) g(tau) dtau = sum_m b_m(lambda). Series in 1/mu in exact rationals."""
from fractions import Fraction


def series(K, kap):
    """Taylor coefficients of g up to tau^(K-1)."""
    kap = Fraction(kap)
    size = K + 3
    w = [Fraction(0)] * size
    a = [Fraction(0)] * size
    b = [Fraction(0)] * size
    w[0] = Fraction(1)                                   # order 0
    total_a, total_b = [], []
    for k in range(K + 1):                               # arrays hold the coefficient of mu^-k
        total_a.append(sum(a))
        total_b.append(sum(b))
        nw = [Fraction(0)] * size
        na = [Fraction(0)] * size
        nb = [Fraction(0)] * size
        nw[0] = Fraction(0)
        for m in range(0, min(k + 3, size - 1)):
            L = lambda f: m * m * (f[m - 1] if m else 0) + (m + 1) ** 2 * f[m + 1] - (m * m + (m + 1) ** 2) * f[m]
            if m:
                nw[m] = (k * w[m] + kap * m * m * (w[m + 1] - 2 * w[m] + w[m - 1])) / m
            na[m] = (w[m] + (k - 1) * a[m] + kap * L(a)) / (m + 1)
            nb[m] = (a[m] + (k - 2) * b[m] + kap * L(b)) / (m + 1)
        w, a, b = nw, na, nb
    fact, coeff = 1, []
    for n in range(K):
        if n:
            fact *= n
        coeff.append(total_b[n + 1] / fact)
    return coeff, total_a


if __name__ == "__main__":
    import time
    start = time.time()
    for beta in (2, 1, 4):
        g, ta = series(30, Fraction(2, beta))
        print("beta", beta, "check sum a_m = 1/mu:", [str(x) for x in ta[:6]])
        for n in range(1, 16):
            print("   g_%-2d = %s   (%.3e)" % (n, g[n], float(g[n])))
        print("   |g_29/g_28| = %.4f   (%.0f s)" % (abs(float(g[29] / g[28])) if g[28] else -1, time.time() - start))
