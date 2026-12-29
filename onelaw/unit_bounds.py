"""Two-sided bounds for c = <1,(1+x-L)^-1 1> and d = <1,(2+x-L)^-1 1> in L^2(pi), kappa = 2/beta.

pi is the Gamma law of shape beta/2+1 and rate beta/2, so E x^n = prod_{j<=n} (1+j*kappa).
Lower bound for d: 2<1,f> - <f,(2+x)f> - kappa<x f', x f'> with f a polynomial.
Upper bound for c: int (1+Lh)^2/(1+x) + kappa x^2 h^2 with Lh = kappa x^2 h' + x(1+2kappa-x) h,
h a polynomial chosen so that 1+x divides 1+Lh.  All arithmetic is exact.
"""
from fractions import Fraction as F


def moment(n, k):
    out = F(1)
    for j in range(1, n + 1):
        out *= 1 + j * k
    return out


def solve(a, b):
    n = len(b)
    m = [row[:] + [v] for row, v in zip(a, b)]
    for c in range(n):
        p = next(r for r in range(c, n) if m[r][c] != 0)
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c and m[r][c] != 0:
                t = m[r][c] / m[c][c]
                m[r] = [u - t * v for u, v in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def lower_d(k, deg):
    ix = range(deg + 1)
    a = [[2 * moment(i + j, k) + moment(i + j + 1, k) + k * i * j * moment(i + j, k) for j in ix] for i in ix]
    g = [moment(i, k) for i in ix]
    y = solve(a, g)
    return sum(u * v for u, v in zip(g, y))


def quotient(poly):
    """poly / (1+x), exact division assumed (checked)."""
    q = [F(0)] * (len(poly) - 1)
    r = list(poly)
    for i in range(len(poly) - 1, 0, -1):
        q[i - 1] = r[i]
        r[i - 1] -= r[i]
    assert r[0] == 0, r[0]
    return q


def upper_c(k, deg):
    # h = sum a_j x^j, 1+Lh = 1 + sum a_j x^(j+1) (1+(j+2)k - x), and it vanishes at x = -1
    basis = []
    for j in range(deg + 1):
        p = [F(0)] * (deg + 3)
        p[j + 1] += 1 + (j + 2) * k
        p[j + 2] -= 1
        basis.append(p)
    at = [sum(c * (-1) ** i for i, c in enumerate(p)) for p in basis]  # value at -1
    # a0 = (-1 - sum_{j>=1} a_j at_j) / at_0 ; free parameters a_1..a_deg
    one = [F(1)] + [F(0)] * (deg + 2)
    p0 = [u - v / at[0] for u, v in zip(one, basis[0])]
    h0 = [-1 / at[0]] + [F(0)] * deg
    ps, hs = [p0], [h0]
    for j in range(1, deg + 1):
        t = at[j] / at[0]
        ps.append([u - t * v for u, v in zip(basis[j], basis[0])])
        h = [F(0)] * (deg + 1)
        h[j] = F(1)
        h[0] = -t
        hs.append(h)
    qs = [quotient(p) for p in ps]

    def form(i, j):
        first = sum(a * b * (moment(m + n, k) + moment(m + n + 1, k))
                    for m, a in enumerate(qs[i]) for n, b in enumerate(qs[j]))
        second = sum(a * b * k * moment(m + n + 2, k)
                     for m, a in enumerate(hs[i]) for n, b in enumerate(hs[j]))
        return first + second

    g = [[form(i, j) for j in range(deg + 1)] for i in range(deg + 1)]
    if deg == 0:
        return g[0][0]
    z = solve([row[1:] for row in g[1:]], [-g[i][0] for i in range(1, deg + 1)])
    return g[0][0] + sum(g[0][i + 1] * z[i] for i in range(deg))


if __name__ == "__main__":
    for beta in (F(1, 2), F(3, 4), F(1), F(3, 2), F(2)):
        k = 2 / beta
        print("beta", beta)
        for deg in range(0, 6):
            d, c = lower_d(k, deg), upper_c(k, deg)
            ok = c < F(1, 2) and d > c * (1 - c)
            print("  deg %d  d >= %.6f   c <= %.6f   c(1-c) <= %.6f   %s"
                  % (deg, d, c, c * (1 - c), "RISE" if ok else ""))
