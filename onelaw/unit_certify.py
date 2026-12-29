"""Exact certificate that d(kappa) > c(kappa) (1 - c(kappa)) and c(kappa) < 1/2 for all kappa in [1, KMAX].

Notation as in unit_bounds.py.  On each piece [a, b] the coefficients of the trial functions f and h are taken
linear in kappa (their optimal values at the two ends, rounded).  Then
    L(kappa) <= d(kappa),                L a polynomial,
    c(kappa) <= P(kappa)/D(kappa)^2,     D = 2+2 kappa, P a polynomial,
and it suffices that  L D^4 - P D^2 + P^2 > 0  and  D^2/2 - P > 0  on [a, b].  Both are checked through the
Bernstein coefficients on [a, b], in rational arithmetic.  A piece that fails is halved.
"""
import math
import sys
from fractions import Fraction as F
from math import comb

import unit_bounds as u


def add(*ps):
    n = max(len(p) for p in ps)
    return [sum((p[i] for p in ps if i < len(p)), F(0)) for i in range(n)]


def scale(c, p):
    return [c * x for x in p]


def mul(p, q):
    out = [F(0)] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        if x:
            for j, y in enumerate(q):
                out[i + j] += x * y
    return out


MOM = [[F(1)]]


def moment(n):
    while len(MOM) <= n:
        MOM.append(mul(MOM[-1], [F(1), F(len(MOM))]))
    return MOM[n]


def rounded(v, bits=40):
    if v == 0:
        return F(0)
    e = bits - math.floor(math.log2(abs(v.numerator)) - math.log2(v.denominator))
    s = F(2) ** e
    return F(round(v * s)) / s


def optimal_f(k, deg):
    ix = range(deg + 1)
    a = [[2 * u.moment(i + j, k) + u.moment(i + j + 1, k) + k * i * j * u.moment(i + j, k) for j in ix] for i in ix]
    return u.solve(a, [u.moment(i, k) for i in ix])


def optimal_h(k, deg):
    """the free coefficients h_1..h_deg that minimise the upper bound at this kappa"""
    d = 2 + 2 * k
    basis = []
    for j in range(deg + 1):
        p = [F(0)] * (deg + 3)
        p[j + 1] += 1 + (j + 2) * k
        p[j + 2] -= 1
        basis.append(p)
    at = [(-1) ** (j + 1) * (2 + (j + 2) * k) for j in range(deg + 1)]
    one = [F(1)] + [F(0)] * (deg + 2)
    ps = [[x - y / at[0] for x, y in zip(one, basis[0])]]
    hs = [[-1 / at[0]] + [F(0)] * deg]
    for j in range(1, deg + 1):
        t = at[j] / at[0]
        ps.append([x - t * y for x, y in zip(basis[j], basis[0])])
        h = [F(0)] * (deg + 1)
        h[j], h[0] = F(1), -t
        hs.append(h)
    qs = [u.quotient(p) for p in ps]
    mom = [u.moment(n, k) for n in range(2 * deg + 5)]

    def form(i, j):
        return (sum(x * y * (mom[m + n] + mom[m + n + 1]) for m, x in enumerate(qs[i]) for n, y in enumerate(qs[j]))
                + k * sum(x * y * mom[m + n + 2] for m, x in enumerate(hs[i]) for n, y in enumerate(hs[j])))

    g = [[form(i, j) for j in range(deg + 1)] for i in range(deg + 1)]
    return u.solve([row[1:] for row in g[1:]], [-g[i][0] for i in range(1, deg + 1)])


def linear(a, b, ya, yb):
    """the polynomial in kappa which is ya at a and yb at b"""
    s = (yb - ya) / (b - a)
    return [ya - s * a, s]


def lower_poly(a, b, ya, yb):
    """2 <1,f> - <f,(2+x) f> - kappa <x f', x f'> as a polynomial in kappa"""
    f = [linear(a, b, p, q) for p, q in zip(ya, yb)]
    terms = [[F(0)]]
    for i, fi in enumerate(f):
        terms.append(scale(2, mul(fi, moment(i))))
        for j, fj in enumerate(f):
            form = add(scale(2, moment(i + j)), moment(i + j + 1), scale(i * j, mul([F(0), F(1)], moment(i + j))))
            terms.append(scale(-1, mul(mul(fi, fj), form)))
    return add(*terms)


def upper_poly(a, b, za, zb):
    """P with the upper bound for c equal to P/(2+2 kappa)^2"""
    free = [linear(a, b, p, q) for p, q in zip(za, zb)]
    D = [F(2), F(2)]
    # D h_0 = 1 - sum_{j>=1} h_j (-1)^j (2+(j+2) kappa)
    h0 = add([F(1)], *[scale((-1) ** (j + 1), mul(hj, [F(2), F(j + 2)])) for j, hj in enumerate(free, 1)])
    H = [h0] + [mul(hj, D) for hj in free]                    # D h
    deg = len(H) - 1
    poly = [[F(0)] for _ in range(deg + 3)]                   # D (1 + L h), coefficients in x
    poly[0] = D
    for j, hj in enumerate(H):
        poly[j + 1] = add(poly[j + 1], mul(hj, [F(1), F(j + 2)]))
        poly[j + 2] = add(poly[j + 2], scale(-1, hj))
    q = [None] * (deg + 2)                                    # D (1 + L h) / (1+x)
    r = list(poly)
    for i in range(deg + 2, 0, -1):
        q[i - 1] = r[i]
        r[i - 1] = add(r[i - 1], scale(-1, r[i]))
    assert not any(r[0]), "1+x does not divide"
    terms = [[F(0)]]
    for m, x in enumerate(q):
        for n, y in enumerate(q):
            terms.append(mul(mul(x, y), add(moment(m + n), moment(m + n + 1))))
    for m, x in enumerate(H):
        for n, y in enumerate(H):
            terms.append(mul(mul(x, y), mul([F(0), F(1)], moment(m + n + 2))))
    return add(*terms)


def positive(p, a, b):
    """True if the Bernstein coefficients of p on [a, b] are all positive"""
    # q(t) = p(a + (b-a) t)
    q, power = [F(0)], [F(1)]
    for c in p:
        q = add(q, scale(c, power))
        power = mul(power, [a, b - a])
    n = len(q) - 1
    return all(sum(F(comb(i, j), comb(n, j)) * q[j] for j in range(i + 1)) > 0 for i in range(n + 1))


def enough(k, hmax=24):
    """smallest degrees for which the bounds at kappa leave room"""
    for deg in range(3, hmax + 1):
        d, c = u.lower_d(k, min(deg, 8)), u.upper_c(k, deg)
        if c < F(1, 2) and d - c * (1 - c) > (u.lower_d(k, 8) - F(0)) / 400:
            return deg
    return None


def certify(a, b, depth=0):
    deg = enough(b)
    if deg is None:
        raise SystemExit("no degree at kappa=%s" % b)
    fdeg = min(deg, 8)
    ya, yb = [[rounded(v) for v in optimal_f(k, fdeg)] for k in (a, b)]
    za, zb = [[rounded(v) for v in optimal_h(k, deg)] for k in (a, b)]
    L, P = lower_poly(a, b, ya, yb), upper_poly(a, b, za, zb)
    D = [F(2), F(2)]
    D2 = mul(D, D)
    main = add(mul(L, mul(D2, D2)), scale(-1, mul(P, D2)), mul(P, P))
    half = add(scale(F(1, 2), D2), scale(-1, P))
    if positive(half, a, b) and positive(main, a, b):
        print("kappa in [%s, %s]  degree %d  ok" % (a, b, deg), flush=True)
        return 1
    if depth > 9:
        raise SystemExit("piece [%s, %s] still fails" % (a, b))
    m = (a + b) / 2
    return certify(a, m, depth + 1) + certify(m, b, depth + 1)


if __name__ == "__main__":
    lo, hi = F(sys.argv[1]), F(sys.argv[2])
    steps = [lo]
    while steps[-1] < hi:
        steps.append(min(hi, steps[-1] + F(1, 4)))
    total = sum(certify(a, b) for a, b in zip(steps, steps[1:]))
    print("certified: every kappa in [%s, %s], that is beta in [%s, %s], %d pieces" % (lo, hi, 2 / hi, 2 / lo, total))
