"""The certificate of unit_certify.py at larger kappa, with trial functions of higher degree.

Same two polynomial bounds and the same Bernstein test, in rational arithmetic.  Only the degrees, the rounding of
the trial coefficients and the width of the pieces differ.  Any trial functions give valid bounds, so the choices
below affect only whether a piece passes.

    python unit_certify_more.py LO HI FDEG HDEG WIDTH
"""
import sys
import time
from decimal import Decimal, getcontext
from fractions import Fraction as F

import unit_certify as c

BITS = 160


CACHE = {}


def dsolve(rows):
    """Gaussian elimination with partial pivoting on an augmented matrix of Decimals"""
    n = len(rows)
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[p] = rows[p], rows[k]
        for i in range(k + 1, n):
            t = rows[i][k] / rows[k][k]
            if t:
                for j in range(k, n + 1):
                    rows[i][j] -= t * rows[k][j]
    out = [Decimal(0)] * n
    for i in range(n - 1, -1, -1):
        out[i] = (rows[i][n] - sum(rows[i][j] * out[j] for j in range(i + 1, n))) / rows[i][i]
    return out


def trial(kappa, fdeg, hdeg):
    """near optimal coefficients of f and of h_1..h_hdeg, found in 90 digit decimals and rounded to dyadics.
    They need not be optimal: the bounds computed from them in certify() are exact for any coefficients."""
    if (kappa, fdeg, hdeg) in CACHE:
        return CACHE[kappa, fdeg, hdeg]
    getcontext().prec = 90
    k = Decimal(kappa.numerator) / Decimal(kappa.denominator)
    mom = [Decimal(1)]
    for j in range(1, 2 * max(fdeg, hdeg + 1) + 8):
        mom.append(mom[-1] * (1 + j * k))
    f = dsolve([[2 * mom[i + j] + mom[i + j + 1] + k * i * j * mom[i + j] for j in range(fdeg + 1)] + [mom[i]]
                for i in range(fdeg + 1)])
    # columns of 1 + Lh after division by 1+x, with h_0 eliminated by the divisibility condition
    size = hdeg + 3
    basis = []
    for j in range(hdeg + 1):
        p = [Decimal(0)] * size
        p[j + 1] += 1 + (j + 2) * k
        p[j + 2] -= 1
        basis.append(p)
    at = [(-1) ** (j + 1) * (2 + (j + 2) * k) for j in range(hdeg + 1)]
    one = [Decimal(1)] + [Decimal(0)] * (size - 1)
    polys = [[x - y / at[0] for x, y in zip(one, basis[0])]]
    hs = [[-1 / at[0]] + [Decimal(0)] * hdeg]
    for j in range(1, hdeg + 1):
        t = at[j] / at[0]
        polys.append([x - t * y for x, y in zip(basis[j], basis[0])])
        h = [Decimal(0)] * (hdeg + 1)
        h[j], h[0] = Decimal(1), -t
        hs.append(h)
    qs = []
    for p in polys:
        q, rem = [Decimal(0)] * (size - 1), p[-1]
        for i in range(size - 2, -1, -1):
            q[i] = rem
            rem = p[i] - rem
        qs.append(q)
    m1 = [[mom[m + n] + mom[m + n + 1] for n in range(size - 1)] for m in range(size - 1)]
    m2 = [[k * mom[m + n + 2] for n in range(hdeg + 1)] for m in range(hdeg + 1)]

    def times(m, v):
        return [sum(a * b for a, b in zip(row, v) if b) for row in m]

    g = []
    mq = [times(m1, q) for q in qs]
    mh = [times(m2, h) for h in hs]
    for i in range(hdeg + 1):
        g.append([sum(a * b for a, b in zip(qs[i], mq[j]) if a) + sum(a * b for a, b in zip(hs[i], mh[j]) if a)
                  for j in range(hdeg + 1)])
    h = dsolve([g[i][1:] + [-g[i][0]] for i in range(1, hdeg + 1)])
    CACHE[kappa, fdeg, hdeg] = ([c.rounded(F(v), BITS) for v in f], [c.rounded(F(v), BITS) for v in h])
    return CACHE[kappa, fdeg, hdeg]


def certify(a, b, fdeg, hdeg, depth=0):
    start = time.process_time()
    ya, za = trial(a, fdeg, hdeg)
    yb, zb = trial(b, fdeg, hdeg)
    low, up = c.lower_poly(a, b, ya, yb), c.upper_poly(a, b, za, zb)
    d = [F(2), F(2)]
    d2 = c.mul(d, d)
    main = c.add(c.mul(low, c.mul(d2, d2)), c.scale(-1, c.mul(up, d2)), c.mul(up, up))
    half = c.add(c.scale(F(1, 2), d2), c.scale(-1, up))
    if c.positive(half, a, b) and c.positive(main, a, b):
        print("kappa in [%s, %s]  ok  (cpu %.0f s)" % (a, b, time.process_time() - start), flush=True)
        return 1
    print("kappa in [%s, %s]  fails, halving  (cpu %.0f s)" % (a, b, time.process_time() - start), flush=True)
    if depth > 4:
        raise SystemExit("piece [%s, %s] still fails" % (a, b))
    m = (a + b) / 2
    return certify(a, m, fdeg, hdeg, depth + 1) + certify(m, b, fdeg, hdeg, depth + 1)


if __name__ == "__main__":
    lo, hi = F(sys.argv[1]), F(sys.argv[2])
    fdeg, hdeg, width = int(sys.argv[3]), int(sys.argv[4]), F(sys.argv[5])
    a, total = lo, 0
    while a < hi:
        b = min(hi, a + width)
        total += certify(a, b, fdeg, hdeg)
        a = b
    print("certified: every kappa in [%s, %s], that is beta in [%s, %s], %d pieces, degrees %d and %d"
          % (lo, hi, F(2) / hi, F(2) / lo, total, fdeg, hdeg))
