"""Exact test that a polynomial is non-negative on [0, 1], by Bernstein coefficients and bisection."""
from fractions import Fraction
from math import comb


def nonnegative(coef, depth=40):
    """Exact proof that sum coef[k] x^k >= 0 on [0, 1]."""
    n = len(coef) - 1
    bern = [sum(Fraction(comb(j, k), comb(n, k)) * coef[k] for k in range(j + 1)) for j in range(n + 1)]
    stack = [(bern, 0)]
    while stack:
        b, d = stack.pop()
        if min(b) >= 0:
            continue
        if b[0] < 0 or b[-1] < 0 or d >= depth:
            return False
        left, right, row = [b[0]], [b[-1]], b
        while len(row) > 1:
            row = [(p + q) / 2 for p, q in zip(row, row[1:])]
            left.append(row[0])
            right.append(row[-1])
        stack += [(left, d + 1), (right[::-1], d + 1)]
    return True
