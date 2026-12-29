"""(1) The N^-3 term of the exact E K(t) for t < N: does it grow no faster than t^3 (no t^4 in the scaling limit)?
(2) Exact E K(t) for small N at every t: from which t on is it equal to the long-time value?"""
import time
from collections import defaultdict
from fractions import Fraction

from exact_K import expected_K, moment, mono_mul, propagate

start = time.time()
print("t  N^3 coefficient M(t)")
prev = []
for t in range(1, 11):
    amps = propagate(t)
    vals = []
    for N in (10 ** 5, 2 * 10 ** 5, 4 * 10 ** 5):
        K = expected_K(t, N, 2, amps)
        R = t - Fraction(t * (t + 1), 2 * N) - K
        lead = [0, 0, 1, 3, 7, 13, 22, 34, 50, 70, 95][t]
        vals.append((R * N * N - lead) * N)
    r1, r2 = 2 * vals[1] - vals[0], 2 * vals[2] - vals[1]
    M = float((4 * r2 - r1) / 3)
    prev.append(M)
    print(t, round(M, 4), " over t^4:", round(M / t ** 4, 5), flush=True)


def step_capped(c, N):
    new = [defaultdict(int) for _ in range(min(len(c) + 1, N))]
    for n, poly in enumerate(c):
        for mono, coef in poly.items():
            if n + 1 < N:
                new[n + 1][mono_mul(mono, n, 2)] += coef
            m = mono_mul(mono, n, 1)
            for k in range(n, -1, -1):
                if k > 0:
                    new[k][mono_mul(m, k - 1, 0)] -= coef
                    m = mono_mul(m, k - 1, 2)
                else:
                    new[0][m] += coef
    return new


def norm2_capped(poly, N):
    groups = defaultdict(list)
    for mono, coef in poly.items():
        if coef:
            groups[tuple((i, a - b) for i, a, b, _ in mono if a != b)].append((mono, coef))
    total = Fraction(0)
    for items in groups.values():
        for x, (m1, c1) in enumerate(items):
            for m2, c2 in items[x:]:
                d = {i: [a, b, r] for i, a, b, r in m1}
                for i, a, b, r in m2:
                    e = d.setdefault(i, [0, 0, 0])
                    e[0] += b
                    e[1] += a
                    e[2] += r
                val = Fraction(c1 * c2) * (1 if m1 == m2 else 2)
                for i, (a, b, r) in d.items():
                    assert a == b
                    if i == N - 1:                       # the last coefficient has modulus one, rho = 0
                        if r:
                            val = 0
                    else:
                        val *= moment(a, r, Fraction(N - 1 - i))
                total += val
    return total


for N in (2, 3, 4, 5):
    c = [{(): 1}]
    row = []
    for t in range(1, 2 * N + 5):
        c = step_capped(c, N)
        if sum(len(p) for p in c) > 30000:
            break
        probs = [norm2_capped(p, N) for p in c]
        assert sum(probs) == 1, (N, t, sum(probs))
        row.append(sum(n * p for n, p in enumerate(probs)))
        print("N=%d t=%2d E K = %s = %.8f   (%.0f s)" % (N, t, row[-1], float(row[-1]), time.time() - start), flush=True)
        if time.time() - start > 420:
            break
