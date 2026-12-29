"""E K(t) in exact rational arithmetic for t < N, circular beta ensemble (beta = 2: Haar unitary, any state).
c_t = G^t e_0 is expanded as a polynomial in alpha_k, conj(alpha_k), rho_k; then E|c_t(n)|^2 is a sum of Beta moments
with |alpha_k|^2 ~ Beta(1, beta (N-1-k)/2) and uniform phases."""
from collections import defaultdict
from fractions import Fraction
from functools import lru_cache


def mono_mul(m, k, kind):
    """m: tuple of (index, a, abar, rho) sorted by index; multiply by alpha_k (0), conj(alpha_k) (1) or rho_k (2)."""
    d = {i: [a, b, r] for i, a, b, r in m}
    e = d.setdefault(k, [0, 0, 0])
    e[kind] += 1
    return tuple(sorted((i, *v) for i, v in d.items()))


def propagate(t):
    """Amplitudes c_t(n) as {monomial: integer}."""
    c = [{(): 1}]
    for _ in range(t):
        new = [defaultdict(int) for _ in range(len(c) + 1)]
        for n, poly in enumerate(c):
            for mono, coef in poly.items():
                new[n + 1][mono_mul(mono, n, 2)] += coef            # up: rho_n
                m = mono_mul(mono, n, 1)                            # down to k: -conj(alpha_n) alpha_{k-1} prod rho
                for k in range(n, -1, -1):
                    if k > 0:
                        new[k][mono_mul(m, k - 1, 0)] -= coef
                        m = mono_mul(m, k - 1, 2)
                    else:
                        new[0][m] += coef                           # alpha_{-1} = -1
        c = new
    return c


@lru_cache(maxsize=None)
def moment(p, q, b):
    """E x^p (1-x)^(q/2), x ~ Beta(1, b)."""
    num = Fraction(b)
    for i in range(1, p + 1):
        num *= i
    den = Fraction(1)
    for i in range(p + 1):
        den *= Fraction(q, 2) + b + i
    return num / den


def norm2(poly, N, beta):
    groups = defaultdict(list)
    for mono, coef in poly.items():
        if coef:
            key = tuple((i, a - b) for i, a, b, _ in mono if a != b)
            groups[key].append((mono, coef))
    total = Fraction(0)
    for items in groups.values():
        for x, (m1, c1) in enumerate(items):
            for m2, c2 in items[x:]:
                d = {i: [a, b, r] for i, a, b, r in m1}
                for i, a, b, r in m2:                                # conjugate of m2
                    e = d.setdefault(i, [0, 0, 0])
                    e[0] += b
                    e[1] += a
                    e[2] += r
                val = Fraction(c1 * c2) * (1 if m1 == m2 else 2)
                for i, (a, b, r) in d.items():
                    assert a == b
                    val *= moment(a, r, Fraction(beta * (N - 1 - i), 2))
                total += val
    return total


def expected_K(t, N, beta, amps):
    probs = [norm2(amps[n], N, beta) for n in range(t + 1)]
    assert sum(probs) == 1, sum(probs)
    return sum(n * p for n, p in enumerate(probs))


if __name__ == "__main__":
    import time
    start = time.time()
    for t in range(1, 7):
        amps = propagate(t)
        for N in (t + 1, t + 2, t + 4, 12, 24):
            if N <= t:
                continue
            k = expected_K(t, N, 2, amps)
            lead = t - Fraction(t * (t + 1), 2 * N)
            rest = lead - k
            print("t=%d N=%2d  E K = %-22s  t - t(t+1)/2N - E K = %-18s  times N(N+1): %s"
                  % (t, N, k, rest, rest * N * (N + 1)), flush=True)
        print("   (%.0f s)" % (time.time() - start), flush=True)
