"""Look for a linear recurrence with polynomial coefficients in the series of the scaling limit, modulo a prime.
Two sequences per beta: c_k (coefficient of lambda^-k in the Laplace transform) and g_n = c_{n+1}/n!."""
import sys
import time

P = 2147483647


def laplace_coefficients(K, kap):
    size = K + 3
    w = [0] * size
    a = [0] * size
    b = [0] * size
    w[0] = 1
    inv = [0] + [pow(m, P - 2, P) for m in range(1, size + 1)]
    out = []
    for k in range(K + 1):
        out.append(sum(b) % P)
        nw, na, nb = [0] * size, [0] * size, [0] * size
        for m in range(0, min(k + 3, size - 1)):
            low, up, mid = m * m, (m + 1) * (m + 1), m * m + (m + 1) * (m + 1)
            if m:
                nw[m] = (k * w[m] + kap * m * m * (w[m + 1] - 2 * w[m] + w[m - 1])) * inv[m] % P
            La = (low * a[m - 1] if m else 0) + up * a[m + 1] - mid * a[m]
            Lb = (low * b[m - 1] if m else 0) + up * b[m + 1] - mid * b[m]
            na[m] = (w[m] + (k - 1) * a[m] + kap * La) * inv[m + 1] % P
            nb[m] = (a[m] + (k - 2) * b[m] + kap * Lb) * inv[m + 1] % P
        w, a, b = nw, na, nb
    return out


def nullity(rows, ncol):
    rank = 0
    rows = [r[:] for r in rows]
    for col in range(ncol):
        piv = next((i for i in range(rank, len(rows)) if rows[i][col]), None)
        if piv is None:
            continue
        rows[rank], rows[piv] = rows[piv], rows[rank]
        iv = pow(rows[rank][col], P - 2, P)
        top = [v * iv % P for v in rows[rank]]
        rows[rank] = top
        for i in range(rank + 1, len(rows)):
            f = rows[i][col]
            if f:
                rows[i] = [(x - f * y) % P for x, y in zip(rows[i], top)]
        rank += 1
    return ncol - rank


def search(u, name, max_unknowns=160):
    L = len(u)
    shapes = sorted(((r, d) for r in range(1, 14) for d in range(0, 26)
                     if (r + 1) * (d + 1) <= max_unknowns and (r + 1) * (d + 1) + r + 8 < L),
                    key=lambda s: (s[0] + 1) * (s[1] + 1))
    for r, d in shapes:
        ncol = (r + 1) * (d + 1)
        rows = []
        for n in range(1, min(L - r, ncol + 12 + 1)):
            pw = [pow(n, j, P) for j in range(d + 1)]
            rows.append([u[n + i] * pw[j] % P for i in range(r + 1) for j in range(d + 1)])
        if nullity(rows, ncol):
            print("  %s: recurrence of order %d, degree %d, on %d equations" % (name, r, d, len(rows)))
            return True
    print("  %s: none with at most %d unknowns (%d terms)" % (name, max_unknowns, L))
    return False


if __name__ == "__main__":
    start = time.time()
    K = 190
    for beta, kap in ((2, 1), (4, pow(2, P - 2, P)), (1, 2)):
        c = laplace_coefficients(K, kap)
        g = []
        f = 1
        for n in range(K):
            if n:
                f = f * n % P
            g.append(c[n + 1] * pow(f, P - 2, P) % P)
        print("beta", beta, "series done at %.0f s" % (time.time() - start), flush=True)
        search(c, "c_k")
        search(g, "g_n")
        print("  %.0f s" % (time.time() - start), flush=True)
    # control: the same search must find the recurrence of the Catalan numbers
    cat = [1]
    for n in range(1, K):
        cat.append(cat[-1] * (4 * n - 2) * pow(n + 1, P - 2, P) % P)
    search(cat, "control (Catalan)")
