"""A uniformly chosen eigenvector of a slowly varying noisy chain: compare exact diagonalisation with
pi proportional to exp(B(v(y)) - |v(y) - v(Y)|/2) dF, Y drawn from F, and N w = 1/Z."""
import numpy as np
from scipy.linalg import eigh_tridiagonal

rng = np.random.default_rng(25)
CUT = 1.5                                            # energies |E| < CUT


def lattice(kind, N, samples):
    y = np.arange(N) / N
    root = np.sqrt(1 - y[1:])
    pos, nw = [], []
    for _ in range(samples):
        if kind == "gue":
            a = rng.standard_normal(N) / np.sqrt(N)
            b = np.sqrt(rng.chisquare(2 * np.arange(N - 1, 0, -1)) / (2 * N))
        elif kind == "ramp":                         # diagonal signs, variance 8y/N
            a = rng.choice((-1.0, 1.0), N) * np.sqrt(8 * y / N)
            b = root
        else:                                        # hopping noise only, variance 1/N
            a = np.zeros(N)
            b = np.abs(root + rng.uniform(-np.sqrt(3), np.sqrt(3), N - 1) / np.sqrt(N))
        lam, V = eigh_tridiagonal(a, b, select="v", select_range=(-CUT, CUT))
        P = V ** 2
        pos.append(y @ P)
        nw.append(N * P[0])
    return np.concatenate(pos), np.concatenate(nw)


def theory(kind, count):
    du = 0.004
    u = np.arange(du / 2, 14, du)
    dF = np.exp(-u) * du
    pos, nw = np.empty(count), np.empty(count)
    for i in range(count):
        while True:
            E = 4 * rng.beta(1.5, 1.5) - 2
            if abs(E) < CUT:
                break
        xE = 1 - E * E / 4
        y = xE * (1 - np.exp(-2 * u))
        rate = {"gue": 2 + 0 * u, "ramp": 8 * y, "hop": 4 + 0 * u}[kind]
        v = np.cumsum(rate * du) - rate * du / 2
        B = np.cumsum(rng.standard_normal(len(u)) * np.sqrt(rate * du))
        vY = np.interp(rng.exponential(), u, v)
        X = B - np.abs(v - vY) / 2
        p = np.exp(X - X.max()) * dF
        pos[i] = (y @ p) / p.sum()
        nw[i] = 1 / np.sum(np.exp(B + np.minimum(v, vY) - v / 2) * dF)
    return pos, nw


if __name__ == "__main__":
    qs = (0.1, 0.25, 0.5, 0.75, 0.9)
    for kind in ("gue", "ramp", "hop"):
        tp, tw = theory(kind, 6000)
        print(kind, "theory     position", np.quantile(tp, qs).round(3), "mean", tp.mean().round(4))
        print(kind, "theory     N w     ", np.quantile(tw, qs).round(3), "mean", tw.mean().round(3))
        for N, S in ((500, 24), (2000, 4)):
            p, w = lattice(kind, N, S)
            print(kind, "N=%-5d    position" % N, np.quantile(p, qs).round(3), "mean", p.mean().round(4))
            print(kind, "N=%-5d    N w     " % N, np.quantile(w, qs).round(3), "mean", w.mean().round(3))
    ex = rng.exponential(size=200000)
    print("exponential law    N w     ", np.quantile(ex, qs).round(3))
