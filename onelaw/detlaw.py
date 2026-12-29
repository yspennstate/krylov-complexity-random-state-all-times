"""The law of Y_lambda without sampling: P(Y_lambda > y) from two one-dimensional parabolic equations.

In the limit the chain |h_k|^2 = R is a diffusion.  With cosh(rho) = (1 + R)/(1 - R) and s = 1 - k/N running
from 0 (the last site) to 1 (the first),

    d rho = ((2/(beta s)) coth rho - (lambda/2) sinh rho) ds + (2/sqrt(beta s)) dW,

which is reversible at each fixed s for the density sinh(rho) exp(-(beta s lambda/4) cosh rho), and

    P(Y_lambda > y) = E exp( -(lambda/2) int_{1-y}^1 cosh(rho_s) ds ).

So it is the pairing at s = 1 - y of the law p of rho_s (forward from the entrance at s = 0) with
V(s, rho) = E[exp(-(lambda/2) int_s^1 cosh rho) | rho_s = rho] (backward from V = 1 at s = 1).
Both are solved by Crank-Nicolson with a finite-volume generator, on a grid uniform in log s.  The only
errors are those of the grid, of the start at s = s0 and of the cut at rho_max.
"""
import numpy as np
from scipy.linalg import solve_banded

beta = 2.0


def y_law(lam, grid=1000, cells=1200, steps=2400, s0=1e-5, b=None):
    """P(Y_lam > y) on y = k/grid, k = 0..grid."""
    b = beta if b is None else b
    top = np.arccosh(1 + 160 / (b * s0 * lam))
    h = top / cells
    rho = (np.arange(cells) + 0.5) * h
    face = np.arange(1, cells) * h
    q = np.cosh(rho)
    s = np.exp(np.linspace(np.log(s0), 0.0, steps + 1))

    def density(x, sm):                          # logarithm, to avoid underflow in the ratios
        return x + np.log1p(-np.exp(-2 * x)) - np.log(2) - b * sm * lam / 4 * (np.cosh(x) - 1)

    def rates(sm):
        D = 2 / (b * sm)
        lm, lf = density(rho, sm), density(face, sm)
        up = D / h ** 2 * np.exp(np.minimum(lf - lm[:-1], 50))
        down = D / h ** 2 * np.exp(np.minimum(lf - lm[1:], 50))
        return up, down

    def step(v, up, down, ds, kill, transpose):
        """one Crank-Nicolson step for G = L - kill (or its transpose)"""
        diag = -kill * np.ones(cells)
        diag[:-1] -= up
        diag[1:] -= down
        sup, sub = (down, up) if transpose else (up, down)
        ab = np.zeros((3, cells))
        ab[0, 1:] = -ds / 2 * sup
        ab[1] = 1 - ds / 2 * diag
        ab[2, :-1] = -ds / 2 * sub
        if transpose:                            # p (I - ds/2 L)^-1 (I + ds/2 L): solve first, then multiply
            w = solve_banded((1, 1), ab, v)
        else:
            w = v
        out = (1 + ds / 2 * diag) * w
        out[:-1] += ds / 2 * sup * w[1:]
        out[1:] += ds / 2 * sub * w[:-1]
        return out if transpose else solve_banded((1, 1), ab, out)

    ds = np.diff(s)
    mids = (s[1:] + s[:-1]) / 2

    V = np.empty((steps + 1, cells), np.float32)         # single precision is enough for the pairing
    v = np.ones(cells)
    V[steps] = v
    for n in range(steps - 1, -1, -1):
        v = step(v, *rates(mids[n]), ds[n], lam * q / 2, False)
        V[n] = v

    p = np.exp(density(rho, s0) - np.max(density(rho, s0)))
    p /= p.sum()
    surv = np.empty(steps + 1)
    surv[0] = p @ V[0]
    for n in range(steps):
        p = step(p, *rates(mids[n]), ds[n], 0.0, True)
        surv[n + 1] = p @ V[n + 1]

    y = np.linspace(0, 1, grid + 1)
    out = np.interp(1 - y, s, surv, left=0.0)
    out[0], out[-1] = 1.0, 0.0
    return out


def mean(law):
    return float(np.sum((law[1:] + law[:-1]) / 2) / (len(law) - 1))


if __name__ == "__main__":
    import time

    t0 = time.time()
    for lam in (1.0, 4.0):
        for cells, steps, s0 in ((600, 1200, 1e-4), (900, 1800, 1e-5), (1200, 2400, 1e-5), (1200, 2400, 1e-6)):
            print("lam %g cells %d steps %d s0 %g mean %.6f (%.0f s)"
                  % (lam, cells, steps, s0, mean(y_law(lam, 2000, cells, steps, s0)), time.time() - t0), flush=True)
