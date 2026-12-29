"""Check: for a chain with a = 0, b constant, the second variation of tr V(J) at wavenumber 2q equals the
polynomial factor h(E) of the equilibrium density, E = 2 b cos q.

Claimed, with filling s = b <V'(2b cos) cos>:
  entries a:  d2 tr V per site = h(E),
  entries b:  d2 tr V per site + 2 s / b^2 = 4 h(E)       (the second term comes from the factor b^(beta s N)),
and no a-b term.  h(E) = <(V'(E) - V'(2b cos t)) / (E - 2b cos t)>.
Computed here by second differences of tr V on a periodic chain of length L, which uses nothing of the proof.
"""
import numpy as np

L = 48
POTENTIALS = {"quartic": [0, 0.5, 0, 1.0], "sextic": [0, 0.3, 0, 0.2, 0, 0.7], "octic": [0, 1.0, 0, 0.1, 0, 0.0, 0, 0.4]}
# coefficients c[m] of V(x) = sum_m c[m] x^(m+1)


def trV(a, b, c):
    J = np.diag(a) + np.diag(b[:-1], 1) + np.diag(b[:-1], -1)
    J[0, -1] += b[-1]
    J[-1, 0] += b[-1]
    ev = np.linalg.eigvalsh(J)
    return sum(cm * np.sum(ev ** (m + 1)) for m, cm in enumerate(c))


def hessian(kind_i, kind_j, wave, b0, c, eps=1e-3):
    """Per site value of d2 tr V along the Fourier modes cos(wave n), sin(wave n)."""
    n = np.arange(L)
    total = 0.0
    for mode in (np.cos(wave * n), np.sin(wave * n)):
        vals = {}
        for si in (1, -1):
            for sj in (1, -1):
                a, b = np.zeros(L), np.full(L, b0)
                for kind, sign in ((kind_i, si), (kind_j, sj)):
                    if kind == "a":
                        a = a + sign * eps * mode
                    else:
                        b = b + sign * eps * mode
                vals[si, sj] = trV(a, b, c)
        total += (vals[1, 1] - vals[1, -1] - vals[-1, 1] + vals[-1, -1]) / (4 * eps ** 2)
    return total / L                      # cos^2 + sin^2 = 1 at every site


t = 2 * np.pi * (np.arange(4000) + 0.5) / 4000
for name, c in POTENTIALS.items():
    dV = lambda x: sum(cm * (m + 1) * x ** m for m, cm in enumerate(c))
    for b0 in (0.4, 0.9):
        s = b0 * np.mean(dV(2 * b0 * np.cos(t)) * np.cos(t))
        for j in (3, 7, 11, 19):
            wave = 2 * np.pi * j / L          # = 2q
            E = 2 * b0 * np.cos(wave / 2)
            h = np.mean((dV(E) - dV(2 * b0 * np.cos(t))) / (E - 2 * b0 * np.cos(t)))
            ha = hessian("a", "a", wave, b0, c)
            hb = hessian("b", "b", wave, b0, c) + 2 * s / b0 ** 2
            hab = hessian("a", "b", wave, b0, c)
            print("%-7s b=%.1f 2q=%.3f h=%.6f a: %.6f b/4: %.6f ab: %.1e" % (name, b0, wave, h, ha, hb / 4, abs(hab)))
