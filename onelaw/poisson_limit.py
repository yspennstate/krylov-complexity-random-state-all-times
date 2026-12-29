"""beta -> 0 limit of the circular ensembles. Claim: with time tau = (beta/2) s and g_beta = (beta/2) G,
int_0^inf L e^{-L s} G(s) ds = F(L) = sup_v {2 v_1 - sum_m [ m^2 (v_m - v_{m+1})^2 + L m v_m^2 ]},
so G'(s) is the probability to sit in state 1 of the birth-death chain with rates m -> m+1: m, m -> m-1: (m-1)^2/m,
and G(inf) = zeta(2).  Checks: (a) c_beta/(beta/2) -> zeta(2) from the closed form of the long time average,
(b) F(L) against direct sampling of the random coefficients at small beta."""
import numpy as np


def F(L, M=200_000):
    """(M0 + L diag(m))^{-1}_{11} by the backward recursion, the matrix cut at size M."""
    d = L * M + M * M + (M - 1) ** 2
    for m in range(M - 1, 0, -1):
        d = L * m + m * m + (m - 1) ** 2 - m ** 4 / d
    return 1 / d


def c(beta, terms=4_000_000):
    """1 - mu / (b (b+1)) 3F2(1, b, mu+1; b+1, b+2; 1), the series summed with an integral tail."""
    m = 1 + beta / 2
    b = (m + np.sqrt(m * m + 2 * beta)) / 2
    n = np.arange(terms - 1, dtype=float)
    ratio = np.cumprod(np.concatenate(([1.0], (m + 1 + n) / (b + 2 + n))))
    t = b / (b + np.arange(terms)) * ratio
    return 1 - m / (b * (b + 1)) * (t.sum() + t[-1] * (terms - 0.5) / (b - m + 1))


print("zeta(2) = %.6f" % (np.pi ** 2 / 6))
for beta in (0.2, 0.05, 0.01, 0.002):
    print("beta", beta, " c/(beta/2) = %.6f" % (c(beta) / (beta / 2)))

for M in (20000, 200000):
    print("continued fraction, cut %d:" % M, " ".join("F(%g) = %.5f" % (L, F(L, M)) for L in (0.1, 1, 4)))


def sample(beta, N, sites, L, draws, angles, seed):
    """E Y / (beta/2) at geometric time x = exp(-lambda/N), lambda = 2 L / beta, by the walk representation."""
    rng = np.random.default_rng(seed)
    lam = 2 * L / beta
    x = np.exp(-lam / N)
    k = np.arange(sites)
    total = 0.0
    for _ in range(draws):
        r2 = rng.beta(1.0, beta * (N - 1 - k) / 2, (angles, sites))
        a = np.sqrt(r2) * np.exp(2j * np.pi * rng.random((angles, sites)))
        z = np.sqrt(x) * np.exp(2j * np.pi * rng.random(angles))
        f = np.zeros(angles, complex)
        h = np.empty((angles, sites), complex)
        for j in range(sites - 1, -1, -1):
            f = (a[:, j] + z * f) / (1 + np.conj(a[:, j]) * z * f)
            h[:, j] = z * f
        p = (1 - x) / (1 - np.abs(h) ** 2)
        reF = ((1 + h[:, 0]) / (1 - h[:, 0])).real
        survive = np.cumprod(1 - p, axis=1)
        total += (reF * survive.sum(axis=1)).mean()          # E X = sum_n P(X > n)
    return total / draws / N / (beta / 2)


for L in (1.0, 4.0):
    for beta, N, sites in ((0.04, 2000, 700), (0.01, 16000, 1400)):
        v = [sample(beta, N, sites, L, 40, 500, 100 * s + 7) for s in range(3)]
        print("L %g beta %g N %d: sampled %.4f +- %.4f, continued fraction %.4f"
              % (L, beta, N, np.mean(v), np.std(v) / np.sqrt(2), F(L)))

# much larger N (it only enters the coefficient law and x): the gap closes
for L in (1.0, 4.0):
    v = [sample(0.002, 200_000, 2600, L, 8, 400, 100 * s + 11) for s in range(3)]
    print("L %g beta 0.002 N 200000: sampled %.4f +- %.4f, continued fraction %.4f"
          % (L, np.mean(v), np.std(v) / np.sqrt(2), F(L)))
