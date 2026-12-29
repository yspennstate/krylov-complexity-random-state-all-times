"""Closed form of Medina-Guerra, Gornyi and Gefen (arXiv 2611.37895, eqs. 2-3) for the long time average of the circular
ensembles, against the values of this program, and the threshold beta of the equal weights peak."""
import numpy as np
from scipy.optimize import brentq
from scipy.special import digamma


def P(beta, N=2_000_000):
    mu, q = 1 + beta / 2, float(beta)
    b = (mu + np.sqrt(mu * mu + 2 * q)) / 2
    n = np.arange(N - 1, dtype=float)
    ratio = np.cumprod(np.concatenate(([1.0], (mu + 1 + n) / (b + 2 + n))))
    t = b / (b + np.arange(N)) * ratio
    p = b - mu + 2                                   # t_n ~ C n^-p
    total = t.sum() + t[-1] * (N - 0.5) / (p - 1)    # integral estimate of the tail
    return 1 - mu / (b * (b + 1)) * total


for beta in (1, 2, 4):
    print("beta %d: their P(beta) = %.5f" % (beta, P(beta)))
eps = lambda x: digamma(1 + x / 2) - np.log(x / 2)
b0 = brentq(lambda x: eps(x) - (np.log(2) - 0.5), 4, 6)
print("threshold beta0 = %.5f; eps(4.83) = %.6f; log 2 - 1/2 = %.6f" % (b0, eps(4.83), np.log(2) - 0.5))
