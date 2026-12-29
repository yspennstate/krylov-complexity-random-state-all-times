"""Late-time values from the Gamma law of Proposition 7.

With u_c = (c + x - L)^-1 1, the circular late value is <u_1> and the Gaussian one is (3/4) * 2 <u_2>.
"""
import numpy as np
from scipy.linalg import solve_banded

for beta in (1, 2, 4):
    kap = 2.0 / beta
    for M in (4000, 8000):
        z = np.linspace(-25, 6, M)
        h = z[1] - z[0]
        x = np.exp(z)
        drift = 1 + kap - x
        up = kap / h ** 2 + np.maximum(drift, 0) / h
        low = kap / h ** 2 + np.maximum(-drift, 0) / h
        up[-1] = 0
        low[0] = 0
        w = np.exp((1 / kap + 1) * z - x / kap)
        out = []
        for c in (1, 2):
            ab = np.zeros((3, M))
            ab[0, 1:] = -up[:-1]
            ab[1] = c + x + up + low
            ab[2, :-1] = -low[1:]
            u = solve_banded((1, 1), ab, np.ones(M))
            out.append(np.sum(w * u) / np.sum(w))
        print("beta %d M %d circle late %.4f h late %.4f Gaussian late %.4f"
              % (beta, M, out[0], 2 * out[1], 1.5 * out[1]))
