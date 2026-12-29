"""Second round of the universality test: larger N, two rates, a finer table, and the Gaussian formula as control."""
import time

import numpy as np

import universality as u

t = time.time()
lams = np.r_[0.02, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.3, 2.6, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0,
             12.0, 14.0, 17.0, 20.0]
u.rng = np.random.default_rng(11)
table = [u.y_law(lam, draws=6000) for lam in lams]
print("law of Y tabulated (%.0f s)" % (time.time() - t), flush=True)
for lam0 in (1.0, 4.0):
    u.lam0 = lam0
    for g in (0.0, 4.0):
        p, _ = u.prediction(g, lams, table)
        print("lam0 %.0f g %.1f prediction %.5f" % (lam0, g, p), flush=True)
        rows = []
        for N, samples in ((200, 200), (400, 100), (800, 40)):
            m, se, _ = u.sample(g, N, samples)
            rows.append((N, m, se))
            print("lam0 %.0f g %.1f N %3d measured %.5f +- %.5f difference %+.5f (%.0f s)"
                  % (lam0, g, N, m, se, m - p, time.time() - t), flush=True)
        A = np.array([[1.0, 1.0 / N] for N, _, _ in rows])
        W = np.array([1.0 / se for _, _, se in rows])
        y = np.array([m for _, m, _ in rows])
        coef = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)[0]
        cov = np.linalg.inv((A * W[:, None]).T @ (A * W[:, None]))
        print("lam0 %.0f g %.1f extrapolated %.5f +- %.5f prediction %.5f"
              % (lam0, g, coef[0], np.sqrt(cov[0, 0]), p), flush=True)
