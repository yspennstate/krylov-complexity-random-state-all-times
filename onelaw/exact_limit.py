"""Large-N limit of N^2 (t - t(t+1)/2N - E K(t)) from the exact expansion, to test g(tau) = tau - tau^2/2 - tau^3/12."""
import time
from fractions import Fraction

from exact_K import expected_K, propagate

start = time.time()
values = []
for t in range(1, 11):
    amps = propagate(t)
    out = []
    for N in (10 ** 5, 10 ** 6):
        K = expected_K(t, N, 2, amps)
        out.append((t - Fraction(t * (t + 1), 2 * N) - K) * N * N)
    lim = float((10 * out[1] - out[0]) / 9)                  # remove the 1/N term
    values.append(lim)
    print("t=%2d  limit of N^2 (t - t(t+1)/2N - E K) = %.6f   over t^3: %.5f   (%.0f s)"
          % (t, lim, lim / t ** 3, time.time() - start), flush=True)
    if len(values) >= 4:
        d = [values[-1], values[-2], values[-3], values[-4]]
        third = d[0] - 3 * d[1] + 3 * d[2] - d[3]
        print("       third difference / 6 (tends to the t^3 coefficient):", round(third / 6, 6), flush=True)
    if time.time() - start > 200:
        break
