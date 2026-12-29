"""Which small sets of integer rates still give a certificate (values of L from the plain solver)."""
from itertools import combinations

import numpy as np
from scipy.linalg import solve_banded  # noqa: F401  (kept so that the thread settings apply before use)

import peak_certificate as C

ALL = list(C.RATES)
full = {beta: C.values(beta, M=3000, per_decade=300) for beta in (1, 2, 4)}
best = {}
for size in (3, 4, 5, 6):
    rows = []
    for sub in combinations(range(len(ALL)), size):
        C.RATES = [ALL[i] for i in sub]
        worst, total = 1e9, 0
        for beta in (1, 2, 4):
            L = full[beta][list(sub)]
            c = C.best(L, 10)
            if c is None:
                worst = -1
                break
            margin = float(c @ L) - C.PLATEAU[beta]
            worst = min(worst, margin / np.abs(c).sum())      # tolerated error per value
            total = max(total, np.abs(c).sum())
        rows.append((worst, C.RATES, total))
    rows.sort(reverse=True)
    print(size, "rates:", [(r[1], "%.2e" % r[0], "%.0f" % r[2]) for r in rows[:3]], flush=True)
