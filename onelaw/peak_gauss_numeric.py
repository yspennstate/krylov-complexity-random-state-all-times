"""Gaussian ensembles, a plain computation independent of peak_gauss_theorem.py (other solver, no truncation from both
sides): gbar(r) = int rho(E) (1 - E^2/4) hbar(r sqrt(4 - E^2)) dE with hbar(lam) = 1 - sum_m a_m(lam), the semicircle
rho on [-2, 2]. It is compared with the certified enclosures written by peak_gauss_theorem.py. hbar is computed on a
grid which is fine up to the largest argument used."""
import re

import numpy as np

from hamiltonian_ode import moments

RATES = [1, 3, 8, 16]
grid = np.concatenate([np.geomspace(0.002, 0.1, 12), np.linspace(0.15, 4, 60), np.linspace(4.2, 32, 110)])

if __name__ == "__main__":
    th = (np.arange(4000) + 0.5) * np.pi / 4000                    # E = 2 cos th, rho dE = (2/pi) sin^2 th dth
    weight = (2 / np.pi) * np.sin(th) ** 2 * (np.pi / 4000)
    for beta in (1, 2, 4):
        mass = moments(list(grid), 2.0 / beta, 2, mu0=1e-3, M=3000, per_decade=300)
        hbar = np.array([1 - mass[x] for x in grid])
        L = [np.sum(weight * np.sin(th) ** 2 * np.interp(r * 2 * np.sin(th), grid, hbar)) for r in RATES]
        out = open("peak_gauss_theorem_%d.out" % beta, encoding="utf-8").read()
        enc = [(float(a), float(b)) for a, b in re.findall(r"gbar\(\d+\) in \[([\d.]+), ([\d.]+)\]", out)]
        for r, v, (lo, up) in zip(RATES, L, enc):
            print("beta %d rate %2d plain %.5f certified [%.5f, %.5f] %s" % (beta, r, v, lo, up,
                  "inside" if lo <= v <= up else "OUTSIDE by %.5f" % max(lo - v, v - up)), flush=True)
