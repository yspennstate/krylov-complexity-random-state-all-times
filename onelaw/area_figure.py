"""Table of c, A and A + c^2/2, and the figure of the margin against beta."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from area_ode import c_and_area

HERE = os.path.dirname(os.path.abspath(__file__))


def values(beta, n=300000):
    c, area, _ = c_and_area(beta, n=n, lo=-min(90.0, 300 / (1 + beta / 2)))
    return c, area


print("beta        c            A       A + c^2/2")
for beta in (0.2, 0.3, 0.5, 1, 2, 4, 7):
    c, area = values(beta)
    print("%-5g %.6f  %.6f  %+.6f" % (beta, c, area, area + c * c / 2))

betas = np.concatenate([np.linspace(0.12, 1, 45), np.linspace(1.15, 12, 75)])
margin = np.array([v[1] + v[0] ** 2 / 2 for v in (values(b, 100000) for b in betas)])
fig, ax = plt.subplots(figsize=(7.2, 3.8))
ax.plot(betas, margin, lw=2, label=r"$(c_\beta^2-\int v_1v_2\,d\pi)/2$")
ax.axhline(1 / 24, color="gray", ls="--", lw=1, label=r"value $1/24$ without noise ($\beta=\infty$)")
ax.axhline(0, color="black", lw=0.8)
ax.fill_between(betas, margin, 0, where=margin > 0, alpha=0.15)
ax.set_xscale("log")
ax.set_xticks([0.2, 0.3, 0.5, 1, 2, 4, 7, 12])
ax.set_xticklabels(["0.2", "0.3", "0.5", "1", "2", "4", "7", "12"])
ax.minorticks_off()
ax.set_xlabel(r"$\beta$")
ax.set_ylabel("margin of the area test")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(HERE, "..", "figs", "f28.pdf"))
np.savetxt(os.path.join(HERE, "area_figure.csv"), np.c_[betas, margin], delimiter=",", header="beta,margin")
