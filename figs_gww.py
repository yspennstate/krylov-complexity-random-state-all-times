"""Figure 26: the Gross-Witten-Wadia ensemble. Moduli of the Verblunsky coefficients, the law of the position, and the
distance to the limit against N (read from ../onelaw/gww2.out)."""
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "onelaw"))
import gww
import gww2
import universality as un
import lim_exact

fig, ax = plt.subplots(1, 3, figsize=(10.2, 3.0))
rng = np.random.default_rng(7)
for t, col in ((2.0, "C0"), (0.5, "C3")):
    chain = gww.Chain(600, t, rng)
    chain.sweep(1500)
    u = np.arange(599) / 600
    ax[0].plot(u, chain.r[1:-1], ".", ms=2, color=col)
    ax[0].plot(u, np.sqrt(np.clip(1 - (1 - u) / t, 0, None)), "k", lw=0.8)
    ax[0].plot([], [], ".", color=col, label="$t=%g$" % t)
ax[0].set_xlabel("$k/N$")
ax[0].set_ylabel(r"$|\alpha_k|$")
ax[0].legend(frameon=False)

lams, table = lim_exact.dense_table()
lam0, N = 4.0, 400
ys = np.linspace(0, 0.8, 41)
ygrid = np.linspace(0, 1, len(table[0]))
for t, col in ((2.0, "C0"), (0.5, "C3")):
    theta = -np.pi + (np.arange(400) + 0.5) * 2 * np.pi / 400
    law, bare = np.zeros_like(ys), np.zeros_like(ys)
    for th in theta:
        rho = float(gww.rho_s(th, 1.0, t))
        if rho <= 0:
            continue
        xE = 1 - min(1.0, t * np.cos(th / 2) ** 2)
        F = np.clip(1 - gww.rho_s(th, 1 - np.minimum(ys, xE), t) / rho, 0, 1)
        lam = 2 * np.pi * rho * lam0
        j = np.clip(np.searchsorted(lams, lam) - 1, 0, len(lams) - 2)
        w = (lam - lams[j]) / (lams[j + 1] - lams[j])
        P = ((1 - w) * np.interp(F, ygrid, table[j]) + w * np.interp(F, ygrid, table[j + 1])) * (ys < xE)
        law += 2 * np.pi / 400 * rho * P * np.exp(-lam0 * ys / 2)
        bare += 2 * np.pi / 400 * rho * P
    chain = gww.Chain(N, t, rng)
    chain.sweep(1500)
    num, den = np.zeros(len(ys)), 0.0
    for i in range(300):
        chain.sweep(8)
        angle = (np.arange(96) + rng.random()) * 2 * np.pi / 96
        weight, surv = gww2.survival(chain.alpha(), 1 - lam0 / N, angle)
        num += (surv[np.round(ys * N).astype(int)] * weight).mean(axis=1)
        den += weight.mean()
    ax[1].plot(ys, law, color=col, label="$t=%g$" % t)
    ax[1].plot(ys, bare, "--", color=col, lw=0.8)
    ax[1].plot(ys[::2], (num / den)[::2], "o", ms=3, mfc="none", color=col)
ax[1].set_xlabel("$y$")
ax[1].set_ylabel(r"$\mathbb{P}(X\geq yN)$")
ax[1].legend(frameon=False)

# measured values from gww2.out, distance to the computed limit
rows = re.findall(r"t (\S+) lam0 4 N (\d+) measured (\S+) \+- (\S+) difference",
                  open(os.path.join(HERE, "..", "onelaw", "gww2.out")).read())
for t, col in (("2.0", "C0"), ("0.5", "C3")):
    limit = gww.prediction(float(t), 4.0, lams, table)[0]
    n, d, err = map(np.array, zip(*[(int(n), limit - float(v), float(e)) for tt, n, v, e in rows if tt == t]))
    ax[2].errorbar(n, d, err, fmt="o-", ms=3, color=col, label="$t=%g$" % float(t))
ax[2].plot([100, 800], [0.01, 0.00125], "k:", lw=0.8)
ax[2].set_xscale("log")
ax[2].set_yscale("log")
ax[2].set_xlabel("$N$")
ax[2].set_xticks([100, 200, 400, 800], ["100", "200", "400", "800"])
ax[2].minorticks_off()
ax[2].set_ylabel(r"limit $-$ $\mathbb{E}X/N$")
ax[2].legend(frameon=False)
plt.tight_layout()
plt.savefig(os.path.join(HERE, "figs", "f29.pdf"))
print("ok")
