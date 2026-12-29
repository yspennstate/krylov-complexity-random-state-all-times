"""The circular beta ensemble as a circuit: one time step is a staircase of N-1 two-mode gates and one phase.
Gate k couples modes k, k+1 with |alpha_k|^2 ~ Beta(1, beta (N-1-k) / 2) and uniform phase (Killip-Nenciu), so the
Krylov position of a single excitation started in mode 0 is its mean mode number. Computes E K(n) for the coherent
circuit, for complete dephasing between steps (p -> |G|^2 p) and the front bound n E h_n, and draws figs/f26.pdf."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

N, DRAWS, ROUNDS = 24, 1500, 96
HERE = os.path.dirname(os.path.abspath(__file__))


def staircase(rng, beta):
    """DRAWS matrices G = Theta_0 Theta_1 ... Theta_{N-2} Theta_{N-1}."""
    G = np.broadcast_to(np.eye(N, dtype=complex), (DRAWS, N, N)).copy()
    for k in range(N - 1):                       # multiply on the right: only columns k, k+1 change
        r2 = rng.beta(1.0, beta * (N - 1 - k) / 2, DRAWS)
        a = np.sqrt(r2) * np.exp(2j * np.pi * rng.random(DRAWS))
        rho = np.sqrt(1 - r2)
        x, y = G[:, :, k].copy(), G[:, :, k + 1].copy()
        G[:, :, k] = x * np.conj(a)[:, None] + y * rho[:, None]
        G[:, :, k + 1] = x * rho[:, None] - y * a[:, None]
    G[:, :, N - 1] *= np.exp(2j * np.pi * rng.random(DRAWS))[:, None]
    return G


def curves(beta, seed):
    rng = np.random.default_rng(seed)
    G = staircase(rng, beta)
    M = np.abs(G) ** 2
    assert np.abs(M.sum(axis=1) - 1).max() < 1e-9 and np.abs(M.sum(axis=2) - 1).max() < 1e-9
    site = np.arange(N)
    psi = np.zeros((DRAWS, N), complex)
    psi[:, 0] = 1
    p = np.zeros((DRAWS, N))
    p[:, 0] = 1
    coherent, dephased, spread = [0.0], [0.0], []
    front_c, front_d = [1.0], [1.0]
    for n in range(1, ROUNDS + 1):
        psi = np.einsum("dij,dj->di", G, psi)
        p = np.einsum("dij,dj->di", M, p)
        q = np.abs(psi) ** 2
        coherent.append((q @ site).mean())
        dephased.append((p @ site).mean())
        if n < N:
            front_c.append(q[:, n].mean())
            front_d.append(p[:, n].mean())
    # the front population does not see the noise: one path reaches mode n at step n
    assert np.allclose(front_c, front_d, rtol=1e-9)
    kap = 2 / beta
    h = np.cumprod([(N - 1 - k) / (N - 1 - k + kap) for k in range(N - 1)])
    bound = np.arange(1, N) * h
    return np.array(coherent), np.array(dephased), bound, np.array(front_c[1:]), h


fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
for ax, beta in zip(axes, (8, 2)):
    coh, dep, bound, front, h = curves(beta, 20261225 + beta)
    n = np.arange(ROUNDS + 1)
    ax.plot(n, coh, color="C0", label="coherent circuit")
    ax.plot(n, dep, color="C1", ls="--", label="dephased after every step")
    ax.plot(np.arange(1, N), bound, color="C3", marker=".", ls="none", label=r"$n\,\mathbb{E}\,h_n$")
    ax.axhline((N - 1) / 2, color="0.4", lw=0.8)
    ax.set_title(r"$\beta=%d$" % beta)
    ax.set_xlabel("step $n$")
    print("beta %d: max coherent %.2f, max dephased %.2f, max front bound %.2f, (N-1)/2 = %.1f, late coherent %.2f,"
          " late dephased %.2f, largest |sampled front - product| %.4f"
          % (beta, coh.max(), dep.max(), bound.max(), (N - 1) / 2, coh[-24:].mean(), dep[-24:].mean(),
             np.abs(front - h).max()))
axes[0].set_ylabel("mean mode number")
axes[0].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(HERE, "..", "figs", "f26.pdf"))
fig.savefig(os.path.join(HERE, "staircase_experiment.png"), dpi=110)
