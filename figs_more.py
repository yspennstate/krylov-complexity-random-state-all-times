"""Figures 20 to 25. python figs_more.py 20 21 ..."""
import sys

import numpy as np
from scipy.linalg import eigh_tridiagonal

from figs import green_p, jacobi_ensemble, plt, rng, save

C = ["#1f618d", "#c0392b", "#1e8449", "#7f8c8d"]


def f20():
    """Densities of theta from two starting values merge."""
    r = rng(20)
    kap, lam, n, h = 1.0, 4.0, 20000, 0.002
    taus = [-5.9, -5.0, -3.0, 0.0]
    start = {"from 0.2": np.full(n, 0.2), "from 9": np.full(n, 9.0)}
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.1), sharey=True)
    tau, k = -6.0, 0
    while k < 4:
        noise = np.sqrt(2 * kap * h) * r.standard_normal(n)
        mu = lam * np.exp(tau)
        for key, th in start.items():
            th = th + noise + h * (kap / np.tanh(np.maximum(th, 0.05)) - 0.5 * mu * np.sinh(np.minimum(th, 12)))
            start[key] = np.abs(th)
        tau += h
        if tau >= taus[k] - h / 2:
            for i, (key, th) in enumerate(start.items()):
                ax[k].hist(th, bins=np.linspace(0, 12, 61), density=True, histtype="step", color=C[i], label=key)
            ax[k].set_title("$\\tau=%g$" % taus[k], fontsize=9)
            ax[k].set_xlabel("$\\theta$")
            k += 1
    ax[0].set_ylabel("density"); ax[0].legend(fontsize=7)
    save(20)


def position_at_energy(d, off, E, eta):
    """Mean stopping place over N of the walk at the energies E."""
    N = len(d)
    m = green_p(d, off, E + 1j * eta)
    p = eta * np.abs(m) ** 2 / m.imag
    surv = np.cumprod(1 - p, axis=0)
    return surv[:-1].sum(axis=0) / N


def f21():
    """Two energies decouple when they are many level spacings apart."""
    r = rng(21)
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    for i, N in enumerate((200, 800)):
        sep = np.r_[0, 0.5, 1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48]
        E = np.r_[0.5, 0.5 + 2 * np.pi * sep[1:] / (N * np.sqrt(4 - 0.25))]
        vals = np.array([position_at_energy(*jacobi_ensemble(N, 2, r), E, 0.5 / N) for _ in range(1200)])
        corr = [np.corrcoef(vals[:, 0], vals[:, j])[0, 1] for j in range(len(sep))]
        ax.plot(sep, corr, "o-", color=C[i], ms=3, label="$N=%d$" % N)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("energy difference in mean level spacings")
    ax.set_ylabel("correlation of the walks"); ax.legend(fontsize=7)
    save(21)


def f22():
    """Densities and shares for the Gaussian and quartic potentials."""
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    w = np.linspace(0, 1, 4001)
    for i, g in enumerate((0, 1, 4)):
        R = (lambda s: s) if g == 0 else (lambda s, g=g: (np.sqrt(1 + 12 * g * s) - 1) / (6 * g))
        b0 = np.sqrt(R(1.0))

        def share(e):
            xE = 1 - (e ** 2 / 4 + 3 * g * e ** 4 / 16)
            u = xE * (1 - w ** 2)
            f = np.empty_like(w)
            f[1:] = 2 * xE * w[1:] / (np.pi * np.sqrt(4 * R(1 - u[1:]) - e ** 2))
            f[0] = f[1]
            cum = np.r_[0, np.cumsum((f[1:] + f[:-1]) / 2 * np.diff(w))]
            return u, 1 - cum / cum[-1], cum[-1]

        E = np.linspace(-2 * b0, 2 * b0, 203)[1:-1]
        ax[0].plot(E, [share(e)[2] for e in E], color=C[i], label="$g=%d$" % g)
        u, F, _ = share(0.0)
        ax[1].plot(u, F, color=C[i])
        u, F, _ = share(1.2 * b0)
        ax[1].plot(u, F, color=C[i], ls="--")
    ax[0].set_xlabel("$E$"); ax[0].set_ylabel("$\\rho(E)$"); ax[0].legend(fontsize=7)
    ax[1].set_xlabel("$x$"); ax[1].set_ylabel("$F_E(x)$")
    save(22)


def f23():
    """One unitary matrix: the complexity and its increments."""
    r = rng(23)
    N, T = 200, 500
    U = np.eye(N, dtype=complex)
    for j in range(N - 1):
        a = np.sqrt(r.beta(1.0, N - 1 - j)) * np.exp(2j * np.pi * r.random())
        rho = np.sqrt(1 - abs(a) ** 2)
        left, right = U[:, j].copy(), U[:, j + 1].copy()
        U[:, j], U[:, j + 1] = left * np.conj(a) + right * rho, left * rho - right * a
    U[:, N - 1] *= np.exp(2j * np.pi * r.random())
    psi = np.zeros(N, dtype=complex); psi[0] = 1
    K = np.zeros(T + 1)
    for t in range(1, T + 1):
        psi = U @ psi
        K[t] = np.arange(N) @ np.abs(psi) ** 2
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].plot(np.arange(T + 1) / N, K / N, color=C[0], lw=0.8, label="one matrix")
    ax[0].plot([0, 0.6], [0, 0.6], "k--", lw=0.8, label="unit speed")
    ax[0].set_xlabel("$t/N$"); ax[0].set_ylabel("$K(t)/N$"); ax[0].legend(fontsize=7)
    ax[1].plot(np.arange(1, T + 1) / N, np.diff(K), color=C[0], lw=0.6)
    ax[1].axhline(1, color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("$t/N$"); ax[1].set_ylabel("$K(t)-K(t-1)$")
    save(23)


def f24():
    """The walk on a tree."""
    r = rng(24)
    n, E, eta = 26, 0.3, 0.15
    parent = [-1] + [int(r.integers(max(0, v - 6), v)) for v in range(1, n)]
    t = np.r_[0.0, r.uniform(0.5, 1.4, n - 1)]
    a = r.normal(0, 0.8, n)
    H = np.diag(a)
    for v in range(1, n):
        H[v, parent[v]] = H[parent[v], v] = t[v]
    z = E + 1j * eta
    G = np.linalg.solve(H - z * np.eye(n), np.eye(n)[0])
    m = np.zeros(n, dtype=complex)
    below = np.zeros(n, dtype=complex)
    flux = np.zeros(n)
    for v in range(n - 1, -1, -1):
        m[v] = 1.0 / (a[v] - z - below[v])
        if v:
            below[parent[v]] += t[v] ** 2 * m[v]
            flux[parent[v]] += t[v] ** 2 * m[v].imag
    reach = np.zeros(n); reach[0] = 1
    for v in range(1, n):
        reach[v] = reach[parent[v]] * t[v] ** 2 * m[v].imag / (eta + flux[parent[v]])
    stop = reach * eta / (eta + flux)
    kids = [[w for w in range(1, n) if parent[w] == v] for v in range(n)]
    pos, leaf = {}, [0]

    def place(v, depth):
        if not kids[v]:
            pos[v] = (leaf[0], -depth); leaf[0] += 1
        else:
            for w in kids[v]:
                place(w, depth + 1)
            pos[v] = (np.mean([pos[w][0] for w in kids[v]]), -depth)

    place(0, 0)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.9), gridspec_kw={"width_ratios": [1.3, 1]})
    for v in range(1, n):
        ax[0].plot(*zip(pos[v], pos[parent[v]]), color=C[3], lw=0.8, zorder=1)
    ax[0].scatter([pos[v][0] for v in range(n)], [pos[v][1] for v in range(n)], s=12 + 900 * stop, color=C[0], zorder=2)
    ax[0].axis("off"); ax[0].set_title("area: probability of stopping", fontsize=9)
    ax[1].bar(range(n), eta * np.abs(G) ** 2 / m[0].imag, color="#aab7b8", label="from the Green function")
    ax[1].plot(range(n), stop, "k.", label="walk")
    ax[1].set_xlabel("vertex"); ax[1].set_ylabel("probability"); ax[1].legend(fontsize=7)
    save(24)


def f25():
    """The phase of the reflection coefficient at the first site is uniform."""
    r = rng(25)
    N, E, lam0 = 400, 0.8, 1.0
    q = np.arccos(-E / 2)
    z = E + 0.5j * lam0 / N
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    out = []
    for _ in range(20000):
        d, off = jacobi_ensemble(N, 2, r)
        m = green_p(d, off, np.array(z))[0]
        out.append((m - np.exp(1j * q)) / (m - np.exp(-1j * q)))
    out = np.array(out)
    ax[0].plot(out.real[:4000], out.imag[:4000], ".", ms=1.2, color=C[0])
    th = np.linspace(0, 2 * np.pi, 200)
    ax[0].plot(np.cos(th), np.sin(th), "k", lw=0.6); ax[0].set_aspect("equal")
    ax[0].set_title("$r_0$ for 4000 matrices", fontsize=9)
    ax[1].hist(np.angle(out), bins=30, density=True, color="#aab7b8")
    ax[1].axhline(1 / (2 * np.pi), color="k", ls="--", lw=0.8)
    ax[1].set_xlabel("phase of $r_0$"); ax[1].set_ylabel("density")
    save(25)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        globals()["f%02d" % int(k)]()
        print("f%s done" % k, flush=True)
