"""Figures of 'The Krylov complexity of a random state at all times'.  python figs.py 1 2 3 ...
Theory curves come from onelaw/curves.npz (made by onelaw/invert.py)."""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import eigh_tridiagonal, expm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "onelaw"))
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = {1: "#c0392b", 2: "#1f618d", 4: "#1e8449"}
NAME = {1: "orthogonal", 2: "unitary", 4: "symplectic"}
GNAME = {1: "GOE", 2: "GUE", 4: "GSE"}


def rng(k):
    return np.random.default_rng(1000 + k)


def save(k):
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    plt.tight_layout()
    plt.savefig(os.path.join(HERE, "figs", "f%02d.pdf" % k))
    plt.close("all")


def curves():
    return np.load(os.path.join(HERE, "onelaw", "curves.npz"))


def gauss_theory(taus, h_tab, tau_tab, nodes=600):
    """g_H(tau) = int rho(E) x_E h(tau/sqrt(4-E^2)) dE, E = 2 cos(theta)."""
    th = (np.arange(nodes) + 0.5) * np.pi / nodes
    w = (2 / np.pi) * np.sin(th) ** 2 * (np.pi / nodes)
    x = np.sin(th) ** 2
    return np.array([np.sum(w * x * np.interp(t / (2 * np.sin(th)), tau_tab, h_tab)) for t in taus])


def jacobi_ensemble(N, beta, r):
    d = r.standard_normal(N) * np.sqrt(2.0 / (beta * N))
    off = np.sqrt(r.chisquare(beta * (N - 1 - np.arange(N - 1))) / (beta * N))
    return d, off


def gauss_sim(beta, N, S, taus, r):
    n = np.arange(N) / N
    out = np.zeros((S, len(taus)))
    for s in range(S):
        ev, V = eigh_tridiagonal(*jacobi_ensemble(N, beta, r))
        phase = np.exp(-1j * np.outer(ev, taus * N)) * V[0][:, None]
        out[s] = n @ (np.abs(V @ phase) ** 2)
    return out.mean(axis=0)


def circle_sim(beta, N, S, tmax, r):
    k = np.arange(N - 1)
    r2 = r.beta(1.0, beta * (N - 1 - k) / 2, size=(S, N - 1))
    al = (np.sqrt(r2) * np.exp(2j * np.pi * r.random((S, N - 1)))).T.copy()
    rho = np.sqrt(1 - r2).T.copy()
    last = np.exp(2j * np.pi * r.random(S))
    psi = np.zeros((N, S), dtype=complex)
    psi[0] = 1
    pos = np.arange(N) / N
    out = np.zeros(tmax + 1)
    for t in range(1, tmax + 1):
        psi[-1] *= np.conj(last)
        for j in range(N - 2, -1, -1):
            x, y = psi[j], psi[j + 1]
            new = np.conj(al[j]) * x + rho[j] * y
            y *= -al[j]
            y += rho[j] * x
            psi[j] = new
        out[t] = (pos @ (np.abs(psi) ** 2)).mean()
    return out


def green_p(d, off, z):
    """Stripped Green functions m_k(z) for an array of z."""
    N = len(d)
    m = np.zeros((N,) + np.shape(z), dtype=complex)
    m[N - 1] = 1 / (d[N - 1] - z)
    for k in range(N - 2, -1, -1):
        m[k] = 1 / (d[k] - z - off[k] ** 2 * m[k + 1])
    return m


def f01():
    r = rng(1)
    N, eta = 40, 0.06
    d, off = jacobi_ensemble(N, 2, r)
    m = green_p(d, off, np.array(0.5 + 1j * eta))
    p = eta * np.abs(m) ** 2 / m.imag
    ev, V = eigh_tridiagonal(d, off)
    amp = V * V[0]
    gap = ev[:, None] - ev[None, :]
    law = np.einsum("nj,nk,jk->n", amp, amp, (2 * eta) ** 2 / ((2 * eta) ** 2 + gap ** 2))
    E = np.tan((np.arange(100000) + 0.5) / 100000 * np.pi - np.pi / 2)
    mm = green_p(d, off, E + 1j * eta)
    pi = eta * np.abs(mm) ** 2 / mm.imag
    pi[1:] *= np.cumprod(1 - pi[:-1], axis=0)
    right = (pi * mm[0].imag * (1 + E ** 2)).sum(axis=1) / 100000
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    ax[0].bar(np.arange(N), p, color="#1f618d")
    ax[0].set_xlabel("site $k$"); ax[0].set_ylabel("$p_k$ at $E=0.5$")
    ax[1].plot(np.arange(N), right, color="#1f618d", label="walk of Theorem 1")
    ax[1].plot(np.arange(N), law, "k.", label="time integral")
    ax[1].set_xlabel("site $n$"); ax[1].set_ylabel("$P(X=n)$"); ax[1].legend(fontsize=7)
    save(1)


def f02():
    c = curves()
    tau_tab = c["taus"]
    taus = np.linspace(0, 6, 241)
    for beta in (4, 2, 1):
        sim = gauss_sim(beta, 400, 30, taus, rng(2 + beta))
        plt.plot(taus, sim, color=COL[beta], lw=2.6, alpha=0.35, label=GNAME[beta] + ", $N=400$")
        plt.plot(taus, gauss_theory(taus, c["h%d" % beta], tau_tab), color=COL[beta], lw=1,
                 label=GNAME[beta] + ", limit")
    plt.xlabel("$t/N$"); plt.ylabel("$E\\,K(t)/N$"); plt.legend(ncol=3, fontsize=7, loc="lower right")
    plt.gcf().set_size_inches(6.4, 3.6)
    save(2)


def f03():
    c = curves()
    N = 400
    for beta in (4, 2, 1):
        sim = circle_sim(beta, N, 200, 4 * N, rng(12 + beta))
        plt.plot(np.arange(len(sim)) / N, sim, color=COL[beta], lw=2.6, alpha=0.35,
                 label=NAME[beta] + " ($\\beta=%d$), $N=400$" % beta)
        sel = c["taus"] <= 4
        plt.plot(c["taus"][sel], c["g%d" % beta][sel], color=COL[beta], lw=1, label="limit")
    plt.xlabel("$t/N$"); plt.ylabel("$E\\,K(t)/N$"); plt.legend(ncol=3, fontsize=7, loc="lower right")
    plt.gcf().set_size_inches(6.4, 3.6)
    save(3)


def f04():
    c = curves()
    tau_tab = c["taus"]
    taus = np.linspace(0, 4, 161)
    theory = gauss_theory(taus, c["h2"], tau_tab)
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    for N, S, col in ((50, 1600, "#aab7b8"), (100, 600, "#5d6d7e"), (200, 200, "#1f618d")):
        ax.plot(taus, gauss_sim(2, N, S, taus, rng(20 + N)) - theory, color=col, label="$N=%d$" % N)
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("$t/N$"); ax.set_ylabel("simulation $-$ limit (GUE)"); ax.legend(fontsize=7)
    save(4)


def reflection_chain(beta, N, lam, S, r):
    """R_k of the circular chain for u=k/N, run from the end."""
    x = np.exp(-lam / N)
    R = np.full(S, x)
    out = np.zeros((N, S))
    out[N - 1] = R
    for k in range(N - 2, -1, -1):
        s = r.beta(1.0, beta * (N - 1 - k) / 2, size=S)
        ph = np.exp(2j * np.pi * r.random(S))
        a, h = np.sqrt(s) * ph, np.sqrt(R)
        R = x * np.abs((a + h) / (1 + np.conj(a) * h)) ** 2
        out[k] = R
    return out


def f05():
    N, lam = 4000, 4.0
    R = reflection_chain(2, N, lam, 3, rng(5))
    u = np.arange(N) / N
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for j, col in enumerate(("#1f618d", "#c0392b", "#1e8449")):
        ax[0].plot(u, R[:, j], lw=0.6, color=col)
        p = (lam / N) / (1 - R[:, j])
        ax[1].plot(u, np.concatenate([[1], np.cumprod(1 - p)[:-1]]), lw=1, color=col)
    ax[0].plot(u, np.exp(-lam * (1 - u)), "k--", lw=1)
    ax[0].set_xlabel("$y=k/N$"); ax[0].set_ylabel("$R_k$")
    ax[1].plot(u, (np.exp(-lam * u) - np.exp(-lam)) / (1 - np.exp(-lam)), "k--", lw=1)
    ax[1].set_xlabel("$y$"); ax[1].set_ylabel("probability of passing $y$")
    save(5)


def theta_path(theta0, t0, dt, noise, kap=1.0, lam=4.0):
    th = np.array(theta0, dtype=float)
    out = [th.copy()]
    t = t0
    for xi in noise:
        mu = lam * np.exp(t)
        a = th + np.sqrt(2 * kap * dt) * xi + kap * dt / np.tanh(np.maximum(th, 0.05))
        # implicit in the confining term, by Newton
        y = np.clip(a, 1e-3, 40)
        for _ in range(4):
            y -= (y + 0.5 * mu * dt * np.sinh(y) - a) / (1 + 0.5 * mu * dt * np.cosh(y))
        th = np.abs(y)
        t += dt
        out.append(th.copy())
    return np.array(out)


def f06():
    r = rng(6)
    dt, t0 = 2e-3, -9.0
    n = int(-t0 / dt)
    path = theta_path([0.05, 4.0, 9.0, 14.0], t0, dt, r.standard_normal(n))
    t = t0 + dt * np.arange(n + 1)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for j, col in enumerate(("#1f618d", "#c0392b", "#1e8449", "#7d3c98")):
        ax[0].plot(t, path[:, j], lw=0.6, color=col)
    ax[0].set_xlabel("$\\tau=\\log(\\mu/\\lambda)$"); ax[0].set_ylabel("$\\theta$")
    ax[1].semilogy(t, np.maximum(path[:, 3] - path[:, 0], 1e-14), color="k", lw=0.8)
    ax[1].set_xlabel("$\\tau$"); ax[1].set_ylabel("largest minus smallest")
    save(6)


def f07():
    N = 2000
    fig, ax = plt.subplots(figsize=(6.4, 3.0))
    u = np.arange(N) / N
    for lam, col in ((1.0, "#c0392b"), (4.0, "#1f618d"), (16.0, "#1e8449")):
        R = reflection_chain(2, N, lam, 3000, rng(int(70 + lam)))
        surv = np.cumprod(1 - (lam / N) / (1 - R), axis=0)
        ax.plot(u, surv.mean(axis=1), color=col, label="$\\lambda=%g$" % lam)
        ax.plot(u, (np.exp(-lam * u) - np.exp(-lam)) / (1 - np.exp(-lam)), "--", color=col, lw=0.8)
    ax.set_xlabel("$y$"); ax.set_ylabel("$P(Y_\\lambda>y)$"); ax.legend(fontsize=7)
    save(7)


def f08():
    from scaling_series import series
    c = curves()
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for axis, beta, top in ((ax[0], 2, 0.9), (ax[1], 4, 1.3)):
        g, _ = series(22, __import__("fractions").Fraction(2, beta))
        t = np.linspace(0, top, 200)
        sel = c["taus"] <= top
        axis.plot(c["taus"][sel], c["g%d" % beta][sel], "k", lw=2.4, alpha=0.35, label="limit")
        for K, col in ((4, "#c0392b"), (8, "#1f618d"), (20, "#1e8449")):
            axis.plot(t, sum(float(g[j]) * t ** j for j in range(K + 1)), color=col, lw=0.9, label="degree %d" % K)
        axis.set_ylim(0, 0.65); axis.set_title("$\\beta=%d$" % beta, fontsize=9); axis.set_xlabel("$\\tau$")
    ax[0].legend(fontsize=7)
    save(8)


def f09():
    c = curves()
    t = c["taus"]
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    for beta in (1, 2, 4):
        ax.plot(t, c["h%d" % beta], color=COL[beta], label="$\\beta=%d$" % beta)
    s = np.mod(t, 1.0)
    y = np.where(s < 0.5, 2 * s, 2 - 2 * s)
    ax.plot(t, 1 - (1 - y) ** 2, "k--", lw=0.7, label="no noise")
    ax.set_xlabel("$\\tau=t/t_H(E)$"); ax.set_ylabel("$h_\\beta(\\tau)$")
    ax.legend(fontsize=7, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    save(9)


def f10():
    """Circle curves for many beta, and the peak."""
    from invert import Hierarchy, invert, large_lambda
    taus = np.linspace(0, 3, 301)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    betas = [0.5, 1, 2, 4, 8]
    peak_h, late = [], []
    for i, beta in enumerate(betas):
        kap = 2.0 / beta
        om, vals = Hierarchy(kap, 20000, False, 500).line(0.5, 60.0, 0.025, mu0=2e-3)
        g = invert(taus, om, vals, 0.5, large_lambda(kap, 5, False))
        ax[0].plot(taus, g, lw=1, color=plt.cm.viridis(i / 5.5), label="$\\beta=%g$" % beta)
        peak_h.append(g[:200].max()); late.append(g[-1])
    saw = np.mod(taus, 1.0)
    saw[1:][np.diff(saw) < 0] = np.nan
    ax[0].plot(taus, saw, "k--", lw=0.6)
    ax[0].set_ylim(0, 0.75); ax[0].set_xlabel("$\\tau$"); ax[0].set_ylabel("$g_\\beta$"); ax[0].legend(fontsize=6, ncol=2)
    ax[1].semilogx(betas, peak_h, "o-", color="#1f618d", label="height")
    ax[1].semilogx(betas, late, "s-", color="#c0392b", label="at $\\tau=3$")
    ax[1].lines[0].set_label("maximum")
    ax[1].set_xlabel("$\\beta$"); ax[1].set_ylabel("$g_\\beta$"); ax[1].legend(fontsize=7)
    ax[1].set_xticks(betas); ax[1].set_xticklabels([str(b) for b in betas])
    ax[1].tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    save(10)


def f11():
    c = curves()
    th = np.linspace(0.02, np.pi - 0.02, 200)
    t = np.linspace(0, 5, 300)
    Z = np.array([np.sin(a) ** 2 * np.interp(t / (2 * np.sin(a)), c["taus"], c["h2"]) for a in th])
    E = 2 * np.cos(th)
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    m = ax.pcolormesh(t, E, Z, cmap="magma", shading="auto", rasterized=True)
    plt.colorbar(m, ax=ax, label="mean position at energy $E$, over $N$")
    ax.set_xlabel("$t/N$"); ax.set_ylabel("$E$")
    save(11)


def f12():
    r = rng(12)
    N = 160
    taus = np.linspace(0, 2.5, 251)
    one = None
    mean = 0
    for s in range(60):
        ev, V = eigh_tridiagonal(*jacobi_ensemble(N, 2, r))
        P = np.abs(V @ (np.exp(-1j * np.outer(ev, taus * N)) * V[0][:, None])) ** 2
        one = P if one is None else one
        mean = mean + P / 60
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for axis, data, title in ((ax[0], one, "one matrix"), (ax[1], mean, "average of 60")):
        axis.imshow(np.sqrt(data), origin="lower", aspect="auto", extent=[0, 2.5, 0, 1], cmap="magma",
                    vmax=np.sqrt(8.0 / N))
        axis.set_title(title, fontsize=9); axis.set_xlabel("$t/N$")
    ax[0].set_ylabel("$n/N$")
    save(12)


def f13():
    from uniform_state import chain_vectors, spectrum
    import uniform_state
    uniform_state.rng = rng(13)
    N, S = 200, 40
    taus = np.linspace(0, 4, 161)
    n = np.arange(N) / N
    out = {"random": 0, "equal": 0}
    for s in range(S):
        ev, w = spectrum(N, 2)
        for name, weights in (("random", w / w.sum()), ("equal", np.full(N, 1.0 / N))):
            C = chain_vectors(ev, weights)
            out[name] = out[name] + n @ (np.abs(C @ (np.exp(-1j * np.outer(ev, taus * N)) * C[0][:, None])) ** 2) / S
    c = curves()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(taus, out["equal"], color="#c0392b", label="equal weights, $N=200$")
    ax.plot(taus, out["random"], color="#1f618d", label="random state, $N=200$")
    ax.plot(taus, gauss_theory(taus, c["h2"], c["taus"]), "k--", lw=0.8, label="limit for the random state")
    fine = np.arange(0, 400, 0.002)
    y = 1 - np.abs(1 - 2 * np.mod(fine, 1.0))
    t0 = np.linspace(0, 4, 401)
    plt.plot(t0, gauss_theory(t0, 1 - (1 - y) ** 2, fine), color="#7f8c8d", ls=":", label="without noise")
    ax.set_xlabel("$t/N$"); ax.set_ylabel("$K/N$, GUE spectra"); ax.legend(fontsize=7)
    save(13)


def f14():
    """A lossy waveguide array: the power absorbed in each guide, one fixed disordered array."""
    r = rng(14)
    N = 24
    d = r.uniform(-0.6, 0.6, N)
    off = r.uniform(0.8, 1.2, N - 1)
    H = np.diag(d) + np.diag(off, 1) + np.diag(off, -1)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.6))
    for axis, eta in zip(ax, (0.15, 0.03)):
        dz = 0.05
        U = expm(-1j * H * dz - eta * dz * np.eye(N))
        psi = np.zeros(N, dtype=complex)
        psi[0] = 1
        absorbed = np.zeros(N)
        while np.vdot(psi, psi).real > 1e-9:
            new = U @ psi
            absorbed += eta * dz * (np.abs(psi) ** 2 + np.abs(new) ** 2)
            psi = new
        E = np.tan((np.arange(100000) + 0.5) / 100000 * np.pi - np.pi / 2)
        m = green_p(d, off, E + 1j * eta)
        pi = eta * np.abs(m) ** 2 / m.imag
        pi[1:] *= np.cumprod(1 - pi[:-1], axis=0)
        theory = (pi * m[0].imag * (1 + E ** 2)).sum(axis=1) / 100000
        axis.bar(np.arange(N), absorbed, color="#aab7b8", label="beam propagated")
        axis.plot(np.arange(N), theory, "k.", label="Theorem 1")
        axis.set_title("loss rate $\\eta=%g$" % eta, fontsize=9); axis.set_xlabel("guide")
    ax[0].set_ylabel("absorbed power"); ax[0].legend(fontsize=7)
    save(14)


def f15():
    """Smooth chain without noise (double scaled SYK form): K(t) against classical motion, averaged over energy."""
    q, N = 0.9, 420
    b = np.sqrt((1 - q ** np.arange(1, N)) / (1 - q))
    ev, V = eigh_tridiagonal(np.zeros(N), b)
    taus = np.linspace(0, 60, 121)
    K = np.arange(N) @ (np.abs(V @ (np.exp(-1j * np.outer(ev, taus)) * V[0][:, None])) ** 2)
    w = V[0] ** 2
    keep = w > 1e-7
    grid = np.arange(N - 1) + 1.0
    cl = np.zeros(len(taus))
    for E, weight in zip(ev[keep], w[keep]):
        v2 = 4 * b ** 2 - E ** 2
        start = int(np.argmax(v2 > 0))
        dt = 1.0 / np.sqrt(np.maximum(v2[start:], 0.25))
        t_at = np.concatenate([[0], np.cumsum(dt)])
        pos = np.concatenate([[grid[start] - 1], grid[start:]])
        cl += weight * np.interp(taus, t_at, pos)
    cl /= w[keep].sum()
    fig, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(taus, K, color="#1f618d", lw=2.4, alpha=0.4, label="Schroedinger equation")
    ax.plot(taus, cl, "k--", lw=0.9, label="classical motion, averaged over energy")
    ax.set_xlabel("$t$"); ax.set_ylabel("$K(t)$"); ax.legend(fontsize=7)
    save(15)


def f16():
    """Long times: the law of X = mu Q at small mu against the Gamma law."""
    from math import gamma
    fig, ax = plt.subplots(1, 3, figsize=(6.6, 2.3))
    for axis, beta in zip(ax, (1, 2, 4)):
        N, lam = 2000, 0.02
        R = reflection_chain(beta, N, lam, 40000, rng(160 + beta))
        X = lam * R[0] / (1 - R[0])
        x = np.linspace(0, np.quantile(X, 0.995), 200)
        a, rate = beta / 2 + 1, beta / 2
        axis.hist(X, bins=60, range=(0, x[-1]), density=True, color="#aab7b8")
        axis.plot(x, rate ** a * x ** (a - 1) * np.exp(-rate * x) / gamma(a), "k", lw=0.9)
        axis.set_title("$\\beta=%d$" % beta, fontsize=9); axis.set_xlabel("$\\lambda R_0/(1-R_0)$")
    save(16)


def f17():
    """Schematic: current along a lossy chain."""
    fig, ax = plt.subplots(figsize=(6.4, 1.9))
    ax.axis("off")
    for n in range(6):
        ax.add_patch(plt.Circle((n * 1.3, 0), 0.17, color="#1f618d"))
        ax.text(n * 1.3, 0.3, "$k=%d$" % n, ha="center")
        ax.annotate("", (n * 1.3, -0.8), (n * 1.3, -0.2), arrowprops={"arrowstyle": "->", "color": "#c0392b"})
        ax.text(n * 1.3, -1.05, "$p_%d$" % n, ha="center", color="#c0392b")
        if n < 5:
            ax.annotate("", (n * 1.3 + 1.1, 0), (n * 1.3 + 0.2, 0), arrowprops={"arrowstyle": "->"})
            ax.text(n * 1.3 + 0.65, 0.08, "$1-p_%d$" % n, ha="center", fontsize=8)
    ax.text(-0.75, 0, "in", va="center")
    ax.annotate("", (-0.2, 0), (-0.55, 0), arrowprops={"arrowstyle": "->"})
    ax.text(7.1, 0, "...", va="center", fontsize=14)
    ax.set_xlim(-0.9, 7.5); ax.set_ylim(-1.2, 0.5)
    save(17)


def f18():
    """Single matrices against the limit, and the spread between matrices."""
    r = rng(18)
    c = curves()
    taus = np.linspace(0, 4, 201)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    N = 400
    n = np.arange(N) / N
    for s in range(5):
        ev, V = eigh_tridiagonal(*jacobi_ensemble(N, 2, r))
        amp = V @ (V[0][:, None] * np.exp(-1j * np.outer(ev, taus * N)))
        ax[0].plot(taus, n @ (np.abs(amp) ** 2), lw=0.6)
    ax[0].plot(taus, gauss_theory(taus, c["h2"], c["taus"]), "k--", lw=1.2)
    ax[0].set_xlabel("$t/N$"); ax[0].set_ylabel("$K(t)/N$")
    sizes, spread = [100, 200, 400, 800], []
    for N in sizes:
        n = np.arange(N) / N
        vals = []
        for s in range(100):
            ev, V = eigh_tridiagonal(*jacobi_ensemble(N, 2, r))
            C = V * V[0]
            K = 1.0 / (1.0 + (N * (ev[:, None] - ev[None, :])) ** 2)
            vals.append(n @ np.einsum("nj,nj->n", C @ K, C))
        spread.append(np.std(vals, ddof=1))
        print("N %d mean %.5f std %.5f std*sqrt(N) %.4f" % (N, np.mean(vals), spread[-1], spread[-1] * np.sqrt(N)), flush=True)
    ax[1].loglog(sizes, spread, "o-", color="#1f618d")
    ax[1].loglog(sizes, spread[0] * np.sqrt(sizes[0] / np.array(sizes)), "k--", lw=0.8)
    ax[1].set_xticks(sizes); ax[1].set_xticklabels([str(v) for v in sizes])
    ax[1].tick_params(axis="x", which="minor", bottom=False, labelbottom=False)
    ax[1].set_xlabel("$N$"); ax[1].set_ylabel("standard deviation")
    save(18)


def f19():
    """The universality test: measured values against 1/N and the prediction."""
    import re
    text = open(os.path.join(HERE, "onelaw", "universality2.out"), encoding="utf-8").read()
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    colours = {0: "#1f618d", 4: "#c0392b"}
    for panel, lam0 in zip(ax, (1, 4)):
        for g in (0, 4):
            rows = re.findall(r"lam0 %d g %d\.0 N +(\d+) measured ([\d.]+) \+- ([\d.]+)" % (lam0, g), text)
            exact = open(os.path.join(HERE, "onelaw", "lim_exact.out"), encoding="utf-8").read()
            pred = float(re.search(r"V=x%d lam0=%d +([\d.]+)" % (2 if g == 0 else 4, lam0), exact).group(1))
            inv = [1.0 / int(n) for n, _, _ in rows]
            panel.errorbar(inv, [float(m) for _, m, _ in rows], [float(e) for _, _, e in rows], fmt="o",
                           color=colours[g], label="$g=%d$" % g)
            panel.axhline(pred, ls="--", lw=0.9, color=colours[g])
        panel.set_xlim(0, 0.0056)
        panel.set_xlabel("$1/N$"); panel.set_title("$\\lambda_0=%d$" % lam0, fontsize=9)
    ax[0].set_ylabel("$E\\,X_N/N$"); ax[0].legend(fontsize=7)
    save(19)


if __name__ == "__main__":
    for k in sys.argv[1:]:
        globals()["f%02d" % int(k)]()
        print("f%02d" % int(k), flush=True)
