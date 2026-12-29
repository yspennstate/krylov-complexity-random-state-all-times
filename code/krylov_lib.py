"""Shared routines: the closed-form constants, the exact finite-N sampler for circular ensembles,
Krylov chains of Gaussian beta ensembles, and the level-fraction map."""
import numpy as np
from scipy.linalg import eigh_tridiagonal
from scipy.special import roots_jacobi, gammaln


def mu_of(beta, hermitian):
    return np.sqrt(1 + (5 if hermitian else 3) * beta + beta * beta / 4.0)


def _beta_nodes(p, q, n):
    x, w = roots_jacobi(n, q - 1, p - 1)
    return (x + 1) / 2, w / w.sum()


def c_value(beta, hermitian=False, n=200):
    """c = E[U/(U+V(1-U))], U~Beta(b,nu), V~Beta(1,a).  Circular: K/N -> c.  Gaussian: K/N -> 3c/4."""
    nu = 1 + beta / 2.0
    mu = mu_of(beta, hermitian)
    a, b = (mu + nu) / 2, (mu - nu) / 2
    u, wu = _beta_nodes(b, nu, n)
    v, wv = _beta_nodes(1.0, a, n)
    return float(wu @ (u[:, None] / (u[:, None] + v[None, :] * (1 - u[:, None]))) @ wv)


def c_series(beta, hermitian=False, terms=200000):
    """Same constant as (b/a) 3F2(1, nu, a; a+1, a+1; 1)."""
    nu = 1 + beta / 2.0
    mu = mu_of(beta, hermitian)
    a, b = (mu + nu) / 2, (mu - nu) / 2
    m = np.arange(terms)
    logt = gammaln(nu + m) - gammaln(nu) - (gammaln(a + 1 + m) - gammaln(a + 1)) + np.log(a) - np.log(a + m)
    t = np.exp(logt)
    tail = t[-1] * terms / (a + 1 - nu)          # terms decay like m^(nu-a-2)
    return float(b / a * (t.sum() + tail))


def plateau(beta, hermitian=False):
    c = c_value(beta, hermitian)
    return 0.75 * c if hermitian else c


# ---------------------------------------------------------------- circular ensembles, exact at finite N
def r_paths(N, beta, m, rng):
    """m independent samples of r_0..r_{N-1} (shape N x m)."""
    r = np.empty((N, m))
    r[0] = 1.0
    for n in range(N - 1):
        k = beta * (N - 1 - n) / 2.0
        s2 = -np.expm1(np.log(rng.random(m)) / k)
        r[n + 1] = r[n] * (1 - s2) / (1 + s2 + 2 * np.sqrt(s2) * np.cos(2 * np.pi * rng.random(m)))
    return r


def circular_profile(N, beta, samples, rng, batch=2000):
    """E[Pbar_n] and samples of the single-eigenstate Krylov centre <n>/(N-1)."""
    acc = np.zeros(N)
    centres = []
    done = 0
    while done < samples:
        m = min(batch, samples - done)
        r = r_paths(N, beta, m, rng)
        p = r / r.sum(0)
        acc += p.sum(1)
        centres.append(np.arange(N) @ p / (N - 1))
        done += m
    return acc / samples, np.concatenate(centres)


# ---------------------------------------------------------------- Gaussian beta ensembles
def gbe_chain(N, beta, rng):
    """Lanczos coefficients of a GbetaE matrix started at a generic vector (Dumitriu-Edelman),
    spectrum -> [-2, 2]."""
    a = rng.standard_normal(N) * np.sqrt(2.0 / (beta * N))
    b = np.sqrt(rng.chisquare(beta * np.arange(N - 1, 0, -1)) / (beta * N))
    return a, b


def chain_eig(a, b):
    E, V = eigh_tridiagonal(a, b)
    return E, V


def long_time(V):
    """Long-time average occupation of every Krylov site, from the eigenvectors of the chain."""
    V2 = V * V
    return V2 @ V2[0]


def evolve(E, V, times):
    """|<n| exp(-iTt) |0>|^2 on a grid of times (sites x times)."""
    c = V[0]
    phase = np.exp(-1j * np.outer(E, times))
    return np.abs(V @ (c[:, None] * phase)) ** 2


# ---------------------------------------------------------------- level-fraction coordinate
def u_law_samples(beta, m, rng, umax=30.0, du=2e-3):
    """Samples of the random measure mu(du) ~ exp((2/sqrt beta)B(u) - (2/beta+1)u) du on a grid.
    Returns (grid, normalised weights (len(grid) x m))."""
    u = np.arange(0.0, umax, du) + du / 2
    steps = rng.standard_normal((len(u), m)) * np.sqrt(du)
    B = np.cumsum(steps, axis=0) - steps / 2
    logw = 2 / np.sqrt(beta) * B - (2 / beta + 1) * u[:, None]
    w = np.exp(logw - logw.max(0))
    return u, w / w.sum(0)


def mean_u_law(beta, du_grid=4000, m=20000, rng=None, umax=14.0):
    """E mu(du) on a log-spaced grid of t = 1-exp(-u); returns (t_edges, mass per bin)."""
    rng = rng or np.random.default_rng(0)
    nstep = int(umax / 2e-3)
    du = umax / nstep
    mass = np.zeros(nstep)
    done = 0
    while done < m:
        k = min(1000, m - done)
        B = np.zeros(k)
        W = np.empty((nstep, k))
        for i in range(nstep):
            z = rng.standard_normal(k) * np.sqrt(du / 2)
            B += z
            W[i] = np.exp(2 / np.sqrt(beta) * B - (2 / beta + 1) * (i + 0.5) * du)
            B += rng.standard_normal(k) * np.sqrt(du / 2)
        mass += (W / W.sum(0)).sum(1)
        done += k
    u_edges = np.arange(nstep + 1) * du
    return 1 - np.exp(-u_edges), mass / m
