"""Three checks before a theorem for the beta-Jacobi ensemble, x in (-2, 2), density prod (2-x)^a (2+x)^b.

(1) Killip-Nenciu parameters against MANOVA matrices. (2) The constant in front of the profile. (3) Mean and variance of
X = log(block average of p_n^2 * 2 pi rho sqrt(Delta)) against v/2 and v, v = (4/beta) log 1/(1-F).
"""
import numpy as np
from scipy.linalg import eigh_tridiagonal

rng = np.random.default_rng(12)


def kn(N, beta, a, b, samples):
    """Verblunsky coefficients alpha_0..alpha_{2N-2}, shape (2N-1, samples)."""
    k = np.arange(2 * N - 1)[:, None]
    even = (k % 2 == 0)
    s = np.where(even, (2 * N - k - 2) * beta / 4 + a + 1, (2 * N - k - 3) * beta / 4 + a + b + 2)
    t = np.where(even, (2 * N - k - 2) * beta / 4 + b + 1, (2 * N - k - 1) * beta / 4)
    # density (1-alpha)^{s-1} (1+alpha)^{t-1}
    return 2 * rng.beta(t * np.ones((1, samples)), s * np.ones((1, samples))) - 1


def jacobi_matrix(al):
    """Geronimus relations. al has 2N-1 rows; alpha_{-1} = -1, alpha_{2N-1} = -1."""
    N = (al.shape[0] + 1) // 2
    ext = np.vstack([np.zeros((1, al.shape[1])), -np.ones((1, al.shape[1])), al, -np.ones((1, al.shape[1]))])
    A = lambda k: ext[k + 2]
    a = np.array([(1 - A(2 * n - 1)) * A(2 * n) - (1 + A(2 * n - 1)) * A(2 * n - 2) for n in range(N)])
    b = np.array([np.sqrt((1 - A(2 * n - 1)) * (1 - A(2 * n) ** 2) * (1 + A(2 * n + 1))) for n in range(N - 1)])
    return a, b


# (1) moments of the spectrum
N, beta, M1, M2 = 150, 2, 300, 225          # H in (0,1), x = 4H - 2
b_exp, a_exp = beta * (M1 - N + 1) / 2 - 1, beta * (M2 - N + 1) / 2 - 1
m_kn, m_mat = np.zeros(2), np.zeros(2)
for _ in range(40):
    d, e = jacobi_matrix(kn(N, beta, a_exp, b_exp, 1))
    x = eigh_tridiagonal(d[:, 0], e[:, 0], eigvals_only=True)
    m_kn += [x.mean(), (x ** 2).mean()]
    X = rng.standard_normal((N, M1)) + 1j * rng.standard_normal((N, M1))
    Y = rng.standard_normal((N, M2)) + 1j * rng.standard_normal((N, M2))
    XX = X @ X.conj().T
    Li = np.linalg.inv(np.linalg.cholesky(XX + Y @ Y.conj().T))
    x = 4 * np.linalg.eigvalsh(Li @ XX @ Li.conj().T) - 2
    m_mat += [x.mean(), (x ** 2).mean()]
print("(1) mean of x and x^2: Killip-Nenciu", np.round(m_kn / 40, 4), " matrices", np.round(m_mat / 40, 4))


def theory(y, A, B, th):
    h = 2 * (1 - y) + A + B
    e, o = (B - A) / h, -(A + B) / h
    Delta = np.sin(th) ** 2 - (e * e + o * o + 2 * e * o * np.cos(th))
    h0 = 2 + A + B
    e0, o0 = (B - A) / h0, -(A + B) / h0
    D0 = np.sin(th) ** 2 - (e0 * e0 + o0 * o0 + 2 * e0 * o0 * np.cos(th))
    rho_x = h0 * np.sqrt(D0) / (4 * np.pi * np.sin(th) ** 2)
    F = 1 - h * np.sqrt(max(Delta, 0)) / (h0 * np.sqrt(D0))
    return Delta, rho_x, F


# (2) constant: frozen coefficients at y = 0
for A, B, th in ((1.0, 0.5, 1.4), (0.3, 2.0, 1.9), (1.0, 1.0, np.pi / 2), (0.5, 0.2, 0.9)):
    h0 = 2 + A + B
    al = np.empty((20001, 1))
    al[0::2], al[1::2] = (B - A) / h0, -(A + B) / h0
    a, b = jacobi_matrix(al)
    x = 2 * np.cos(th)
    p_prev, p, acc, count = 0.0, 1.0, 0.0, 0
    for n in range(len(a) - 1):
        p_prev, p = p, ((x - a[n, 0]) * p - (b[n - 1, 0] * p_prev if n else 0.0)) / b[n, 0]
        if n > 100:
            acc += p * p
            count += 1
    Delta, rho, _ = theory(0.0, A, B, th)
    print(f"(2) A={A} B={B} theta={th:.3f}: average p_n^2 {acc / count:.5f}   predicted {1 / (2 * np.pi * rho * np.sqrt(Delta)):.5f}")

# (3) growth, random coefficients
N, A, B, th, samples = 4000, 1.0, 0.5, 1.4, 1500
for beta in (1, 2):
    a, b = jacobi_matrix(kn(N, beta, A * beta * N / 2, B * beta * N / 2, samples))
    x = 2 * np.cos(th)
    p_prev, p = np.zeros(samples), np.ones(samples)
    marks = {}
    for y in np.linspace(0.02, 0.9, 45):
        Delta, rho, F = theory(y, A, B, th)
        if Delta > 0 and F < 0.9:
            marks[int(y * N)] = (y, Delta, rho, F)
    wanted = [m for m in marks if any(abs(marks[m][3] - f) < 0.03 for f in (0.3, 0.6, 0.85))]
    width = 60
    acc = {m: np.zeros(samples) for m in wanted}
    for n in range(max(wanted) + width):
        p_prev, p = p, ((x - a[n]) * p - (b[n - 1] * p_prev if n else 0.0)) / b[n]
        for m in wanted:
            if m - width <= n < m + width:
                acc[m] += p * p / (2 * width)
    last = -1.0
    for m in sorted(wanted):
        y, Delta, rho, F = marks[m]
        if F - last < 0.1:
            continue
        last = F
        X = np.log(acc[m] * 2 * np.pi * rho * np.sqrt(Delta))
        v = 4 / beta * np.log(1 / (1 - F))
        print(f"(3) beta={beta} y={y:.2f} F={F:.3f}: mean X {X.mean():.3f} (v/2 = {v / 2:.3f})   var X {X.var():.3f} (v = {v:.3f})")
