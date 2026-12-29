"""Test of the equal-weights (thermofield double) peak argument. For a unitary with distinct eigenvalues z_j and the state
with weights 1/N:  K(n) >= n D^(1/(N-n)),  D = prod_{j<k} |z_j - z_k|^2 / N^N,  0 <= n < N;
long time average of K = (N-1)/2;  circular beta ensemble: E log D = N (psi(1+beta N/2) - psi(1+beta/2) - log N).
The ensemble is sampled from the Killip-Nenciu coefficients (eigenvalues of the CMV matrix)."""
import numpy as np
from scipy.special import digamma

rng = np.random.default_rng(2612)


def circular(N, beta):
    """Eigenangles of one circular beta matrix."""
    alpha = np.empty(N, complex)
    for k in range(N - 1):
        r2 = rng.beta(1.0, beta * (N - 1 - k) / 2)
        alpha[k] = np.sqrt(r2) * np.exp(2j * np.pi * rng.random())
    alpha[N - 1] = np.exp(2j * np.pi * rng.random())
    L, M = np.zeros((N, N), complex), np.zeros((N, N), complex)
    M[0, 0] = 1
    for k in range(N):
        target = L if k % 2 == 0 else M
        if k == N - 1:
            target[k, k] = np.conj(alpha[k])
            continue
        rho = np.sqrt(1 - abs(alpha[k]) ** 2)
        target[k:k + 2, k:k + 2] = [[np.conj(alpha[k]), rho], [rho, -alpha[k]]]
    return np.angle(np.linalg.eigvals(L @ M))


def complexity(theta, times):
    """K(t) for weights 1/N: Gram-Schmidt of 1, z, ..., z^(N-1) on the atoms (Arnoldi with reorthogonalisation)."""
    N = len(theta)
    z = np.exp(1j * theta)
    Q = np.zeros((N, N), complex)
    q = np.ones(N, complex) / np.sqrt(N)
    Q[:, 0] = q
    for n in range(1, N):
        v = z * Q[:, n - 1]
        for _ in range(2):
            v = v - Q[:, :n] @ (Q[:, :n].conj().T @ v)
        Q[:, n] = v / np.linalg.norm(v)
    amp = Q.conj().T @ (z[:, None] ** np.asarray(times) / np.sqrt(N))
    return (np.arange(N)[:, None] * np.abs(amp) ** 2).sum(0)


def log_D(theta):
    N = len(theta)
    z = np.exp(1j * theta)
    i, j = np.triu_indices(N, 1)
    return 2 * np.sum(np.log(np.abs(z[i] - z[j]))) - N * np.log(N)


if __name__ == "__main__":
    for N, beta, samples in ((12, 1, 400), (12, 5, 400), (60, 2, 60), (60, 5, 60), (60, 12, 60)):
        n = np.arange(N)
        K = np.zeros(N)
        lD, worst, peaks = [], np.inf, 0
        for _ in range(samples):
            th = circular(N, beta)
            k = complexity(th, n)
            d = log_D(th)
            lD.append(d)
            worst = min(worst, float(np.min(k - n * np.exp(d / (N - n)))))
            peaks += bool(k.max() > (N - 1) / 2)
            K += k / samples
        exact = N * (digamma(1 + beta * N / 2) - digamma(1 + beta / 2) - np.log(N))
        eps = digamma(1 + beta / 2) - np.log(beta / 2)
        long_time = complexity(circular(N, beta), np.arange(0, 40000, 7)).mean()
        print("N %d beta %d: smallest K(n)-bound %.2e; E log D %.3f exact %.3f; max E K(n) %.2f, (N-1)/2 %.1f, long time "
              "mean %.2f; single matrices above: %d/%d; eps %.4f (threshold %.4f)"
              % (N, beta, worst, np.mean(lD), exact, K.max(), (N - 1) / 2, long_time, peaks, samples, eps,
                 np.log(2) - 0.5), flush=True)
    for N in (2, 3, 4, 5, 10, 11, 1000, 100001):
        m = np.arange(1, N)
        s = np.sum(np.clip(np.log(2 * m / (N - 1)), 0, None))
        print("N %d: sum of log+(2n/(N-1)) - N (log 2 - 1/2) = %.4f" % (N, s - N * (np.log(2) - 0.5)))
    for beta in (4, 4.8, 4.85, 5, 6):
        print("beta %s eps %.5f" % (beta, digamma(1 + beta / 2) - np.log(beta / 2)))
