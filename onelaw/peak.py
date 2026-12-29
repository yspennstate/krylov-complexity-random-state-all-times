"""K(N tau)/N for the circular beta ensembles. One step of the unitary is a sweep of N two by two rotations
(Hessenberg = Theta_0 Theta_1 ... Theta_{N-2} times a phase on the last site), so a step costs O(N)."""
import numpy as np

from finite_time import batch

rng = np.random.default_rng(11)


def coefficients(N, beta, S):
    k = np.arange(N - 1)
    r2 = rng.beta(1.0, beta * (N - 1 - k) / 2, size=(S, N - 1))
    al = np.sqrt(r2) * np.exp(2j * np.pi * rng.random((S, N - 1)))
    last = np.exp(2j * np.pi * rng.random(S))
    return al.T.copy(), np.sqrt(1 - r2).T.copy(), last


def step(psi, al, rho, last):
    """psi has shape (N, S)."""
    psi[-1] *= np.conj(last)
    for k in range(len(al) - 1, -1, -1):
        x, y = psi[k], psi[k + 1]
        new = np.conj(al[k]) * x + rho[k] * y
        y *= -al[k]
        y += rho[k] * x
        psi[k] = new


def run(N, beta, S, taus):
    al, rho, last = coefficients(N, beta, S)
    psi = np.zeros((N, S), dtype=complex)
    psi[0] = 1
    pos = np.arange(N) / N
    want = [int(round(t * N)) for t in taus]
    out, t = [], 0
    for target in want:
        while t < target:
            step(psi, al, rho, last)
            t += 1
        K = pos @ (np.abs(psi) ** 2)
        out.append((K.mean(), K.std() / np.sqrt(S)))
    return out


if __name__ == "__main__":
    # the sweep against the dense matrix
    N = 6
    state = rng.bit_generator.state
    al, rho, last = coefficients(N, 2, 3)
    A = np.concatenate([al.T, last[:, None]], axis=1)
    psi = np.random.default_rng(1).standard_normal((N, 3)) + 0j
    dense = np.zeros((3, N, N), dtype=complex)
    R = np.sqrt(np.clip(1 - np.abs(A) ** 2, 0, None))
    for n in range(N):
        prod = np.ones(3)
        for k in range(n, -1, -1):
            prev = A[:, k - 1] if k > 0 else -1.0
            dense[:, k, n] = -np.conj(A[:, n]) * prev * prod
            if k > 0:
                prod = prod * R[:, k - 1]
        if n + 1 < N:
            dense[:, n + 1, n] = R[:, n]
    ref = np.einsum("sij,js->is", dense, psi)
    step(psi, al, rho, last)
    print("sweep against dense matrix, largest difference", float(np.abs(psi - ref).max()), flush=True)

    taus = [0.1, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0]
    print("tau      ", "  ".join("%6.2f" % t for t in taus))
    for beta in (1, 2, 4):
        for N, S in ((64, 4000), (256, 2000)):
            out = run(N, beta, S, taus)
            print("b=%d N=%-4d" % (beta, N), "  ".join("%.4f" % m for m, _ in out),
                  " se<=%.4f" % max(s for _, s in out), flush=True)
