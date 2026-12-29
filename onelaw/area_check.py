"""Checks of area.py.
(1) If g never passed c then g <= min(t, c) and gbar(lambda) <= (1 - exp(-lambda c))/lambda.  Print the excess.
(2) Compare the series gbar(lambda) with the circuit itself at finite N.
(3) Threshold in beta of the lambda -> 0 test, and of the test with lambda > 0."""
import numpy as np

from area import terms


def gbar(beta, lam, M=20000, K=40):
    t = terms(beta, M, K)
    return sum(x * lam ** k for k, x in enumerate(t)), abs(t[-1] * lam ** (K - 1))


def excess(beta, lam, coeffs):
    c = coeffs[0]
    return sum(x * lam ** k for k, x in enumerate(coeffs)) - (-np.expm1(-lam * c) / lam)


def margin(beta, M=20000):
    c, area = terms(beta, M, 2)
    return area + c * c / 2


def circuit(beta, N, lam, draws, seed=3):
    """E X_N / N for the Krylov position at a geometric time of parameter exp(-lam/N)."""
    rng = np.random.default_rng(seed)
    x = np.exp(-lam / N)
    z = np.sqrt(x)
    k = np.arange(N - 1)
    total = []
    for _ in range(draws):
        r2 = rng.beta(1.0, beta * (N - 1 - k) / 2)
        alpha = np.sqrt(r2) * np.exp(2j * np.pi * rng.random(N - 1))
        last = np.exp(2j * np.pi * rng.random())
        h = z * last                       # z f_{N-1}
        R = np.empty(N)
        R[N - 1] = abs(h) ** 2
        for j in range(N - 2, -1, -1):
            h = z * (alpha[j] + h) / (1 + np.conj(alpha[j]) * h)
            R[j] = abs(h) ** 2
        p = (1 - x) / (1 - R)              # p_k
        total.append(np.cumprod(1 - p[:N - 1]).sum() / N)
    total = np.array(total)
    return total.mean(), total.std() / np.sqrt(draws)


if __name__ == "__main__":
    for beta in (1.0, 2.0, 4.0):
        for lam in (0.5, 2.0):
            s, tail = gbar(beta, lam)
            m, e = circuit(beta, 1500, lam, 400)
            print("beta %g lambda %g series %.5f (last term %.0e)  circuit %.5f +- %.5f" % (beta, lam, s, tail, m, e))
    for beta in (0.3, 0.4, 0.45, 0.5, 1.0, 2.0, 4.0, 8.0, 20.0, 100.0):
        t = terms(beta, 20000, 40)
        lams = np.linspace(0.01, 4, 400)
        ex = np.array([excess(beta, l, t) for l in lams])
        i = int(ex.argmax())
        print("beta %-5g area + c^2/2 = %+.3e   largest excess %+.3e at lambda %.2f   sup g is at least c + %.5f" % (
            beta, t[1] + t[0] ** 2 / 2, ex[i], lams[i], max(0.0, ex[i])))
    lo, hi = 0.2, 0.5
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if margin(mid) > 0 else (mid, hi)
    print("the area test succeeds above beta = %.4f" % hi)
