"""The Gaussian curve without noise: g0(tau) = int rho x_E h0(2 tau / s_E) dE = (2/pi) int sin^4 th h0(tau/sin th) dth,
h0(u) = 1 - (1 - tri(u))^2, tri the triangle wave of period two. Its Laplace value at rate 1 is compared with the
formula int rho x_E (1 - E(1-Y)^2) dE, P(Y > y) = sinh(lam (1-y)/2) / sinh(lam/2), lam = s_E."""
import numpy as np

n = 4000
th = (np.arange(n) + 0.5) * np.pi / n
wt = (2 / np.pi) * np.sin(th) ** 4 * (np.pi / n)


def g0(tau):
    u = np.mod(tau / np.sin(th), 2.0)
    tri = np.where(u < 1, u, 2 - u)
    return float(np.sum(wt * (1 - (1 - tri) ** 2)))


taus = np.arange(0.0005, 25, 0.001)
vals = np.array([g0(t) for t in taus])
k = int(np.argmax(vals))
print("g0(1) = %.5f, largest %.5f at tau = %.3f" % (g0(1.0), vals[k], taus[k]))
lap = float(np.sum(np.exp(-taus) * vals) * 0.001)
y = (np.arange(2000) + 0.5) / 2000
direct = 0.0
for t, w in zip(th, wt):
    lam = 2 * np.sin(t)
    direct += w * float(np.mean(2 * (1 - y) * np.sinh(lam * (1 - y) / 2) / np.sinh(lam / 2)))
print("Laplace value at rate 1: from the curve %.5f, from the formula %.5f" % (lap, direct))
a = np.arcsin(2 / 3)
print("hand bound 0.75 (2/pi) (3 pi/8 - 2 a^5/5) = %.5f" % (0.75 * (2 / np.pi) * (3 * np.pi / 8 - 2 * a ** 5 / 5)))
