"""The numbers quoted in the text: maxima and late values of the limit curves."""
import numpy as np

from figs import curves, gauss_theory

c = curves()
tau = c["taus"]
t = np.linspace(0, 6, 601)
for beta in (1, 2, 4):
    g = c["g%d" % beta]
    j = int(np.argmax(g[:200]))
    H = gauss_theory(t, c["h%d" % beta], tau)
    i = int(np.argmax(H))
    print("beta %d circle: max %.3f at %.2f, late %.4f | Gaussian: max %.3f at t/N=%.2f, value at 6 %.4f, excess %.1f%%"
          % (beta, g[j], tau[j], g[-1], H[i], t[i], H[-1], 100 * (H[i] / H[-1] - 1)))
    print("     circle excess %.1f%%" % (100 * (g[j] / g[-1] - 1)))
