"""L(lam) = lam * int exp(-lam tau) g(tau) dtau for the circular ensembles. L is an average of g, so any value of L
above the long time average L(0+) shows that g goes above that average."""
import numpy as np

from scaling_ode import laplace

LAMS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 1.5, 2, 3, 5, 10]
PLATEAU = {1: 0.303, 2: 0.376, 4: 0.429}

if __name__ == "__main__":
    for beta in (1, 2, 4):
        out = laplace(LAMS, 2.0 / beta, M=20000, per_decade=300)
        print("beta", beta, "long time average", PLATEAU[beta])
        for lam in LAMS:
            sb, check = out[lam]
            print("   lam %6.2f   L %.5f   check %.6f" % (lam, lam * sb, check), flush=True)
