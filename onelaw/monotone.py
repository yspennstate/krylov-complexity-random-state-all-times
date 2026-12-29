"""Check that P(Y_lambda > y) decreases in lambda for every y (beta = 2 from the stored table, beta = 1, 4 fresh)."""
import numpy as np

import detlaw
import lim_exact as L


def worst(T):
    """largest increase of P(Y > y) from one lambda to the next, over all y"""
    return float(np.diff(T, axis=0).max())


if __name__ == "__main__":
    T = L.node_table()
    lam = L.nodes() ** 2
    m = np.array([detlaw.mean(row) for row in T])
    print("beta 2, %d values of lambda from %.2f to %.0f" % (len(lam), lam[0], lam[-1]))
    print("  largest increase of P(Y > y) between neighbours %.1e, of E Y %.1e" % (worst(T), np.diff(m).max()))
    print("  E Y from %.5f down to %.5f" % (m[0], m[-1]))
    lams = [0.05, 0.3, 1.0, 2.0, 4.0, 10.0, 30.0]
    for beta in (1, 4):
        T = np.array([detlaw.y_law(x, b=beta) for x in lams])
        m = [detlaw.mean(row) for row in T]
        print("beta %d: largest increase of P(Y > y) %.1e; E Y at lambda %s: %s"
              % (beta, worst(T), lams, " ".join("%.5f" % v for v in m)))
