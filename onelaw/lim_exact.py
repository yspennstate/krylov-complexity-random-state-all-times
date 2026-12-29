"""Every limit value of the paper that uses the law of Y_lambda, from the exact solver of detlaw.py.

The law is computed at NODES values of lambda, equally spaced in sqrt(lambda), and interpolated by a cubic spline
in sqrt(lambda).  Run with no argument for the full run; the last block repeats the values with every other node.
"""
import os
import time

import numpy as np
from scipy.interpolate import CubicSpline

import detlaw
import gww
import universality as un
import universality_general as ug

HERE = os.path.dirname(os.path.abspath(__file__))
NODES, LAM_MIN, LAM_MAX = 49, 0.01, 30.0


def nodes():
    return np.linspace(np.sqrt(LAM_MIN), np.sqrt(LAM_MAX), NODES)


def node_table():
    """(NODES, 1001) array of P(Y_lambda > y); kept in a local cache because it takes a few minutes"""
    cache = os.path.join(HERE, "detlaw_table.npy")
    if os.path.exists(cache):
        return np.load(cache)
    t0 = time.time()
    out = []
    for i, u in enumerate(nodes()):
        out.append(detlaw.y_law(u ** 2, grid=1000, cells=900, steps=1800))
        if i % 8 == 0:
            print("node %d lambda %.3f (%.0f s)" % (i, u ** 2, time.time() - t0), flush=True)
    out = np.array(out)
    np.save(cache, out)
    return out


def dense_table(stride=1, points=1500):
    u = nodes()[::stride]
    spline = CubicSpline(u, node_table()[::stride], axis=0)
    v = np.linspace(u[0], u[-1], points)
    return v ** 2, list(np.clip(spline(v), 0, 1))


def values(lams, table):
    out = {}
    for t in (0.0, 0.5, 2.0):
        for l in (1.0, 4.0):
            if t:
                out["gww t=%g lam0=%g factor" % (t, l)] = gww.prediction(t, l, lams, table)[0]
            out["gww t=%g lam0=%g bare" % (t, l)] = gww.prediction(t, l, lams, table, factor=False)[0]
    for l in (1.0, 4.0):
        un.lam0 = l
        for g, name in ((0.0, "x2"), (4.0, "x4")):
            out["V=%s lam0=%g" % (name, l)] = un.prediction(g, lams, table)[0]
        out["V=lopsided lam0=%g" % l] = ug.prediction(l, lams, table)[0]
    return out


if __name__ == "__main__":
    fine = values(*dense_table(1))
    coarse = values(*dense_table(2))
    for k, v in fine.items():
        print("%-28s %.5f   (half the nodes %.5f, difference %+.1e)" % (k, v, coarse[k], coarse[k] - v), flush=True)
