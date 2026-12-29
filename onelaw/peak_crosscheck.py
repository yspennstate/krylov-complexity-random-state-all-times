"""Does the plain solver converge into the certified intervals of the circular case as its starting point goes to 0?
check = lam sum a_m must tend to 1."""
import re

from scaling_ode import laplace

LAMS = [1, 2, 5]

if __name__ == "__main__":
    for beta in (1, 2, 4):
        out = open("peak_theorem_%d.out" % beta, encoding="utf-8").read()
        enc = [(float(a), float(b)) for a, b in re.findall(r"L\(\d\) in \[([\d.]+), ([\d.]+)\]", out)]
        for mu0 in (1e-3, 1e-4, 1e-5):
            res = laplace(LAMS, 2.0 / beta, mu0=mu0, M=20000, per_decade=200)
            row = []
            for lam, (lo, up) in zip(LAMS, enc):
                v = lam * res[lam][0]
                row.append("lam %d: %.5f (check %.5f) %s" % (lam, v, res[lam][1], "in" if lo <= v <= up else "out"))
            print("beta", beta, "mu0 %.0e  " % mu0 + " | ".join(row), flush=True)
