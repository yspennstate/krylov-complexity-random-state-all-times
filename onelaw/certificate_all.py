"""The same search for the pairs (k, k+1), which belong to the weight (1-y)^(k-1) in P(Y > y)."""
from fractions import Fraction as F

import certificate as C


def run(b, k, top=2):
    kap = 1 / b

    def dp(j, partner):
        v, p = ("a", "pa") if j == k else ("c", "pc")
        return [(coef, power, C.times(what, partner)) for coef, power, what in (
            (b * j, 0, v), (b, 1, v), (-b, 0, "1"), (-(b + 1), 0, p), (b, 1, p))]

    def derivative(Q, bb):
        table = {"1": [], "a": [(1, 0, "pa")], "c": [(1, 0, "pc")], "pa": dp(k, "1"), "pc": dp(k + 1, "1"),
                 "ac": [(1, 0, "paC"), (1, 0, "aPc")], "paC": dp(k, "c") + [(1, 0, "papc")],
                 "aPc": dp(k + 1, "a") + [(1, 0, "papc")], "papc": dp(k, "pc") + dp(k + 1, "pa")}
        return table[Q]

    C.derivative = derivative
    rest, cert = C.certificate(b, top)
    return rest, cert


for k in (1, 2, 3, 4, 7):
    for b in (F(1), F(3, 7)):
        rest, cert = run(b, k)
        print("k = %d b = %s:" % (k, b), {("x^%d" % j, Q): str(v) for (j, Q), v in sorted(cert.items())} if not rest
              else "no certificate, remainder " + str({key: str(v) for key, v in rest.items()}))
