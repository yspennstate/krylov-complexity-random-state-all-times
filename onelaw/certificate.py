"""Find T = sum c(j,Q) int d( x^{j+b+1} e^{-bx} Q ) with exact rationals.

v_k solves kappa d^2 v + (1+kappa-x) d v - (k+x) v + 1 = 0, d = x d/dx, b = 1/kappa. Monomials Q in v2, p2 = d v2,
v3, p3 = d v3. M(j,Q) = int x^j Q x^b e^{-bx} dx. Target
T = M(-1,p3)/2 + kappa M(-1,p2 p3) + M(-1,v2 p3) + M(0,v2 v3)/2."""
from fractions import Fraction as F

MONOMIALS = ["1", "a", "pa", "c", "pc", "ac", "paC", "aPc", "papc"]       # a = v2, c = v3


def derivative(Q, b):
    """d Q as a list of (coefficient, extra power of x, monomial)."""
    kap = 1 / b
    second = {k: [(b * k, 0), (b, 1), (-b, 0, "const"), (-b * (1 + kap), 0, "p"), (b, 1, "p")] for k in (2, 3)}

    def dp(k, partner):
        v, p = ("a", "pa") if k == 2 else ("c", "pc")
        out = []
        for coef, power, what in (
                (b * k, 0, v), (b, 1, v), (-b, 0, "1"), (-(b + 1), 0, p), (b, 1, p)):
            out.append((coef, power, times(what, partner)))
        return out

    table = {
        "1": [], "a": [(1, 0, "pa")], "c": [(1, 0, "pc")],
        "pa": dp(2, "1"), "pc": dp(3, "1"),
        "ac": [(1, 0, "paC"), (1, 0, "aPc")],
        "paC": dp(2, "c") + [(1, 0, "papc")],
        "aPc": dp(3, "a") + [(1, 0, "papc")],
        "papc": dp(2, "pc") + dp(3, "pa"),
    }
    return table[Q]


def times(u, v):
    if u == "1":
        return v
    if v == "1":
        return u
    pairs = {frozenset(("a", "c")): "ac", frozenset(("pa", "c")): "paC", frozenset(("a", "pc")): "aPc",
             frozenset(("pa", "pc")): "papc"}
    return pairs[frozenset((u, v))]


def relation(j, Q, b):
    r = {}

    def add(key, value):
        r[key] = r.get(key, 0) + value

    add((j, Q), F(j) + b + 1)
    add((j + 1, Q), -b)
    for coef, power, what in derivative(Q, b):
        add((j + power, what), F(coef))
    return {k: v for k, v in r.items() if v}


def certificate(b, top):
    target = {(-1, "pc"): F(1, 2), (-1, "papc"): 1 / b, (-1, "aPc"): F(1), (0, "ac"): F(1, 2)}
    labels = [(j, Q) for j in range(-1, top + 1) for Q in MONOMIALS]
    pivots = {}                                            # leading key -> (row, combination of labels)

    def order(key):
        return (key[0], MONOMIALS.index(key[1]))

    def reduce(row, comb):
        while row:
            lead = max(row, key=order)
            if lead not in pivots:
                return row, comb, lead
            prow, pcomb = pivots[lead]
            factor = row[lead] / prow[lead]
            for k, v in prow.items():
                row[k] = row.get(k, 0) - factor * v
                if not row[k]:
                    del row[k]
            for k, v in pcomb.items():
                comb[k] = comb.get(k, 0) - factor * v
        return row, comb, None

    for label in labels:
        row, comb, lead = reduce(relation(*label, b), {label: F(1)})
        if lead is not None:
            pivots[lead] = (row, comb)
    row, comb, lead = reduce(dict(target), {})
    return row, {k: -v for k, v in comb.items() if v}


for b in (F(1), F(2), F(1, 2), F(3, 7)):
    for top in range(0, 5):
        rest, cert = certificate(b, top)
        if not rest:
            print("b = %s: certificate with powers up to %d:" % (b, top),
                  {("x^%d" % j, Q): str(v) for (j, Q), v in sorted(cert.items())})
            break
    else:
        print("b = %s: no certificate up to power 4; remainder:" % b, {k: str(v) for k, v in rest.items()})
