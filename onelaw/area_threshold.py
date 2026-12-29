"""Threshold of the area test from area_ode.py, with a grid convergence check."""
from area_ode import c_and_area


def margin(beta, n, lo):
    c, area, _ = c_and_area(beta, n=n, lo=lo)
    return area + c * c / 2


for beta in (0.2, 0.3, 0.35, 0.4, 0.5, 1.0, 2.0, 4.0, 7.0):
    depth = min(180.0, 600 / (1 + beta / 2))
    a, b = margin(beta, 400000, -depth / 2), margin(beta, 800000, -depth)
    print("beta %g  A + c^2/2 = %+.6e  change on refinement %.1e" % (beta, b, abs(a - b)))
lo, hi = 0.2, 0.5
for _ in range(25):
    mid = (lo + hi) / 2
    lo, hi = (lo, mid) if margin(mid, 400000, -90.0) > 0 else (mid, hi)
print("A + c^2/2 changes sign at beta = %.4f" % hi)
