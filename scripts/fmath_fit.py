#!/usr/bin/env python3
# The polynomials in src/utils/fmath.rs's log2 and exp2 (LOG2_G, EXP2_H), and what each degree
# is worth. Plain Python, no dependency.
#
#   scripts/fmath_fit.py
#
# Both forms are exact at the two ends of [0, 1] whatever the polynomial is:
#   log2(1 + f) = f + f (1 - f) g(f)        2^f = 1 + f - f (1 - f) h(f)
# g and h are interpolated at Chebyshev points, which is close to the best of a degree. g's
# constant is then lowered by the most the fit is over g on a fine grid (and 1e-9), so log2 is
# nowhere over the true logarithm: a tail bound made with it stays a bound.
import math


def solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[p] = m[p], m[c]
        for r in range(n):
            if r != c:
                k = m[r][c] / m[c][c]
                m[r] = [x - k * y for x, y in zip(m[r], m[c])]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit(fn, d):
    xs = [0.5 - 0.5 * math.cos((2 * k + 1) * math.pi / (2 * (d + 1))) for k in range(d + 1)]
    return solve([[x**j for j in range(d + 1)] for x in xs], [fn(x) for x in xs])


def poly(c, x):
    r = 0.0
    for a in reversed(c):
        r = r * x + a
    return r


def g(f):
    return (math.log1p(f) / math.log(2) - f) / (f * (1 - f))


def h(f):
    return (1 + f - 2**f) / (f * (1 - f))


N = 400_000
GRID = [(i + 0.5) / N for i in range(N)]

for d in range(0, 6):
    c = fit(g, d)
    c[0] -= max(poly(c, f) - g(f) for f in GRID) + 1e-9
    err = [f * (1 - f) * (g(f) - poly(c, f)) for f in GRID]
    assert min(err) >= 0
    used = "   <- LOG2_G" if d == 4 else ""
    print(f"log2, g of degree {d}: under by at most {max(err):.3e} (2^{math.log2(max(err)):.1f}){used}")
    print("   ", ", ".join(repr(a) for a in c))
for d in range(0, 5):
    c = fit(h, d)
    err = max(abs(f * (1 - f) * (h(f) - poly(c, f))) / 2**f for f in GRID)
    used = "   <- EXP2_H" if d == 2 else ""
    print(f"exp2, h of degree {d}: within {err:.3e} (2^{math.log2(err):.1f}) of the value{used}")
    print("   ", ", ".join(repr(a) for a in c))
