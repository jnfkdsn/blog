"""Independent specifications. Inputs already rounded to binary32."""
from ctypes import c_float
from math import exp, fsum, isfinite, log


def f(x):
    return c_float(x).value


def floats(xs, bound):
    values = list(map(f, xs))
    if not all(isfinite(x) and abs(x) <= bound for x in values):
        raise ValueError("value outside the lab domain")
    return values


def shape(*dims):
    if not all(type(x) == int and 0 <= x <= 4096 for x in dims):
        raise ValueError("bad extent")


def soft_input(r, n, x):
    shape(r, n)
    if n == 0 or len(x) != r * n:
        raise ValueError("expected R by N with positive N")
    return r, n, floats(x, 1e6)


def soft(r, n, x):
    prob, weights = [], []
    for i in range(r):
        row = x[i*n:(i+1)*n]
        m = max(row)
        w = [exp(a - m) for a in row]
        d = fsum(w)
        weights.extend(w)
        prob.extend(y / d for y in w)
    return prob, weights


def matrix_input(k, a, b, seed):
    shape(k)
    if (len(a), len(b), len(seed)) != (2*k, 4*k, 8):
        raise ValueError("expected 2xK, Kx4 and 2x4")
    return k, floats(a, 1e6), floats(b, 1e6), floats(seed, 1e6)


def panel(k, a, b, seed):
    # Each product and each sum rounded separately. Ascending k.
    out = list(seed)
    for i in range(2):
        for j in range(4):
            for t in range(k):
                out[4*i+j] = f(out[4*i+j] + f(a[i*k+t] * b[4*t+j]))
    return out


def head_input(q, k, v, keep, limit, width):
    r, n = len(limit), len(keep)
    shape(r, n, width)
    if not width or (len(q), len(k), len(v)) != (4*r, 4*n, 2*n):
        raise ValueError("bad tile or inconsistent head dimensions")
    if not all(type(x) == int and x in (0, 1) for x in keep):
        raise ValueError("bad mask")
    if not all(type(x) == int and 0 <= x <= n for x in limit):
        raise ValueError("bad query limit")
    return floats(q, 32), floats(k, 32), floats(v, 32), keep, limit, width


def attention(q, k, v, keep, limit, width):
    out, table = [], []
    for i, stop in enumerate(limit):
        score = {j: fsum(q[4*i+t]*k[4*j+t] for t in range(4)) / 2
                 for j in range(stop) if keep[j]}
        p = [0.] * len(keep)
        if score:
            m = max(score.values())
            d = fsum(exp(x-m) for x in score.values())
            for j, x in score.items():
                p[j] = exp(x-m) / d
        table.extend(p)
        out.extend(fsum(w * v[2*j+t] for j, w in enumerate(p)) for t in range(2))
    return out, table


def examples():
    yield "soft", soft_input(3, 5, [1000, 999, 998, 997, 996, -9, -9, -9, -9, -9,
                                    -500, 0, 1, 1, -2])
    a = [2, -1, 3, 1, 4, 1, 2, 0, -2, 3]
    b = [1, 2, 0, -1, 3, 1, 2, 4, 2, -2, 3, 1, -1, 3, 2, 0, 5, 4, -1, 2]
    yield "panel", matrix_input(5, a, b, [7, 1, -2, 3, -3, 2, 5, 1])
    # An exact dot product and separate rounding disagree at (0, 0).
    yield "round", matrix_input(1, [1+2**-13, 0], [1-2**-13, 2, 3, 4], [-1]*8)
    keys = [x for s in (0, 0, 9, 5, log(2)) for x in (s, 0, 0, 0)]
    yield "head", head_input([2, 0, 0, 0]*3, keys, [2, 0, 0, 4, 9, 9, 5, 5, 4, -1],
                            [1, 1, 0, 0, 1], [0, 2, 5], 2)
