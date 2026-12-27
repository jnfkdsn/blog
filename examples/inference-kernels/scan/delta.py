"""Gated DeltaNet, one head. q already includes the scale. K-major state, FP64."""

import numpy as np
from ssd import decay


def step(a, k, q, v, beta, h):
    rows = []
    for g, x, z, t, b in zip(a, k, q, v, beta, strict=True):
        prior = g * h
        d = b * (t - x @ prior)
        h = prior + np.outer(x, d)
        rows.append(z @ h)
    return np.stack(rows), h


def split_inverse(tri):
    # The diagonal is one. Split into square diagonal subproblems with a rectangular bridge.
    n = len(tri)
    if n <= 4:
        ans = np.eye(n)
        for i in range(1, n):
            ans[i] -= tri[i, :i] @ ans[:i]
        return ans
    p = n // 2
    left, right = split_inverse(tri[:p, :p]), split_inverse(tri[p:, p:])
    inv = np.zeros_like(tri)
    inv[:p, :p], inv[p:, p:] = left, right
    inv[p:, :p] = -right @ tri[p:, :p] @ left
    return inv


def prepare(a, k, q, v, beta):
    p = a.cumprod()
    d = decay(a)
    tri = np.eye(len(a)) + np.tril(beta[:, None] * (k @ k.T) * d, -1)
    inv = split_inverse(tri)
    u = inv @ (beta[:, None] * v)
    w = inv @ ((p * beta)[:, None] * k)
    read = (q @ k.T) * d
    return tri, u, w, read, p, d


def chunks(a, k, q, v, beta, h, m):
    parts = []
    for start in range(0, len(a), m):
        s = slice(start, start + m)
        parts.append((s, prepare(a[s], k[s], q[s], v[s], beta[s])))
    rows = []
    for s, (tri, u, w, read, p, d) in parts:
        z = u - w @ h
        rhs = beta[s, None] * (v[s] - p[:, None] * (k[s] @ h))
        np.testing.assert_allclose(z, np.linalg.solve(tri, rhs), rtol=1e-12, atol=1e-12)
        rows.append((p[:, None] * q[s]) @ h + read @ z)
        h = p[-1] * h + (d[-1, :, None] * k[s]).T @ z
    return np.vstack(rows), h


def fragile():
    g = np.array([-80.0, -80.0, -0.25], dtype="f")
    s = g.cumsum()
    p = np.exp(s)
    with np.errstate(invalid="ignore"):
        assert np.isnan(p[2] / p[1])
    print("exp(prefix)", p, "exp(diff)", np.exp(s[2] - s[1]))
    t = np.array([-1e8, -0.25], dtype="f").cumsum()
    print("subtraction loses gate", t[1] - t[0], np.exp(t[1] - t[0]), np.exp(-0.25))
    print("decay with exact reset", decay(np.array([0.9, 0.0, 0.75])))


if __name__ == "__main__":
    rng = np.random.default_rng(30)
    n, r, p = 131, 8, 5
    k, q, v, h = [rng.normal(size=z) for z in ((n, r), (n, r), (n, p), (r, p))]
    k /= np.linalg.norm(k, axis=-1, keepdims=True)
    q /= r**0.5
    beta = rng.uniform(0.1, 1, n)
    a = np.exp(-rng.uniform(0.01, 0.2, n))
    a[37], a[38], a[65] = 1e-90, 1e-90, 0
    y, last = step(a, k, q, v, beta, h)
    for m in (1, 16, 32, 64, 131):
        out, end = chunks(a, k, q, v, beta, h, m)
        np.testing.assert_allclose(out, y, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(end, last, atol=1e-12, rtol=1e-12)
        print("size, max errors", m, abs(out - y).max(), abs(end - last).max())
    fragile()
