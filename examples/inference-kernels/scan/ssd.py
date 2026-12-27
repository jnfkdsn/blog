"""Mamba-2 after discretization, one head. State axes are P,N as in vLLM."""

import numpy as np


def step(a, x, b, c, h):
    rows = []
    for ai, xi, bi, ci in zip(a, x, b, c, strict=True):
        h = ai * h + np.outer(xi, bi)
        rows.append(h @ ci)
    return np.stack(rows), h


def decay(a):
    # M[i,j] omits a[j], even for a[j]==0.
    m = np.eye(len(a))
    for i in range(1, len(a)):
        m[i, :i] = a[i] * m[i - 1, :i]
    return m


def chunks(a, x, b, c, h, size, broken=False):
    parts = []
    for start in range(0, len(a), size):
        q = slice(start, start + size)
        pad = size - len(a[q])
        ac = np.pad(a[q], (0, pad), constant_values=0 if broken else 1)
        xc, bc, cc = [np.pad(z[q], ((0, pad), (0, 0))) for z in (x, b, c)]
        m = decay(ac)
        local = (m * (cc @ bc.T)) @ xc
        injection = xc.T @ (bc * m[-1, :, None])
        p = ac.cumprod()
        parts.append((local, p[:, None] * cc, p[-1], injection))
    rows = []
    for local, read, alpha, inj in parts:
        rows.append(local + read @ h.T)
        h = alpha * h + inj
    return np.concatenate(rows)[: len(a)], h


def conv(x, w, tail):
    z = np.concatenate((tail, x))
    n = len(w) - 1
    out = sum(v * z[j : j + len(x)] for j, v in enumerate(w))
    # A slice alone would keep the entire concatenated batch alive.
    return out, z[len(z) - n:].copy()


if __name__ == "__main__":
    rng = np.random.default_rng(29)
    t, p, n = 129, 5, 3
    a = rng.uniform(0.88, 1, t)
    a[39] = 0
    x, b, c, h = [rng.normal(size=z) for z in ((t, p), (t, n), (t, n), (p, n))]
    y, last = step(a, x, b, c, h)
    att = decay(a) * (c @ b.T)
    # A cut anywhere: ranks of lower left rectangles are bounded by N.
    ranks = [np.linalg.matrix_rank(att[i:, :i]) for i in range(1, t)]
    assert max(ranks) <= n
    assert np.all(att.diagonal() != 0)  # triangular, no SVD tolerance needed
    print("matrix rank, max cut rank", t, max(ranks))
    for size in (1, 16, 64, 129):
        out, end = chunks(a, x, b, c, h, size)
        np.testing.assert_allclose(out, y, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(end, last, atol=1e-12, rtol=1e-12)
        print(size, "max error", abs(out - y).max(), abs(end - last).max())
    out, bad = chunks(a, x, b, c, h, 64, True)
    np.testing.assert_allclose(out, y, atol=1e-12)
    assert not bad.any()
    print(
        "zero padding: state norm, next output error",
        np.linalg.norm(bad),
        abs((last - bad) * 0.9 @ c[0]).max(),
    )
    w = np.array([2.0, 1.0, -1.0, 3.0])
    init = np.zeros((3, p))
    u, _ = conv(x, w, init)
    ref, _ = step(a, u, b, c, h)
    cut = 37
    _, tail = conv(x[:cut], w, init)
    _, state = step(a[:cut], u[:cut], b[:cut], c[:cut], h)
    for ctx in (tail, init):
        z, _ = conv(x[cut:], w, ctx)
        out, _ = step(a[cut:], z, b[cut:], c[cut:], state)
        print(
            "conv and state output, first five errors",
            abs(z - u[cut:]).max(1)[:5],
            abs(out - ref[cut:]).max(1)[:5],
        )
        if ctx is tail:
            np.testing.assert_array_equal(out, ref[cut:])
        else:
            assert (out[3] != ref[cut + 3]).any()
            assert a[cut + 2] == 0
            for third_only in (False, True):
                part = u[cut:].copy()
                which = slice(2, 3) if third_only else slice(0, 2)
                part[which] = z[which]
                test, _ = step(a[cut:], part, b[cut:], c[cut:], state)
                expected = out if third_only else ref[cut:]
                np.testing.assert_array_equal(test[2:], expected[2:])
                print(
                    "third error alone" if third_only else "first two errors alone",
                    "fourth row",
                    abs(test[3] - ref[cut + 3]).max(),
                )
