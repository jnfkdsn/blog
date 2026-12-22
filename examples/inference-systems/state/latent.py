"""MLA algebra and a logical read model. NumPy, small matrices, no checkpoint."""

from math import ceil
import numpy as np


def partial(scores, values):
    m = scores.max(axis=-1, keepdims=True)
    weights = np.exp(scores - m)
    z = weights.sum(axis=-1, keepdims=True)
    return (weights/z) @ values, m + np.log(z)


def check(qrows):
    rng = np.random.default_rng(231)
    h, prefix, r, d, dr, v = 4, 37, 12, 6, 4, 5
    n = prefix + qrows
    C = rng.normal(size=(n, r))
    K, V = (rng.normal(size=(h, r, w))/np.sqrt(r) for w in (d, v))
    Q = rng.normal(size=(h, qrows, d))

    def rotate(x, pos):
        angle = pos[:, None] * np.array([0.17, 0.02])
        a, b = np.split(x, 2, axis=-1)
        return np.concatenate((a*np.cos(angle)-b*np.sin(angle),
                               a*np.sin(angle)+b*np.cos(angle)), axis=-1)

    qr = rotate(rng.normal(size=(h, qrows, dr)), np.arange(prefix, n))
    kr = rotate(rng.normal(size=(n, dr)), np.arange(n))
    pos = qr @ kr.T
    valid = np.arange(n) <= np.arange(prefix, n)[:, None]
    def mask(s):
        return np.where(valid, s, -np.inf)

    scale = 1/np.sqrt(d+dr)
    keys, values = C @ K, C @ V
    ref = scale*(Q @ keys.swapaxes(-1, -2) + pos)
    y, _ = partial(mask(ref), values)

    # A separate path never expands the old content vectors.
    content = (Q @ K.swapaxes(-1, -2)) @ C.T
    scores = scale*(content + pos)
    latent, _ = partial(mask(scores), C)
    z = latent @ V
    # Can a one-KV-head interface represent this read? Share storage for K and V.
    cache = np.column_stack([C, kr])
    mapped = np.concatenate((Q @ K.swapaxes(-1, -2), qr), axis=-1)
    hidden, _ = partial(mask(scale * (mapped @ cache.T)), cache[:, :r])
    np.testing.assert_allclose(hidden @ V, y, rtol=0, atol=1e-12)
    assert np.shares_memory(cache, cache[:, :r])
    # A common attention weight vector would be wrong even with one KV head.
    wrong = np.broadcast_to(hidden[:1], hidden.shape) @ V
    print("shared K,V views, common probability max error", round(np.abs(y-wrong).max(), 4))

    # Mix absorbed history with an expanded causal suffix using one normalization.
    old, a = partial(scores[:, :, :prefix], C[:prefix])
    old = old @ V
    new, b = partial(mask(ref)[:, :, prefix:], values[:, prefix:])
    mass = np.logaddexp(a, b)
    joined = old*np.exp(a-mass) + new*np.exp(b-mass)
    for x1, x2 in [(scores, ref), (z, y), (joined, y)]:
        np.testing.assert_allclose(x1, x2, rtol=0, atol=1e-12)
    def err(variant):
        u, _ = partial(mask(variant), C)
        return u @ V - y
    tests = [scores-ref, z-y, joined-y, err(scale*content),
             err((content+pos)/np.sqrt(r+dr)), (old+new)/2-y]
    print("rows", qrows, "old fraction", round(np.exp(a-mass).min(), 5),
          round(np.exp(a-mass).max(), 5))
    print("head   score     output     joined    no_pos   new_scale   mean")
    for i in range(h):
        print(i, *[f"{np.max(np.abs(x[i])):.3g}" for x in tests])
    assert all(np.max(np.abs(x)) > 1e-3 for x in tests[3:])


def budget(heads, layers, length=4096):
    # DeepSeek-V2 / V2-Lite. Only the existing prefix is counted here.
    r, d, dr, v = 512, 128, 64, 128
    expanded = d + dr + v
    print("heads", heads, "layer prefix and full stack MiB")
    for name, cols in [("expanded", heads*expanded),
                       ("shared_rope", heads*(d+v)+dr), ("latent", r+dr)]:
        one = length*cols*2/(1 << 20)
        print(name, one, one*layers)
    print("query rows (tile cap 64), heads per tile, requested MiB, expanded/absorbed MMAC")
    tile = 64
    for m in (1, 128, 256):
        for g in [1, 2, 4, heads]:
            mib = 2*length*(r+dr)*ceil(heads/g)*ceil(m/tile)/(1 << 20)
            # One expansion per old row vs projections on each new row.
            base = heads*(length*r*(d+v) + m*length*expanded)
            absorbed = heads*(m*r*(d+v) + m*length*(2*r+dr))
            print(m, g, mib, round(base/1e6, 2), round(absorbed/1e6, 2))


if __name__ == "__main__":
    for count in (1, 8):
        check(count)
    budget(16, 27)
    budget(128, 60)
