"""Isolate the channel pooling and group boundaries of DeepSeek-V4 (CPU).
Synthetic pre-projected rows. Does not perform RMSNorm, RoPE, quantization or attention.
"""
import torch


def prefill(values, scores, bias):
    # rows: [T, paths, channels]; first path in overlap mode feeds the NEXT group.
    r = len(bias)
    n = len(values) // r
    def arrange(x, pad, add_bias=False):
        xs = x[:n*r].unflatten(0, (n, r))
        if add_bias:
            xs = xs + bias
        if x.size(1) == 1:
            return xs[:, :, 0]
        before = torch.full_like(xs[:1, :, 0], pad)
        return torch.cat((torch.cat((before, xs[:-1, :, 0])), xs[:, :, 1]), 1)
    return (arrange(values, 0) * arrange(scores, -torch.inf, True).softmax(1)).sum(1)


def stream(values, scores, bias, drop_previous=False):
    r = len(bias)
    previous, pending, published = [], [], []
    for t, (v, s) in enumerate(zip(values, scores)):
        pending.append((v, s + bias[t % r]))
        if len(pending) == r:
            rows = [(a[0], b[0]) for a, b in previous] + [(a[-1], b[-1]) for a, b in pending]
            vs, gs = map(torch.stack, zip(*rows))
            w = (gs - gs.max(0).values).exp()
            published.append((w * vs).sum(0) / w.sum(0))
            previous = pending if v.size(0) == 2 and not drop_previous else []
            pending = []
        assert len(published) == (t + 1) // r
        yield published.copy(), len(pending)


def accumulate(values, scores, bias):
    """HCA alternative. Only three vectors for the active group. No future query."""
    r = len(bias)
    assert values.size(1) == 1
    for t, (v, s) in enumerate(zip(values[:, 0], scores[:, 0])):
        g = s + bias[t % r, 0]
        if t % r == 0:
            peak, num, den = g, v, torch.ones_like(v)
        else:
            high = torch.maximum(peak, g)
            old, new = (peak - high).exp(), (g - high).exp()
            num, den = old * num + new * v, old * den + new
            peak = high
        if t % r == r - 1:
            yield num / den


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(19)
    for r in [4, 128]:
        shape = (2*r + 1, 2 if r == 4 else 1, 3)
        v, g = torch.randn(shape), torch.randn(shape)
        bias = torch.randn(r, *shape[1:])
        full = prefill(v, g, bias)
        for t, (published, tail) in enumerate(stream(v, g, bias)):
            if published:
                torch.testing.assert_close(torch.stack(published), full[:len(published)])
            if t in (r-2, r-1, r, 2*r-1, 2*r):
                print("ratio, last position, published, pending", r, t, len(published), tail)
        if r == 128:
            accum = torch.stack(list(accumulate(v, g, bias)))
            torch.testing.assert_close(accum, full)
            print("HCA incremental accumulation max error", (full-accum).abs().max().item())
        if r == 4:
            bad, _ = list(stream(v, g, bias, True))[-1]
            torch.testing.assert_close(bad[0], full[0])
            assert not torch.allclose(bad[1], full[1])
            print("omit overlap: group 1 max error", (bad[1]-full[1]).abs().max().item())
            # At t=6, using the final prefill output for group 1 leaks position 7.
            changed = v.clone()
            changed[7] += 5.
            other = prefill(changed, g, bias)
            torch.testing.assert_close(other[0], full[0])
            assert not torch.allclose(other[1], full[1])
            print("perturb position 7: per-group max delta", (other-full).abs().amax(1).tolist())
    # One continuous prefix, counting all 43 attention layers (not prediction modules).
    for length in (127, 128, 4096, 32768):
        stored = 21*(length//4) + 20*(length//128)
        visible = 43 * min(length, 128) + 21 * min(length//4, 512) + 20*(length//128)
        print("length, completed entries, attention entries for final row", length, stored, visible)


if __name__ == "__main__":
    main()
