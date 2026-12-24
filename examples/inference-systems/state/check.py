"""Small independent checks on CPU. No checkpoint or network access."""

import math

import torch

from history import PAGE, bounds, choose, encode, leading, quota, rows, upper
from prompts import score


def translation():
    # The four-row example uses groups of four instead of the device format's 32.
    mat = torch.arange(4, dtype=torch.float64)[:, None] + torch.tensor([0, 1, 2, 90])
    def decoded(x):
        lower = x.amin(1, keepdim=True)
        step = (x.amax(1, keepdim=True)-lower)/3
        digits = ((x-lower)/torch.where(step > 0, step, 1)).round()
        return lower+digits*step
    def weights(x):
        return (x[:, 2]/2).softmax(0)
    torch.testing.assert_close(decoded(mat.T).T, mat)
    assert decoded(mat)[:, 2].tolist() == [0., 1., 2., 3.]
    torch.testing.assert_close(weights(mat), weights(decoded(mat)))
    mat[:, 0] = 0
    torch.testing.assert_close(decoded(mat.T).T, mat)
    assert decoded(mat)[:, 2].tolist() == [0.]*4
    assert not torch.allclose(weights(mat), weights(decoded(mat)))
    print("row minima: common score shift vs lost score differences OK")


def packing():
    data = torch.arange(2*64*128).reshape(2, 64, 128).float().sin().bfloat16()
    for b in (2, 4, 8):
        for channel in (False, True):
            x = data.clone()
            x[0, :32, :32] = -3.5
            z = encode(x, b, channel)
            y = z.decode(torch.float32)
            assert sum(a.nbytes for a in z.tensors()) == x.numel()*(b/8+4/32)
            assert (y[0, :32, :32] == -3.5).all()
            # Build a scalar group at a known position without using decode.
            seq = x[1, 32:, 41] if channel else x[1, 41, 32:64]
            c = (1, 41, 1)
            for i, raw in enumerate(seq.tolist()):
                lo, step = z.lower[c].item(), z.step[c].item()
                code = min(2**b-1, max(0, round((raw-lo)/step)))
                packed = z.code[c][i//(8//b)].item()
                assert (packed >> (i*b % 8)) % (2**b) == code
                decoded = y[1, i+32, 41] if channel else y[1, 41, i+32]
                assert decoded == lo+step*code
    assert leading(130) == 0 and leading(160) == 32
    assert leading(4095) == 3936 and leading(4096) == 3968
    print("2, 4, 8 bits: storage, offsets, steps, constant groups, packed lanes OK")


def pages():
    # Query signs choose different extrema. Keep the same budget for a new query.
    x = torch.tensor([[[6., 0.], [0., -6.], [4., -4.], [4., -4.]]])
    x = x.repeat_interleave(PAGE//2, dim=1)
    q = torch.tensor([[[1., -1.]]])
    exact = (q @ x.transpose(-1, -2)).view(2, PAGE).amax(-1)
    cap = upper(q, bounds(x)).flatten()*math.sqrt(2)
    torch.testing.assert_close(cap, torch.tensor([12., 8.]))
    assert exact.tolist() == [6, 8]
    choice = choose(q, bounds(x), 1)
    assert rows(choice).flatten().tolist() == list(range(16))
    y = x.clone()
    y[:, :16, 0] = 10
    y[:, 16:, 0] = -10
    for sign, expected in [(1., 0), (-1., 1)]:
        a = torch.tensor([[[sign, 0.]]])
        assert choose(a, bounds(y), 1).item() == expected
    assert quota(3968) == 31
    print("signed page bounds before scaling", cap.tolist(), "maxima", exact.tolist())
    print("opposite queries choose opposite pages")


def shared_shift():
    # The two queries see the same keys. Their scaled logits are (4,0)
    # and (0,3). Changing the second feature shifts only the second head.
    q = torch.eye(2).unsqueeze(0) * math.sqrt(2)
    keys = torch.tensor([[[4., 0.], [0., 3.]]]).repeat_interleave(PAGE, dim=1)
    def trial(k):
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(2)
        torch.testing.assert_close(scores[:, :, ::PAGE], upper(q, bounds(k)))
        return scores.softmax(-1), choose(q, bounds(k), 1).item()
    before, a = trial(keys)
    after, b = trial(keys + torch.tensor([0., 2.]))
    torch.testing.assert_close(before, after, atol=1e-8, rtol=1e-6)
    assert (a, b) == (0, 1)
    print("same attention, shared page", a, "->", b)


def missing():
    for n in (1, 100, 1000, 10000):
        # One kept value +1. Discard n values -1 each with logit -ln 1000.
        a = torch.tensor([0.] + [-math.log(1000)]*n, dtype=torch.double).softmax(-1)
        lost = a[1:].sum().item()
        assert math.isclose(lost, n/(n+1000))
        assert math.isclose(1-(a[0].item()-lost), 2*lost)
        print(n, "dropped mass", round(lost, 6), "error", round(2*lost, 6))
    assert score("Paragraph 2 and 3", ["Paragraph 3"])["score"] == 0.5
    assert score("none", ["Paragraph 3"])["score"] == 0


if __name__ == "__main__":
    translation()
    packing()
    pages()
    shared_shift()
    missing()
