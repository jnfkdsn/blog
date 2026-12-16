"""Context, retrieval, scaling, masks, heads and permutation. CPU, PyTorch 2.7.1."""
from itertools import product
from math import log, sqrt
import torch
from torch.nn import functional as F


def read(q, k, v, allowed):
    s = (q @ k.transpose(-1, -2)) / sqrt(q.size(-1))
    masked = s.masked_fill(~allowed, -torch.inf)
    live = allowed.any(dim=-1, keepdim=True)
    # An empty row returns zero by convention. Avoid differentiating softmax(-inf, ...).
    a = masked.masked_fill(~live, 0).softmax(-1).masked_fill(~allowed, 0)
    return a, a @ v


def paths():
    for dilation in ([1, 1, 1], [1, 2, 4]):
        reach = {7}
        for gap in reversed(dilation):
            reach |= {i-gap for i in reach if i >= gap}
        print("gaps", dilation, "ancestors of 7", sorted(reach))
    states = list(product(range(3), repeat=3))
    assert len({sum(x*3**j for j, x in enumerate(s)) for s in states}) == 27
    print("distinct answer maps", len(states), "minimum bits", (len(states)-1).bit_length())
    for m in [1, 3, 7, 15]:
        p = torch.tensor([log(9.)]+[0.]*m).softmax(0)
        print("other records", m, "match", round(p[0].item(), 6))
    # A joint permutation of three records does not change a single lookup.
    k = torch.eye(3)
    q = log(4.)*k[:1]
    v = torch.tensor([[1., 0.], [0., 1.], [0., 0.]])
    a = (q @ k.T).softmax(-1)
    print("lookup", a.tolist(), "result", (a @ v).tolist())
    torch.testing.assert_close(a @ v, torch.tensor([[2/3, 1/6]]))
    print("two color histories, mean", torch.tensor([1.,3.]).mean().item(),
          torch.tensor([2.,2.]).mean().item())


def scaled():
    for d in [4, 64, 256]:
        q, k = torch.randn(2, 8192, d)
        raw = (q*k).sum(-1)
        print("width", d, "variance raw, scaled, self",
              *(round(y.var().item(), 5) for y in (raw, raw/sqrt(d), (q*q).sum(-1))))
    for z in [1., 4., 16.]:
        p = torch.tensor([z, 0.]).softmax(0)[0]
        print("gap", int(z), "p", f"{p:.9f}", "slope", f"{p*(1-p):.9f}")
    q = torch.tensor([[2., 0., 0., 0.]]).expand(3, -1).clone().requires_grad_()
    k = torch.tensor([[0., 0., 0., 0.], [log(3.), 0., 0., 0.], [log(12.), 0., 0., 0.]])
    v = torch.tensor([[2.], [10.], [90.]])
    allowed = torch.ones(3, 3, dtype=torch.bool).tril()
    a, o = read(q, k, v, allowed)
    print("weights", a.tolist(), "causal", o.flatten().tolist())
    torch.testing.assert_close(o[:, 0], torch.tensor([2., 8., 69.5]))
    allowed[0] = False
    a, o = read(q, k, v, allowed)
    sdpa = F.scaled_dot_product_attention(q[None,None], k[None,None], v[None,None],
                                          attn_mask=allowed)
    torch.testing.assert_close(sdpa[0, 0], o)
    o.sum().backward()
    assert (q.grad[0]==0).all() and q.grad.isfinite().all()
    print("all masked", torch.full((3,), -torch.inf).softmax(0).tolist(),
          "SDPA", sdpa[0,0,0].item(), "our row", o[0].item())
    print("zero value score 0", (torch.tensor([0.,log(3.),0.]).softmax(0) @
                                  torch.tensor([2.,10.,0.])).item())


def heads():
    q = torch.tensor([[[1.]], [[-1.]]])
    k = torch.tensor([[[log(3.)], [0.]]]).expand(2, -1, -1)
    v = torch.tensor([[[2.], [10.]]]).expand(2, -1, -1)
    m = torch.ones(1, 2, dtype=torch.bool)
    a, o = read(q, k, v, m)
    print("heads", a.tolist(), o.flatten().tolist())
    transform = torch.tensor([[.5,.5],[-2.,2.]])
    print("mixed", (transform @ o.flatten()).tolist())
    for i in range(2):
        torch.testing.assert_close(o[i], F.scaled_dot_product_attention(q[i],k[i],v[i]))
    torch.testing.assert_close(read(q,k.flip(1),v.flip(1),m)[1],o)
    print("shuffled keys only", read(q,k.flip(1),v,m)[1].flatten().tolist())
    # Two successive causal means, zero queries. Hold final input fixed.
    x = torch.tensor([[1., 3., 0.], [3., 1., 0.]])
    lower = torch.ones(3,3).tril()
    a = lower / lower.sum(-1, keepdim=True)
    y = x @ a.T
    print("causal means", y.tolist(), "twice", (y @ a.T)[:, -1].tolist())
    assert y[0,-1] == y[1,-1]


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.set_default_dtype(torch.float64)
    paths()
    scaled()
    heads()
