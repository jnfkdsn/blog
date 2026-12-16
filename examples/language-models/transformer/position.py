"""Rotation, offsets, channels and projections. CPU float64."""
import math
import torch
from decoder import rope


def rotate(t):
    c, s = math.cos(t), math.sin(t)
    return torch.tensor([[c, -s], [s, c]])


def pair():
    q, k = torch.tensor([1., 0.]), torch.tensor([0., 1.])
    for i, j in [(2, 0), (5, 3), (5, 0), (7, 1)]:
        a, b = i*math.pi/6, j*math.pi/6
        z = (rotate(a) @ q) @ (rotate(b) @ k)
        torch.testing.assert_close(z, q @ rotate(b-a) @ k)
        print("query, key", i, j, "dot", round(z.item(), 7))
    w = torch.diag(torch.tensor([2., 1.]))
    r = rotate(math.pi/2)
    print("project then rotate", (r @ w @ q).tolist(), "reversed", (w @ r @ q).tolist())


def many():
    t = 11
    q, k = torch.randn(2, t, 6)
    x = torch.arange(t)

    def scores(pos):
        def partial(u):
            return torch.cat((rope(u[:, :4], pos), u[:, 4:]), dim=-1)
        return partial(q) @ partial(k).T

    z = scores(x)
    complex_q, complex_k = [torch.view_as_complex(u[:, :4].reshape(t,2,2)) for u in (q, k)]
    phase = (x[None, :] - x[:, None])[..., None]*torch.tensor([1., .01])
    alt = (complex_q.conj()[:,None]*complex_k[None]*torch.exp(1j*phase)).real.sum(-1)
    alt += q[:,4:] @ k[:,4:].T
    torch.testing.assert_close(z, alt)
    torch.testing.assert_close(z, scores(x+37))
    last = scores(torch.cat((x[:-1], x[:1])))
    torch.testing.assert_close(last[:-1, :-1], z[:-1, :-1])
    print("relative, shift, reset last (max abs)",
          *((z-candidate).abs().max().item() for candidate in (alt, scores(x+37), last)))
    print("adjacent pairs", rope(torch.tensor([[1.,2.,3.,4.]]),torch.tensor([1])).tolist())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(17)
    pair()
    many()
