"""Gated delta rule with precomputed q,k,v, retention a and step size b."""
import torch
from ssd import products


def serial(q, k, v, a, b, s):
    rows = []
    for query, key, value, decay, rate in zip(q, k, v, a, b, strict=True):
        old = decay*s
        residual = rate*(value - key @ old)
        s = old + torch.outer(key, residual)
        rows.append(query @ s)
    return torch.stack(rows), s


def scan(q, k, v, a, b, s):
    # Parallel doubling: i gets the contribution on its left as the earlier interval.
    eye = torch.eye(k.shape[-1], dtype=k.dtype)
    w = b[:, None]*k
    l = a[:, None, None]*(eye - w[:, :, None]*k[:, None, :])
    r = w[:, :, None]*v[:, None, :]
    d = 1
    while d < len(k):
        left, right = l[d:] @ l[:-d], l[d:] @ r[:-d] + r[d:]
        l, r = torch.cat((l[:d], left)), torch.cat((r[:d], right))
        d *= 2
    states = l @ s + r
    return torch.einsum("td,tdv->tv", q, states), states[-1]


def triangular(q, k, v, a, b, s):
    decay = products(a)
    p = a.cumprod(0)[:, None]
    h = ((b[:, None]*decay)*(k @ k.T)).tril(-1)
    rhs = b[:, None]*(v - p*(k @ s))
    e = torch.linalg.solve_triangular(h, rhs, upper=False, unitriangular=True)
    y = p*(q @ s) + ((q @ k.T)*decay) @ e
    return y, p[-1]*s + k.T @ (decay[-1, :, None]*e)


def prepare(q, k, v, a, b):
    # Factor the same block once for any incoming state.
    decay = products(a)
    p = a.cumprod(0)[:, None]
    h = ((b[:, None]*decay)*(k @ k.T)).tril(-1)
    rhs = b[:, None]*torch.cat((v, p*k), dim=1)
    result = torch.linalg.solve_triangular(h, rhs, upper=False, unitriangular=True)
    u, w = result.split((v.shape[1], k.shape[1]), dim=1)
    return u, w, p*q, (q @ k.T)*decay, p[-1], k.T*decay[-1]


def finish(prepared, s):
    u, w, read, local, retain, write = prepared
    e = u - w @ s
    return read @ s + local @ e, retain*s + write @ e


def wy(q, k, v, a, b, s):
    return finish(prepare(q, k, v, a, b), s)


def blocked(q, k, v, a, b, s, width=4, mode="carry"):
    out = []
    for start in range(0, len(a), width):
        if start and mode == "detach":
            s = s.detach()
        if start and mode == "reset":
            s = torch.zeros_like(s)
        z, s = triangular(*(x[start:start+width] for x in (q,k,v,a,b)), s)
        out.append(z)
    return torch.cat(out), s


def example():
    torch.manual_seed(28)
    q, k = torch.randn(2, 11, 3)
    k = torch.nn.functional.normalize(k)
    v = torch.randn(11, 2)
    a, b = .6+.4*torch.rand(2, 11)
    s = torch.randn(3, 2)
    return tuple(x.requires_grad_() for x in (q, k, v, a, b, s))


def loss(y, end):
    return .5*y[-1].square().sum() + .1*end.square().sum()


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    from ssd import serial as ssd
    ones = torch.ones(2, 1)
    v = torch.tensor([[3.], [5.]])
    half = torch.full((2,), .5)
    prepared = prepare(ones, ones, v, half, half)
    print("two rows, U W", prepared[0].flatten().tolist(), prepared[1].flatten().tolist())
    for h in (0., 1.):
        start = torch.tensor([[h]])
        gdn = finish(prepared, start)
        torch.testing.assert_close(gdn, serial(ones, ones, v, half, half, start))
        plain = ssd(half, .5*ones, ones, v, start)
        print("entry", h, "SSD / GDN rows", *(x[0].flatten().tolist() for x in (plain, gdn)))
    args = example()
    y, s = serial(*args)
    g = torch.autograd.grad(loss(y, s), args)
    print("d loss / d first value[0]", g[2][0, 0].item())
    def trial(h):
        with torch.no_grad():
            x = list(args)
            x[2] = x[2].clone()
            x[2][0,0] += h
            return loss(*serial(*x))
    fd = (trial(1e-5)-trial(-1e-5))/(2e-5)
    print("finite difference", fd.item())
    torch.testing.assert_close(g[2][0,0], fd, rtol=1e-5, atol=1e-9)
    for label, fn in (("scan", scan), ("triangle", triangular), ("precompute", wy), ("4+4+3", blocked),
                      ("detach", lambda *x: blocked(*x, mode="detach")),
                      ("reset", lambda *x: blocked(*x, mode="reset"))):
        z, last = fn(*args)
        grads = torch.autograd.grad(loss(z, last), args, allow_unused=True)
        grads = tuple(t if t is not None else torch.zeros_like(x) for t, x in zip(grads, args))
        print(label, "Y / exit / grad max error, first value grad",
              *(f"{float(val.detach()):.6g}" for val in ((z-y).abs().max(), (s-last).abs().max(),
                max((u-v).abs().max() for u,v in zip(grads,g)), grads[2][0,0])))
        if label != "reset":
            torch.testing.assert_close((z,last), (y,s))
        else:
            assert (z-y).abs().max() > .01
        if label in ("detach", "reset"):
            assert grads[2][0,0] == 0 and g[2][0,0] != 0
        else:
            torch.testing.assert_close(grads, g)


if __name__ == "__main__":
    main()
