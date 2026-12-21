"""Full vs blocked layer reads, including the two-phase implementation."""
import math
import torch


def rms(v):
    return v * torch.rsqrt(v.square().mean(-1, keepdim=True) + 1e-6)


def read(queries, values):
    scores = queries @ rms(values).T
    return scores.softmax(-1) @ values, scores.logsumexp(-1)


def combine(y, logz, q, partial):
    s = q @ rms(partial)
    alpha = (s - logz).sigmoid()
    return y + alpha * (partial-y)


def run(embed, queries, layers, size, batched):
    blocks = [embed]
    reads, outputs = [], []
    for begin in range(0, len(layers), size):
        qs = queries[begin:min(begin+size, len(layers))]
        if batched:
            cached, logz = read(qs, torch.stack(blocks))
        partial = None
        for i, q in enumerate(qs):
            values = blocks if i == 0 else blocks + [partial]
            if not batched:
                h, _ = read(q, torch.stack(values))
            elif i == 0:
                h = cached[i]
            else:
                h = combine(cached[i], logz[i], q, partial)
            output = torch.tanh(layers[begin+i] @ rms(h))
            partial = output if i == 0 else partial+output
            reads.append(len(values))
            outputs.append(h)
        blocks.append(partial)
    # Check the inputs of every sublayer and one final depth read including the embedding.
    last, _ = read(queries[-1], torch.stack(blocks))
    return torch.stack(outputs+[last]), reads, len(blocks)


def rounding():
    # The large weight rounds to 1 in BF16. Compute both weights independently.
    for dtype in (torch.float64, torch.bfloat16):
        v = torch.tensor([[8., 0.], [0., 1.]], dtype=dtype)
        q = torch.tensor([0., 4.5], dtype=dtype)
        direct, _ = read(q, v)
        y, z = read(q, v[:1])
        s = q @ rms(v[1])
        merged = combine(y, z, q, v[1])
        separate = (z-s).sigmoid()*y + (s-z).sigmoid()*v[1]
        print(dtype, "s-z %.6f alpha %.8f" % (s-z, (s-z).sigmoid()),
              "first coordinate: direct %.8f merged %.8f separate %.8f" %
              (direct[0], merged[0], separate[0]))


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(73)
    q = torch.tensor([math.log(2.), 0.])
    for pair in [[[1., 1.], [-1., -1.]], [[1., -1.], [-1., 1.]]]:
        v = torch.tensor([[0., 1.]]+pair)
        print("scores", (rms(v) @ q).tolist())
        print("full", read(q,v)[0].tolist(), "block", read(q,torch.stack((v[0],v[1:].sum(0))))[0].tolist())
    L, d = 8, 6
    args = (torch.randn(d, requires_grad=True),
            torch.randn(L+1,d,requires_grad=True),
            (torch.randn(L,d,d)/math.sqrt(d)).requires_grad_())
    full = run(*args, 1, False)[0]
    for size in (1, 3, 4, 8):
        a, rows, n = run(*args,size,False)
        b = run(*args,size,True)[0]
        grads = [torch.autograd.grad(y[-1].square().sum(), args) for y in (a,b)]
        err = (a-b).abs().max().item()
        dg = max((x-y).abs().max().item() for x,y in zip(*grads))
        print("S",size,"reads",rows,"total",sum(rows),"final",n,
              "max errors %.2g %.2g" % (err,dg), "vs full %.5f" % (full[-1]-a[-1]).norm())
        assert max(err,dg)<1e-11 and n==1+math.ceil(L/size)
        if size==4:
            assert sum(rows)==18 and not torch.allclose(a[-1],full[-1])


if __name__ == "__main__":
    main()
    rounding()
