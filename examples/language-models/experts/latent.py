"""A dimensional model and a small counterexample to losing routing information."""
import torch


def cost(d, width, m, n, k):
    # All k experts remote, one independent message each way, BF16 payload.
    per = 2*width*m
    projections = 0 if d == width else 2*d*width
    print(f"width={width} k={k} stored={n*per} active={k*per}",
          f"proj={projections} gate={n*d} roundtrip_KiB={2*k*width*2/1024:g}")


def null_direction():
    # P maps R3 to R2. R reads the direction lost by P.
    torch.manual_seed(7)
    p = torch.tensor([[1., 0., 0.], [0., 1., 0.]])
    q = torch.tensor([[1.,0.], [0.,1.], [1.,1.]])
    r = torch.tensor([[0.,0.,1.], [0.,0.,-1.]])
    inputs = torch.tensor([[1., 1., 1.], [1., 1., -1.]])
    low = inputs @ p.T
    ids = (inputs @ r.T).argmax(-1)
    rows = torch.stack([low, low.flip(-1)*torch.tensor([1., 2.])],1)
    chosen = rows[torch.arange(len(rows)), ids]
    outputs = chosen @ q.T
    print("compressed", low.tolist(), "selected", ids.tolist(), "outputs", outputs.tolist())
    assert torch.equal(rows[0], rows[1]) and not torch.equal(outputs[0], outputs[1])
    assert torch.equal(outputs[:, 2], outputs[:, 0]+outputs[:, 1])


if __name__ == '__main__':
    for width, n, k in [(4096,512,22),(1024,512,22),(4096,128,6),(1024,512,24)]:
        cost(4096, width, 2688, n, k)
    null_direction()
