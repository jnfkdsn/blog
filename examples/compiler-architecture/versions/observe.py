"""PyTorch CPU observations, pinned by the lab notes, no MiniTensor needed."""
from struct import pack, unpack
import torch


class Pair(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("w", torch.tensor([[1.,0.], [0.,1.], [1.,1.]]))

    def forward(self, x, residual):
        return torch.relu(x @ self.w + residual)


def export():
    batch = torch.export.Dim("batch", min=2, max=8)
    model = Pair()
    ep = torch.export.export(model, (torch.ones(4,3), torch.ones(4,2)),
                             dynamic_shapes=({0:batch}, {0:batch}), strict=True)
    module = ep.module()
    print("range", ep.range_constraints)
    for m, n in ((1,1),(2,2),(4,4),(7,7),(8,8),(9,9),(4,1)):
        x, r = torch.ones(m,3), torch.ones(n,2)
        ref = model(x, r)
        try:
            y = module(x,r)
        except RuntimeError as exc:
            message = str(exc).splitlines()[0]
        else:
            assert torch.equal(y,ref)
            message = "accepted"
        print((m,n), "eager", tuple(ref.shape), "export", message,
              "service", 2 <= m <= 8 and n == m)


def prepare():
    for shape in ((2,3), (1,3), (3,1)):
        w = torch.zeros(shape)
        p = w.T.contiguous()
        q = w.T.clone(memory_format=torch.contiguous_format)
        w[0,0] = 1
        print(shape, tuple(w.T.stride()), "same start", w.data_ptr()==p.data_ptr(),
              "after write", p[0,0].item(), q[0,0].item())
        assert q.is_contiguous() and p.is_contiguous() and q[0,0].item() == 0


def f32(v):
    return unpack("<f", pack("<f",v))[0]


def batching():
    # All exact products and their sums for this two-term example fit in
    # binary64. This shortcut is not a general implementation of FP32 FMA.
    e = 2.**-13
    p = -(1+e)*(1-e)
    print("separate", f32(1+f32(p)), "once", f32(1+p))
    for m in (1,2,3,4,5,7,8,16):
        x,w = torch.zeros(m,16), torch.zeros(16,16)
        x[:,0],x[:,1] = 1.,-(1+e)
        w[0,:],w[1,:] = 1.,1-e
        y = torch.mm(x,w).relu()
        print("M",m,"values",torch.unique(y).tolist())


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(torch.__version__, torch.get_num_threads(), torch.get_float32_matmul_precision())
    export()
    prepare()
    batching()
