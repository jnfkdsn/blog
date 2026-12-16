"""Compute the effect of normalization, residuals, FFN and gates on CPU."""
import torch
from torch.nn import functional as F
from decoder import Block, D, EPS, rms


def normalizations():
    x = torch.tensor([1., 3.])
    for u in [x, x+4, 2*x]:
        ln = F.layer_norm(u, u.shape, eps=EPS)
        rn = rms(u, torch.ones_like(u))
        torch.testing.assert_close(rn, F.rms_norm(u, u.shape, eps=EPS))
        print(u.tolist(), "LN", ln.tolist(), "RMS", rn.tolist())
    # One residual sublayer with zero update, downstream gradient (1,1).
    zero = torch.zeros_like(x)
    for pre in (True, False):
        def layer(v):
            n = lambda a: F.layer_norm(a, a.shape, eps=EPS)
            return v + zero*n(v) if pre else n(v + zero*v)
        jac = torch.autograd.functional.jacobian(layer, x)
        print("pre" if pre else "post", "output", layer(x).tolist(),
              "gradient of sum", jac.sum(dim=0).tolist())


def ffn():
    x = torch.tensor([-2., -1., 0., 1., 2.])
    print("GELU", F.gelu(x).tolist())
    # One feature reads coordinate 0 to control coordinate 1.
    u = torch.stack((x, torch.full_like(x, 3.)), 1)
    h = F.silu(u[:,0])*u[:,1]
    print("SwiGLU hidden", h.tolist())
    block = Block().double()
    def branch(v):
        return block.down(F.silu(block.gate(v)) * block.up(v))
    rows = torch.randn(3, D)
    altered = rows.clone()
    altered[0, 3] += 5
    for i in [1,2]:
        torch.testing.assert_close(branch(rows)[i], branch(altered)[i])
    print("change row 0, FFN max delta by row",
          (branch(rows) - branch(altered)).abs().amax(-1).tolist())
    a = torch.tensor([4., 8.])
    w = torch.tensor([[.5,.5],[-2.,2.]])
    gate = torch.tensor([.5,.25])
    print("gate before / after output", (w @ (gate*a)).tolist(), (gate * (w@a)).tolist())


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(17)
    torch.set_default_dtype(torch.float64)
    normalizations()
    ffn()
