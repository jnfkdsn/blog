"""Choose by scores, normalize among winners. No auxiliary loss or output scale."""
import math
import torch


def check(z, sigmoid, bias):
    scores = z.sigmoid() if sigmoid else z.softmax(0)
    ids = (scores + bias).topk(2).indices
    w = scores[ids] / scores[ids].sum()
    experts = torch.tensor([2., -1., 4.])
    y = w @ experts[ids]  # scalar, upstream gradient 1
    dz, = torch.autograd.grad(y, z)
    manual = torch.zeros_like(z)
    factor = 1 - scores[ids] if sigmoid else 1.
    manual[ids] = w * factor * (experts[ids]-y)
    torch.testing.assert_close(dz, manual)
    print("sigmoid" if sigmoid else "softmax", ids.tolist(),
          "weights", *(f"{i.item():.6f}" for i in w),
          "grad", *(f"{i.item():.6f}" for i in dz), f"sum={dz.sum().item():.6f}")


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    raw = torch.logit(torch.tensor([.8, .55, .5]))
    for bias in (torch.zeros(3), torch.tensor([0., 0., .045])):
        for offset in (0., math.log(2)):
            print("bias", bias.tolist(), "offset", offset)
            for sigmoid in (False, True):
                check((raw + offset).requires_grad_(), sigmoid, bias)
