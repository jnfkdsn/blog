"""Two readers of a matrix product, separated by an update. Eager CPU FP64."""
import torch

from weights import A, BIAS, W


def run(mode):
    x = torch.tensor(A, dtype=torch.float64, requires_grad=True)
    w = torch.tensor(W, dtype=torch.float64, requires_grad=True)
    saved = w.clone() if mode == "snapshot" else w
    target = torch.tensor([[-0.5, 5.5], [-1.5, -7.5]], dtype=x.dtype)
    t = x @ saved + torch.tensor(BIAS, dtype=x.dtype)
    e = t - target
    loss = e.square().sum() / 2
    expected_dx = e.detach() @ w.detach().T
    expected_dw = x.detach().T @ e.detach()
    dw, = torch.autograd.grad(loss, w, retain_graph=True)
    assert torch.equal(dw, expected_dw)
    if mode == "late":
        dx, = torch.autograd.grad(loss, x)
    with torch.no_grad():
        w.add_(dw, alpha=-0.25)
        wrong = e @ w.T
    if mode != "late":
        try:
            dx, = torch.autograd.grad(loss, x)
        except RuntimeError as exc:
            message = "modified by an inplace operation"
            if mode != "early" or message not in str(exc):
                raise
            print(mode, "rejected:", message)
            return
    assert mode != "early", "expected a version mismatch with this PyTorch build"
    assert torch.equal(dx, expected_dx) and not torch.equal(dx, wrong)
    if mode == "late":
        print("t", t.tolist(), "residual", e.tolist())
        print("dw", dw.tolist(), "next w", w.tolist())
        print("manual read of new w", wrong.tolist())
    print(mode, "dx", dx.tolist())


if __name__ == "__main__":
    print(torch.__version__, "eager CPU FP64")
    for variant in ("late", "early", "snapshot"):
        run(variant)
