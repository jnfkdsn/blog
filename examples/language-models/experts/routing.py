"""A split FFN, a discontinuity, and next-token supervision with frozen experts."""
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def split():
    torch.manual_seed(7)
    x = torch.randn(6, 4)
    a, b, d = [torch.randn(4, 12) for _ in range(3)]

    def f(x, a, b, d):
        return (F.silu(x @ a) * (x @ b)) @ d.T

    pieces = [f(x, *m) for m in zip(*(w.chunk(3, 1) for w in (a, b, d)))]
    y = f(x, a, b, d)
    torch.testing.assert_close(sum(pieces), y)
    print("split error", float((sum(pieces)-y).abs().max()),
          "uniform mean/norm", float(torch.stack(pieces).mean(0).norm()/y.norm()))


def combine(z, experts, k, renorm):
    idx = z.topk(k).indices
    weights = z[idx].softmax(0) if renorm else z.softmax(0)[idx]
    return weights @ experts[idx], idx, weights


def check(k, renorm):
    z = torch.tensor([1., 0., -1.], requires_grad=True)
    e = torch.tensor([[2., 0.], [-1., 1.], [3., 4.]], requires_grad=True)
    g = torch.tensor([1., -0.5])
    y, ids, w = combine(z, e, k, renorm)
    dz, de = torch.autograd.grad(y @ g, (z, e))
    with torch.no_grad():
        a = torch.zeros_like(z).scatter(0, ids, w)
        base = a if renorm else z.softmax(0)
        expected = a * (e @ g) - base * (g @ y)
        torch.testing.assert_close(expected, dz)
        torch.testing.assert_close(a[:, None]*g, de)
        delta = 1e-5
        def f(offset):
            return combine(z+offset, e, k, renorm)[0] @ g
        fd = torch.stack([(f(v)-f(-v))/(2*delta) for v in torch.eye(3)*delta])
        torch.testing.assert_close(fd, dz, atol=1e-9, rtol=1e-7)
        print(k, "selected" if renorm else "global", "g.y", round(float(g@y), 6),
              "dz", [round(float(v), 6) for v in dz], "fd_err", f"{(fd-dz).abs().max():.2g}")


def boundary():
    for eps in (0.1, 0.001, 1e-5):
        def f(t):
            return combine(torch.tensor([t, 0.]), torch.tensor([2., -1.]), 1, True)[0]
        print("crossing", eps, "sides", float(f(-eps)), float(f(eps)),
              "secant", round(float((f(eps)-f(-eps))/(2*eps)), 2))


def train(k, renorm):
    # Two frozen context rows, opposite next-token targets. Only the router learns.
    context = torch.tensor([[1., 1.], [1., -1.]])
    target = torch.tensor([0, 1])
    expert_logits = torch.tensor([[2., 0.], [0., 2.]])
    w = torch.tensor([[.2, 0.], [-.2, 0.]], requires_grad=True)
    for step in range(31):
        z = context @ w.T
        batch = [combine(row, expert_logits, k, renorm) for row in z]
        logits = torch.stack([out for out, _, _ in batch])
        loss = F.cross_entropy(logits, target)
        grad, = torch.autograd.grad(loss, w)
        if step in (0, 1, 2, 30):
            print(k, "selected" if renorm else "global", step,
                  "loss", round(loss.item(), 6), "p(expert0)",
                  [round(x, 4) for x in z.softmax(-1)[:, 0].tolist()],
                  "top", z.argmax(-1).tolist())
        w = (w-0.5*grad).detach().requires_grad_()
    assert z.argmax(-1).tolist() == ([0, 0] if k == 1 and renorm else [0, 1])


if __name__ == "__main__":
    split()
    for k in (1, 2):
        for renorm in (True, False):
            check(k, renorm)
    boundary()
    for case in ((1, True), (1, False), (2, True)):
        train(*case)
