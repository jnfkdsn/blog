"""Separate the two contributions to a shared embedding table."""
import torch
from torch.nn import functional as F

BASE = torch.tensor([[1., 0.], [0., 1.], [0., 0.]], dtype=torch.float64)


def objective(e, u):
    h = F.embedding(torch.tensor([0]), e)
    return F.cross_entropy(h @ u.T, torch.tensor([1]))


def main():
    e = BASE.clone().requires_grad_()
    u = BASE.clone().requires_grad_()
    shared = BASE.clone().requires_grad_()
    initial = objective(e, u)
    assert initial == objective(shared, shared)
    initial.backward()
    objective(shared, shared).backward()
    assert u.data_ptr() != e.data_ptr()
    p = (BASE @ BASE[0]).softmax(0)
    g = p - p.new_tensor([0, 1, 0])
    torch.testing.assert_close(e.grad[0], BASE.T @ g)
    torch.testing.assert_close(u.grad, torch.outer(g, BASE[0]))
    torch.testing.assert_close(shared.grad, e.grad + u.grad)
    print("order: 雨 了 止")
    print("p", p.tolist())
    for which, grad in [("input", e.grad), ("output", u.grad), ("tied", shared.grad)]:
        print(which, grad.tolist())
    step = 1e-6
    estimate = torch.empty_like(BASE)
    for i in range(BASE.numel()):
        d = torch.zeros_like(BASE)
        d.view(-1)[i] = step
        estimate.view(-1)[i] = (objective(BASE+d, BASE+d) - objective(BASE-d, BASE-d))/(2*step)
    print("max central difference error", float((estimate-shared.grad).abs().max()))
    torch.testing.assert_close(estimate, shared.grad, rtol=0, atol=1e-9)
    with torch.no_grad():
        e -= 0.1 * e.grad
        u -= 0.1 * u.grad
        shared -= 0.1 * shared.grad
        assert not torch.equal(e, u)
        for name, x, weights in [("independent", e, u), ("shared", shared, shared)]:
            next_dist = (weights @ x[0]).softmax(0)
            torch.testing.assert_close(next_dist[1], (-objective(x, weights)).exp())
            print(name, "after update p(雨,了,止)", next_dist.tolist())
        print("new row for 雨", e[0].tolist(), u[0].tolist(), shared[0].tolist())
        print("loss before / independent / tied", initial.item(), objective(e, u).item(),
              objective(shared, shared).item())


if __name__ == "__main__":
    main()
