"""Direct transport, dynamic derivative and finite Sinkhorn iterations."""
import torch

EPS = 1e-6


def balance(scores, rounds=20, eps=EPS):
    """V4 order. C[source, destination]. First row normalization uses softmax."""
    c = scores.softmax(dim=-1) + eps
    c = c / (c.sum(-2, keepdim=True) + eps)
    for _ in range(1, rounds):
        c = c / (c.sum(-1, keepdim=True) + eps)
        c = c / (c.sum(-2, keepdim=True) + eps)
    return c


def errors(c):
    return [(c.sum(dim) - 1).abs().max().item() for dim in (-1, -2)]


def dynamic(x):
    a = torch.sigmoid(4 * x.sum())
    return a * x + (1-a) * x.flip(0)


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    x = torch.tensor([3., -1.])
    for a in (1., .75, .5, 0.):
        b = torch.tensor([[a, 1-a], [1-a, a]])
        for n in [1, 4]:
            y = torch.linalg.matrix_power(b, n) @ x
            assert torch.allclose(y, 1 + (2*a-1)**n * (x-1))
            print("a", a, "steps", n, "streams", y.tolist())
    z = torch.tensor([1., -1.])
    j = torch.autograd.functional.jacobian(dynamic, z)
    u = torch.ones_like(z)
    h = 1e-6
    fd = (dynamic(z+h*u) - dynamic(z-h*u)) / (2*h)
    print("dynamic J", j.tolist(), "J @ ones", (j @ u).tolist())
    assert torch.allclose(j @ u, fd, atol=1e-8, rtol=0)
    for gap in (4., 16.):
        scores = torch.tensor([[gap, 0.], [0., 0.]])
        ideal = torch.sigmoid(torch.tensor(gap/2))
        print("gap", gap, "ideal diagonal (eps=0)", round(float(ideal), 8))
        for count in (1, 5, 20, 200):
            c = balance(scores, count)
            print(count, "row/col %.7g %.7g" % tuple(errors(c)),
                  "spectral %.8f" % torch.linalg.matrix_norm(c, ord=2))
        c = balance(scores, 20)
        print("C20", c.tolist())
        if gap == 16:
            assert errors(c)[0] > .02 and errors(c)[1] < 2e-6
            assert torch.linalg.matrix_norm(c, ord=2) > 1


if __name__ == "__main__":
    main()
