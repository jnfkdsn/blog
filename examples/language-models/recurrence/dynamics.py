"""Discrete impulse responses, a continuous-time step and input-driven memory."""
import math
import torch


def main():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    a = torch.tensor([[.5, .25], [0., .75]])
    b, c, start = torch.tensor([1., 2.]), torch.tensor([2., -1.]), torch.tensor([1., 0.])
    x = torch.tensor([1., 2., -1., 0., 3., 1.])
    d = .25
    def power(matrix, i):
        return torch.linalg.matrix_power(matrix, i)
    kernel = torch.stack([c @ power(a, i) @ b for i in range(len(x))])
    offset = torch.stack([c @ power(a, i+1) @ start for i in range(len(x))])
    # conv1d computes cross-correlation, hence reverse the kernel.
    values = torch.nn.functional.conv1d(x[None, None], kernel.flip(0)[None, None],
                                       padding=len(x)-1)[0, 0, :len(x)]
    h, outputs = start.clone(), []
    for token in x:
        h = a @ h + token * b
        outputs.append(c @ h + d * token)
    torch.testing.assert_close(torch.stack(outputs), offset + values + d * x)
    print("C A^i B", kernel.tolist(), "initial", offset.tolist(), "output", torch.stack(outputs).tolist())
    # Continuous x'= -2 x + u, u=1.
    for dt in (.01, .5, 2.):
        a = math.exp(-2 * dt)
        exact = -math.expm1(-2 * dt) / 2
        print("step, retention, exact input, simplified input", dt, round(a, 6), round(exact, 6), dt)
    # Different markers at step 2 have zero content. Only their retention differs.
    for retention in (.9, .1):
        h, path = 0., []
        for a, u in zip((.5, retention, .5), (4., 0., 0.)):
            h = a * h + u
            path.append(h)
        print("selective retention", retention, "states", path)
    # Non-normal A: all eigenvalues inside the unit disk, transient growth.
    h = torch.tensor([0., 1.])
    a = torch.tensor([[.8, 2.], [0., .8]])
    print("first coordinate at 0,1,4,20,60",
          [round(float((power(a, i) @ h)[0]), 6) for i in (0, 1, 4, 20, 60)])


if __name__ == "__main__":
    main()
