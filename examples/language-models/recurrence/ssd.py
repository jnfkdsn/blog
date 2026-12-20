"""One Mamba-2 head after forming the input-dependent coefficients."""
import torch


def serial(a, b, c, x, h):
    y = []
    for decay, write, read, value in zip(a, b, c, x, strict=True):
        h = decay*h + torch.outer(write, value)
        y.append(read @ h)
    return torch.stack(y), h


def products(a):
    # Row i, column j: product from j+1 through i. No division by a prefix.
    count = len(a)
    grid = a[:, None].expand(count, count)
    lower = torch.ones_like(grid, dtype=torch.bool).tril(-1)
    return torch.where(lower, grid, 1.).cumprod(0).tril()


def blocks(a, b, c, x, h, width):
    output = []
    for i in range(0, len(a), width):
        d, w, r, u = [z[i:i+width] for z in (a, b, c, x)]
        l = products(d)
        p = d.cumprod(0)
        local = ((r @ w.T) * l) @ u
        from_past = p[:, None] * (r @ h)
        output.append(local + from_past)
        h = p[-1]*h + w.T @ (l[-1, :, None] * u)
    return torch.cat(output), h


def main():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(1)
    torch.manual_seed(26)
    a = torch.full((4,), .5)
    b = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [1., -1.]])
    x = torch.arange(1., 5.)[:, None]
    mat = (b @ b.T)*products(a)
    y, h = serial(a, b, b, x, torch.zeros(2, 1))
    torch.testing.assert_close(mat @ x, y)
    print("matrix", mat.tolist(), "rank whole / across 2",
          *[int(torch.linalg.matrix_rank(m)) for m in (mat, mat[2:, :2])])
    print("y", y.flatten().tolist(), "final h", h.flatten().tolist())
    a = torch.rand(11)
    b, c = torch.randn(2, 11, 3)
    x, h = torch.randn(11, 5), torch.randn(3, 5)
    for zero in (False, True):
        if zero:
            a[5] = 0.
        y, end = serial(a, b, c, x, h)
        for width in (1, 4, 11):
            z, last = blocks(a, b, c, x, h, width)
            torch.testing.assert_close(y, z)
            torch.testing.assert_close(end, last)
            print("reset", zero, "width", width, "Y / exit max",
                  f"{(z-y).abs().max():.3g}", f"{(last-end).abs().max():.3g}")


if __name__ == "__main__":
    main()
