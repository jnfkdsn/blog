"""Broadcasting, gradients and views on the CPU. Run with PyTorch 2.7.1."""
from itertools import product
import platform

import torch


def broadcast():
    # Include the asymmetric cases (0,1) and (1,0) in both directions.
    cases = 0
    for r, c, k in product(range(4), repeat=3):
        x = torch.arange(r*c).reshape(r, c)
        b = torch.arange(k)
        valid = k == c or k == 1 or c == 1
        try:
            t = x + b
        except RuntimeError:
            if valid:
                raise
        else:
            assert valid and t.shape == (r, k if c == 1 else c)
            assert (t.shape == x.shape) == (k == 1 or k == c)
            for i, j in product(range(r), range(t.size(1))):
                assert t[i, j] == x[i, 0 if c == 1 else j] + b[0 if k == 1 else j]
        cases += 1
    print("broadcast shape and indices", cases, "cases including zero lengths")
    square = torch.tensor([[-5, -2], [3, 1]])
    m = square.amax(1)
    assert (square - m).tolist() == [[-3, -5], [5, -2]]
    assert (square - m[:, None]).tolist() == [[-3, 0], [0, -2]]
    print("square", (square - m).tolist(), "restored axis", (square - m[:, None]).tolist())
    b = torch.tensor([1., -2., 2.], requires_grad=True)
    x = torch.tensor([[-6., 0., -6.], [2., 3., -1.]])
    g = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    ((x + b) * g).sum().backward()
    assert torch.equal(b.grad, g.sum(dim=0))
    print("G", g.tolist(), "gradient of b", b.grad.tolist())


def storage():
    x = torch.tensor([[-6., 0., -6.], [2., 3., -1.]])
    xt = x.t().contiguous().t()
    for matrix in (x, xt):
        flat = matrix.reshape(-1)
        assert torch.equal(flat, x.view(-1))
        shares = matrix.data_ptr() == flat.data_ptr()  # nonempty, both start at offset 0
        assert shares == (matrix is x)
        print("strides", matrix.stride(), "reshape shares start", shares)
        try:
            matrix.view(-1)
        except RuntimeError:
            if matrix is x:
                raise
        else:
            assert matrix is x
    t = x + torch.tensor([1., -2., 2.])
    assert t[:, 1].storage_offset() == 1
    for name, value, sizes in (("view", t[:, 0], (8, 16, 24)),
                               ("copy", t[:, 0].clone(), (8, 8, 8))):
        width = value.element_size()
        measured = (value.numel() * width, ((value.numel()-1) * value.stride(0)+1) * width,
                    value.untyped_storage().nbytes())
        assert measured == sizes
        print(name, "element bytes, span, storage", measured)


if __name__ == "__main__":
    print("Python", platform.python_version(), "PyTorch", torch.__version__)
    broadcast()
    storage()
