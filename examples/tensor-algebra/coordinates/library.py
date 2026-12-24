"""可选的 PyTorch CPU 对照。这里都用小整数，差分一项显式指定 float32。"""
import torch

from merge import differences, scatter
from trace_read import broadcast


def demo():
    print("PyTorch", torch.__version__, "CPU")
    x = torch.tensor([[10, 11], [20, 21], [30, 31], [40, 41]], device="cpu")
    p = torch.tensor([2, 0, 2], device=x.device)
    index = p[:, None].expand(-1, 2)
    rows = torch.gather(x, 0, index)
    print("same row", rows.tolist())
    assert rows.tolist() == [x[i].tolist() for i in p.tolist()]

    # expand 的两列可能共用同一个存储位置。先复制，再只改一格。
    changed = index.clone()
    changed[0, 1] = 3
    cells = torch.gather(x, 0, changed)
    print("per cell", cells.tolist())
    assert cells.tolist() == [[30, 41], [10, 11], [30, 31]]
    empty = torch.gather(x, 0, index[:0])
    print("empty index", tuple(empty.shape))
    assert tuple(empty.shape) == (0, 2)

    z, v = x.new_tensor([10, 20, 30]), x.new_tensor([4, 5, 6])
    total = torch.scatter_add(z, 0, p, v)
    print("scatter_add", total.tolist())
    assert total.tolist() == scatter(z.tolist(), p.tolist(), v.tolist(), add=True)

    for a, b in [((0, 2), (1, 2)), ((0, 2), (0, 3))]:
        left, right = torch.zeros(a, device=x.device), torch.ones(b, device=x.device)
        try:
            actual = tuple((left + right).shape)
        except RuntimeError:
            if b != (0, 3):
                raise
            actual = "incompatible"
        try:
            wanted = broadcast(a, b)
        except ValueError:
            wanted = "incompatible"
        print("broadcast", a, b, actual)
        assert actual == wanted

    for exp in range(24, 28):
        signal = torch.tensor([1, 2**exp, 2], dtype=torch.float32, device="cpu")
        d = signal[1:] - signal[:-1]
        total = (d[0] + d[1]).item()
        direct = (signal[2] - signal[0]).item()
        print("float32", exp, d.tolist(), total, direct)
        assert (tuple(d.tolist()), total, direct) == differences(exp)[1:]


if __name__ == "__main__":
    demo()
