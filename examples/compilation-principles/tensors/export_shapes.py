"""PyTorch 2.7.1+cpu. Inspect the exported graph and actually call its module."""
import torch
from torch.export import Dim, export


class Scores(torch.nn.Module):
    def forward(self, x, w, b):
        t = x @ w + b
        return t - t.amax(dim=1, keepdim=True)


class Select(torch.nn.Module):
    def forward(self, x, take):
        return x[take]


def describe(ep):
    for node in ep.graph.nodes:
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor):
            print(node.name, tuple(val.shape))
    print("ranges", ep.range_constraints)


def run():
    print(torch.__version__, "cpu")
    x = torch.arange(12, dtype=torch.float32).reshape(3, 4)
    w = torch.ones(4, 5)
    b = torch.arange(5, dtype=torch.float32)
    m = Dim("M", min=2, max=6)
    n = Dim("N", min=2, max=9)
    src = Scores()
    graph = export(src, (x, w, b), dynamic_shapes=({0: m}, {1: n}, {0: n}), strict=False)
    describe(graph)
    compiled = graph.module()
    for rows, cols, size in ((2, 8, 8), (2, 8, 1), (4, 1, 8), (1, 5, 5), (7, 5, 5)):
        args = torch.ones(rows, 4), torch.ones(4, cols), torch.arange(size, dtype=x.dtype)
        y = src(*args)
        print("M,N,P", (rows, cols, size), "source", tuple(y.shape))
        try:
            actual = compiled(*args)
        except RuntimeError as exc:
            print("  rejected", str(exc).splitlines()[0])
            if not ((cols != size and "equal to" in str(exc)) or
                    (rows == 7 and "<= 6" in str(exc))):
                raise
        else:
            print("  accepted", tuple(actual.shape))
            assert rows <= 6 and size == cols and torch.equal(actual, y)
    pick = Select()
    mask = torch.tensor([False, True, False])
    graph = export(pick, (x, mask), dynamic_shapes=({0: m}, {0: m}), strict=False)
    describe(graph)
    print(graph.graph)
    compiled = graph.module()
    for bits in ("000", "010", "101", "111"):
        take = torch.tensor([c == "1" for c in bits])
        result = compiled(x, take)
        assert torch.equal(result, pick(x, take))
        print(bits, tuple(result.shape), result[:, 0].tolist())


if __name__ == "__main__":
    run()
