"""Two source programs, exported separately. CPU int64, no overflow."""
from itertools import product
import torch
from torch.export import export


class Selected(torch.nn.Module):
    def forward(self, x, take):
        return x[take].sum()


class Dense(torch.nn.Module):
    def forward(self, x, take):
        return torch.where(take, x, 0).sum()


def main():
    print(torch.__version__, "CPU int64")
    x = torch.tensor([8, 4, 8, 9, 4, 7, 8])
    mask = torch.tensor([True, False, True, True, False, False, True])
    programs = []
    for fn in (Selected(), Dense()):
        ep = export(fn, (x, mask), strict=False)
        print(type(fn).__name__)
        print(ep.graph_module.code.strip())
        for node in ep.graph.nodes:
            v = node.meta.get("val")
            if isinstance(v, torch.Tensor):
                print(node.name, tuple(v.shape))
        programs.append(ep.module())
    for bits in product((False, True), repeat=x.numel()):
        expected = sum(v for v, b in zip(x.tolist(), bits) if b)
        for run in programs:
            assert run(x, torch.tensor(bits)).item() == expected
    print("128 masks agree with ordered integer sum")


if __name__ == "__main__":
    main()
