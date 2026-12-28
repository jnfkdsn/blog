"""Try to export one path of grouped() over two different shape domains."""
import torch
from torch.export import Dim
from observe import save
from symbolic import grouped, select


class Pack(torch.nn.Module):
    def forward(self, hidden, take):
        return grouped(hidden, take)


def example(n):
    return torch.arange(n*13, dtype=torch.float32).view(n, 13).clone(), torch.tensor([0, n-1])


def brief(e):
    return [s.strip().split(" #")[0] for s in str(e).splitlines()
            if s and any(t in s for t in ("Constraints violated", "satisfy", "Expected input",
                                        "Guard failed", " = 4*", "range", "of the form", "expected", "multiple"))
            and "/" not in s[:15]][:6]


def attempt(domain):
    try:
        ep = torch.export.export(Pack(), example(8), dynamic_shapes=({0: domain}, None), strict=True)
    except torch._dynamo.exc.UserError as e:
        return dict(rejected=brief(e))
    call = ep.module()
    cases = []
    for n in [4, 7, 8, 10, 12, 16, 20]:
        args = example(n)
        try:
            y = call(*args)
        except (AssertionError, RuntimeError, ValueError) as e:
            cases.append(dict(n=n, error=brief(e)))
        else:
            assert torch.equal(y, select(*args))
            cases.append(dict(n=n, ok=True))
    return dict(code=ep.graph_module.code.strip(), constraints=str(ep.range_constraints), calls=cases)


if __name__ == "__main__":
    with torch.no_grad():
        a = attempt(Dim("n", min=8, max=16))
        b = attempt(4*Dim("blocks", min=2, max=4))
        print(a, b.get("calls", b.get("rejected")))
        save("domain", dict(interval=a, multiples=b))
