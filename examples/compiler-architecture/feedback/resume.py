"""One host action, then a new guard on the continuation. PyTorch 2.7.1 CPU."""
import torch

events = []
receipts = []
route = ["A"]


@torch.compiler.disable
def choose(z):
    receipts.append(z.item())
    events.append(f"emit({receipts[-1]:g})")
    return route[0]


def score(x):
    k = 2 * x + 1
    rule = choose(k)
    return k + 10 if rule == "A" else k * 3 + 10


def backend(gm, _):
    name = f"G{len(graphs) + 1}"
    graphs[name] = gm.code.strip()
    events.append("compile " + name)

    def invoke(*args):
        events.append("call " + name)
        return gm(*args)
    return invoke


if __name__ == "__main__":
    print(torch.__version__)
    graphs = {}
    compiled = torch.compile(score, backend=backend, dynamic=False, fullgraph=False)
    for i, rule in enumerate("AABBA"):
        events.clear()
        route[0] = rule
        answer = compiled(torch.tensor(i)).item()
        assert receipts == list(range(1, 2 * i + 2, 2))
        assert answer == (2 * i + 1) * (1 if rule == "A" else 3) + 10
        print(i, rule, " | ".join(events), "=>", answer)
    for name, code in graphs.items():
        print(name, code, sep="\n")
