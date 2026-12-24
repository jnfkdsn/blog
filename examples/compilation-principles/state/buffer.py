"""Compare an exported state transition with the stateful module that calls it."""
import torch


class Running(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("total", torch.tensor(0))

    def forward(self, x):
        self.total.add_(x)
        return self.total.clone()


def main():
    print(torch.__version__, "CPU int64")
    ep = torch.export.export(Running(), (torch.tensor(3),)).run_decompositions()
    for item in ep.graph_signature.input_specs:
        print("input", item.kind.name, item.arg.name, item.target)
    for item in ep.graph_signature.output_specs:
        print("output", item.kind.name, item.arg.name, item.target)
    print(ep.graph_module.code.strip())
    call = ep.module()
    state = torch.tensor(0)
    kept = []
    for value in (3, -1, 4):
        x = torch.tensor(value)
        new, result = ep.graph_module(state, x)
        kept.append(call(x))
        assert torch.equal(call.total, new) and torch.equal(kept[-1], result)
        print("before", state.item(), "input", value, "next", new.item(),
              "held", [v.item() for v in kept])
        state = new
    assert [v.item() for v in kept] == [3, 2, 6]
    _, wrong = ep.graph_module(torch.tensor(0), torch.tensor(-1))
    print("second call with reset state", wrong.item())
    kept[-1].fill_(99)
    print("write last output", kept[-1].item(), "buffer", call.total.item())
    assert call.total.item() == 6 and wrong.item() == -1


if __name__ == "__main__":
    main()
