"""Four observations about the same Python function, pinned to PyTorch 2.7.1 CPU."""
import warnings

import torch

from record import branch


def run():
    a = torch.tensor([[3., -2.]])
    b = a.repeat(2, 1)
    print("PyTorch", torch.__version__, a.device)
    try:
        torch.fx.symbolic_trace(branch)
    except torch.fx.proxy.TraceError as exc:
        print("FX:", exc)
    else:
        raise AssertionError("reinspect this version's control-flow support")

    with warnings.catch_warnings(record=True) as messages:
        warnings.simplefilter("always")
        one = torch.jit.trace(branch, (a,))
    for message in sorted({str(w.message) for w in messages}):
        print("trace warning:", message)
    print("trace:", one.code.strip())
    print("two rows, first row", one(b)[0].tolist(), "source", branch(b)[0].tolist())
    assert torch.equal(one(a), branch(a)) and not torch.equal(one(b), branch(b))
    ones = torch.ones_like(b)
    print("two rows of ones, equal", torch.equal(one(ones), branch(ones)))
    assert torch.equal(one(ones), branch(ones))
    both = torch.jit.script(branch)
    print("script:", both.code.strip())
    assert torch.equal(both(a), branch(a)) and torch.equal(both(b), branch(b))

    graphs, executed = [], []

    def record(gm, example_inputs):
        graphs.append(gm.code)
        i = len(graphs)

        def call(*args):
            executed.append(i)
            return gm(*args)

        return call

    compiled = torch.compile(branch, fullgraph=True, backend=record, dynamic=False)
    for x in (a, b, a + 1):
        y = compiled(x)
        assert torch.equal(y, branch(x))
        print("rows", len(x), "graphs", len(graphs), "ran", executed[-1], "first", y[0].tolist())
    assert executed == [1, 2, 1] and len(graphs) == 2
    for index, code in enumerate(graphs, 1):
        print("graph", index, code.strip(), sep="\n")


if __name__ == "__main__":
    run()
