"""Chapter 8. Rewrite one closed family of inference graphs, PyTorch 2.7.1 CPU."""
from copy import deepcopy
import operator
from pathlib import Path
import sys

import torch
from torch.fx import symbolic_trace

# Reuse the chapter 7 proof. Keep tensors/ and transform/ next to one another.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tensors"))
from analysis import Interval, allows_elision

B = 2**24


def single(x, c):
    t = x + c
    return t - t.amax(dim=1, keepdim=True)


def pair(x, c):
    t = x + c
    y = t - t.amax(dim=1, keepdim=True)
    return y, t


def peak(x, c):
    t = x + c
    m = t.amax(dim=1, keepdim=True)
    return t - m, m


def match(graph):
    """Only these pure operations, direct arguments and flat return signatures."""
    nodes = list(graph.nodes)
    if [node.op for node in nodes] != [
        "placeholder", "placeholder", "call_function", "call_method", "call_function", "output"
    ]:
        return None
    x, c, t, m, y, out = nodes
    if x.args or c.args or t.kwargs or y.kwargs:
        return None
    if t.target is not operator.add or t.args != (x, c):
        return None
    if (m.target != "amax" or m.args != (t,) or set(m.kwargs) != {"dim", "keepdim"}
            or type(m.kwargs["dim"]) is not int or m.kwargs["dim"] != 1
            or m.kwargs["keepdim"] is not True):
        return None
    if y.target is not operator.sub or y.args != (t, m):
        return None
    if out.args[0] not in (y, (y, t), (t, y), (y, m)):
        return None
    return x, c, t, m, y


def result_shape(xs, cs):
    """This rule covers two matrices and a single offset per output row."""
    if len(xs) != 2 or len(cs) != 2:
        return None
    rows, width = xs
    other, cols = cs
    if cols != 1 or width < 1 or min(rows, other) < 0:
        return None
    if rows != other and rows != 1 and other != 1:
        return None
    return (other if rows == 1 else rows, width)


def rewrite(gm, xs, cs, scores, offsets, log=False):
    """Return a new GraphModule or None. Its caller must enforce the contract."""
    shape = result_shape(xs, cs)
    if shape is None or not allows_elision(scores, offsets):
        return None
    new = deepcopy(gm)
    g = new.graph
    found = match(g)
    if found is None:
        return None
    x, c, t, m, y = found
    if log:
        print("users before", [n.name for n in t.users])
    with g.inserting_before(y):
        top = g.call_method("amax", (x,), {"dim": 1, "keepdim": True})
        result = g.call_function(operator.sub, (x, top))
        if shape != xs:
            view = g.call_method("expand", (result, *shape))
            result = g.call_method("clone", (view,))
    y.replace_all_uses_with(result)
    for old in (y, m, t):
        if log:
            print("erase?", old.name, [n.name for n in old.users])
        if not old.users:
            g.erase_node(old)
    g.lint()
    new.recompile()
    return new


def fits(t, shape, domain):
    if (type(t) is not torch.Tensor or t.device.type != "cpu" or t.dtype != torch.float32
            or t.is_nested or t.layout != torch.strided or t.requires_grad
            or t.shape != shape or t.has_names()):
        return False
    # A deliberately expensive guard on plain, unnamed input tensors.
    return bool(((t == t.trunc()) & (t >= domain.lo) & (t <= domain.hi)).all())


def prepare(fn, xs, cs, scores, offsets, log=False):
    """Require a pure, FX-traceable lab function and normal FP32 operation.

    Tracing runs here, before any input guard. A trace error propagates and
    run() cannot undo Python effects that occurred while capturing the graph.
    """
    fast = rewrite(symbolic_trace(fn), xs, cs, scores, offsets, log)

    def run(x, c):
        if fast is not None and fits(x, xs, scores) and fits(c, cs, offsets):
            return "rewritten", fast(x, c)
        return "original", fn(x, c)

    if log:
        print(fast.code.strip() if fast is not None else "no candidate")
    return run


if __name__ == "__main__":
    print(torch.__version__, "CPU")
    x = torch.tensor([[0., 1.]])
    c = torch.tensor([[2.], [-3.]])
    for fn in (single, pair, peak):
        print("\n", fn.__name__)
        run = prepare(fn, (1, 2), (2, 1), Interval(0, 1), Interval(-3, 2), log=True)
        path, out = run(x, c)
        assert path == "rewritten"
        torch.testing.assert_close(out, fn(x, c), atol=0, rtol=0)
        parts = (out,) if fn is single else out
        print(path, [a.tolist() for a in parts])
        parts[0][0, 0] = 9
        assert parts[0][1, 0] == -1
        if fn is not single:
            assert torch.equal(out[1], fn(x, c)[1])
        print("after write", [a.tolist() for a in parts])
        path, out = run(x, torch.full_like(c, B))
        print("offset B", path, (out if fn is single else out[0]).tolist())
        assert path == "original"
