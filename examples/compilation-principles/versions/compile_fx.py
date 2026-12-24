"""Read three public functions as FX graphs. Only pure arithmetic and our input ABI."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import torch
from torch.fx import symbolic_trace

from native import Session, View

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "transform"))
from fx_shift import match, single, pair, peak


def reversed_pair(x, b):
    t = x + b
    y = t - t.amax(dim=1, keepdim=True)
    return t, y


def column(x, b):
    t = x + b
    return t - t.amax(dim=0, keepdim=True)


def wrong_edge(x, b):
    t = x + b
    return t - x.amax(dim=1, keepdim=True)


def recognize(graph):
    found = match(graph)
    if found is None:
        return None
    x, b, t, m, y = found
    output = list(graph.nodes)[-1]
    if len(output.args) != 1 or output.kwargs:
        return None
    result = output.args[0]
    if result is y:
        return "y"
    if result == (y, t):
        return "yt"
    if result == (t, y):
        return "ty"
    return None


def lower(graph, session, readable=True, preferred=17, *, recommendation=None):
    signature = recognize(graph)
    if signature is None:
        return None

    def entry(x, b):
        return session.call(x, b, signature, readable, preferred, recommendation=recommendation)

    return entry


def demo():
    # The protocol is a two-dimensional X and a one-dimensional column bias.
    # The C host uses a one-row View to store that vector.
    x = View([2, -1, 3, 0, 0, 0], 2, 3, 0, 3, 1)
    b = View([1, 0, -2], 1, 3, 0, 0, 1)
    with TemporaryDirectory() as tmp:
        session = Session(Path(tmp))
        for f in (single, pair, reversed_pair, column, wrong_edge, peak):
            graph = symbolic_trace(f).graph
            print(f.__name__, recognize(graph))
            if f is reversed_pair:
                print(graph)
            entry = lower(graph, session, preferred=3)
            if f in (column, wrong_edge, peak):
                assert entry is None
                continue
            actual = entry(x, b)
            expected = f(
                torch.tensor(x.data, dtype=torch.float32).reshape(2, 3),
                torch.tensor(b.data, dtype=torch.float32),
            )
            if f is single:
                actual, expected = (actual,), (expected,)
            assert len(actual) == len(expected)
            assert all(list(a) == ref.flatten().tolist() for a, ref in zip(actual, expected))
            print(*session.trace[-1], [list(a)[:3] for a in actual])


if __name__ == "__main__":
    demo()
