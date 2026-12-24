"""Run one call of the proposed implementation. No new timing experiment."""

from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.fx import symbolic_trace

from compile_fx import lower, pair, single
from native import Session, View
from plans import Plan
from read_samples import load, recommend


def inputs(m, n, column=False):
    # Same logical inputs as driver.c, with an optional change of storage order.
    data = [i % 13 - 6 for i in range(m * n)]
    if column:
        data = [data[i * n + j] for j in range(n) for i in range(m)]
    x = View(data, m, n, 0, 1 if column else n, m if column else 1)
    b = View([j % 9 - 4 for j in range(n)], 1, n, 0, 0, 1)
    return x, b


def verify(session, source, inputs, label, expected, **options):
    x, b = inputs
    graph = symbolic_trace(source).graph
    entry = lower(graph, session, **options)
    actual = entry(x, b)
    signature, symbol, event = session.trace[-1]
    assert symbol == expected.name

    # Use the original tensor function and its unmodified return order.
    def tensor(view):
        return torch.tensor(view.data, dtype=torch.float32).as_strided(
            (view.m, view.n), (view.row, view.col), view.offset
        )

    reference = source(tensor(x), tensor(b)[0])
    if source is single:
        actual, reference = (actual,), (reference,)
    for result, target in zip(actual, reference, strict=True):
        assert list(result) == target.flatten().tolist()
    print(label, "| output", signature, "| ran", symbol, event, "| values OK")
    return event


def demo():
    torch.set_num_threads(1)
    profile = load(Path(__file__).with_name("results") / "samples.txt")
    base, special = Plan(False, True), Plan(False, False, 17)
    data = inputs(2048, 17)
    for calls, expected in ((4175, base), (4176, special)):
        plan = recommend(*profile, 2048, 17, calls)
        print("expected calls", calls, "recommend", plan.name)
        assert plan == expected
        with TemporaryDirectory() as directory:
            session = Session(Path(directory))
            session.get(base)  # The generic function is already available in both trials.
            event = verify(session, single, data, "complete", expected, recommendation=plan)
            assert event == ("hit" if plan == base else "built")

    with TemporaryDirectory() as directory:
        session = Session(Path(directory))
        session.get(base)
        verify(
            session, single, data, "width only", Plan(False, True, 17), preferred=special.width
        )
        verify(session, single, inputs(2048, 17, True), "columns", base, recommendation=special)
        verify(session, single, inputs(3, 19), "width changed", base, recommendation=special)
        verify(session, pair, data, "two outputs", Plan(True, True), recommendation=special)
        verify(
            session,
            single,
            data,
            "write only, recommend " + special.name,
            special,
            readable=False,
            recommendation=special,
        )
        verify(
            session,
            single,
            data,
            "write only, recommend " + base.name,
            Plan(False, False),
            readable=False,
            recommendation=base,
        )

        # The source can broadcast this bias. The teaching ABI requires an exact width.
        x = torch.tensor([[2.0, -1.0, 3.0]])
        print("single, length-1 bias", single(x, torch.tensor([1.0])).tolist())
        try:
            session.call(
                View([2, -1, 3], 1, 3, 0, 3, 1),
                View([1], 1, 1, 0, 0, 1),
                "y",
                recommendation=base,
            )
        except ValueError as exc:
            print("teaching ABI rejected:", exc)
        else:
            raise AssertionError("unexpected broadcast in teaching ABI")
        broadcast = View([1], 1, 3, 0, 0, 0)
        verify(
            session,
            single,
            (View([2, -1, 3], 1, 3, 0, 3, 1), broadcast),
            "zero stride",
            base,
            recommendation=Plan(False, False, 3),
        )


if __name__ == "__main__":
    demo()
