"""Small harness for a reader-defined reference and observation on trusted libraries."""
import copy
from runtime.host import Model


def check(library, cases, reference, observe):
    """cases supply lists of inputs. observe(actual_list, expected) must raise on failure."""
    model = Model(library)
    prior = []
    calls = 0
    for values in cases:
        calls += 1
        expected = reference(*copy.deepcopy(values))
        inputs = model.bind(values)
        before = [bytes(b.data) for b in inputs]
        outputs = model.invoke(inputs, prefill=-12. if calls % 2 else 19.)
        observe([b.read() for b in outputs], expected)
        for buf, saved in prior:
            if bytes(buf.data) != saved:
                raise AssertionError("previous output changed")
        for out in outputs:
            others = [v for v in outputs if v is not out]
            saved = [bytes(v.data) for v in others]
            out.data[0] = 1. if out.data[0] != 1. else -1.
            if [bytes(v.data) for v in others] != saved:
                raise AssertionError("outputs not independent")
        if [bytes(b.data) for b in inputs] != before:
            raise AssertionError("input changed")
        prior.extend((v, bytes(v.data)) for v in outputs)
    if calls < 2:
        raise ValueError("supply at least two calls")
    return calls
