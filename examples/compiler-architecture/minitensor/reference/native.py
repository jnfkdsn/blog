"""Differential check for pure static CPU calls. Keep host and oracle separate."""
from .scalar import compare, interpret


def check_writes(model, graph, args, expected=None):
    """Return the second set of buffers, e.g. for a subsequent alias test."""
    if expected is None:
        expected = interpret(graph, args)
    inputs = model.bind(args)
    before = [bytes(x.data) for x in inputs]
    # The ordinary host leaves 0xff bytes (a NaN) in an unwritten cell.
    # A missing store can agree with either finite seed, but not with both.
    for seed in (-12., 19.):
        outputs = model.invoke(inputs, prefill=seed)
        if before != [bytes(x.data) for x in inputs]:
            raise AssertionError("native call changed a read-only input")
        compare(graph, [v.read() for v in outputs], expected)
    return outputs
