"""Practice 2. Run one learner-supplied transformation on both SSA forms."""
from copy import deepcopy
from pathlib import Path

from toycc.transforms import construct
from toycc import interpreter
from toycc.transforms import optimizer
from toycc.transforms import sealed
from toycc.driver import read_module
from toycc.ir.ssa_ir import run, verify


def check(text, name, cases, transform, *, optimized=True):
    """Transform the named entry in place. Each test case is (argument tuple, host memory)."""
    bodies, functions = read_module(text)
    graphs = {k: f.graph for k, f in functions.items()}
    samples = [(args, cells, interpreter.compare(bodies, graphs, name, args, cells))
               for args, cells in cases]
    if not samples:
        raise ValueError("supply at least one input")
    changes = {}
    for tag, make in (("idf", construct.construct), ("sealed", sealed.construct)):
        original = {k: make(f) for k, f in functions.items()}
        if optimized:
            original, _ = optimizer.optimize(functions, original)
        candidate = deepcopy(original)
        transform(deepcopy(functions[name]), candidate[name])
        verify(functions[name], candidate[name])
        changes[tag] = candidate[name] != original[name]
        for i, (args, cells, expected) in enumerate(samples):
            for stage, program in (("original", original), ("candidate", candidate)):
                actuals, memory = deepcopy((args, cells))
                value, log, path = run(program, name, *actuals)
                observed = (value, log, memory)
                if type(value) is not type(expected[0]) or observed != expected:
                    raise AssertionError((tag, stage, name, i, expected, observed, path))
    return changes


def candidate(fn, ir):
    # Replace this no-op in your own copy. Keep the input language and ABI unchanged.
    pass


if __name__ == "__main__":
    source = (Path(__file__).resolve().parents[2] / "programs/memory.toy").read_text()
    cases = []
    for length in (0, 1):
        cells = [9]
        cases.append(((interpreter.View(cells, 0, length),), cells))
    print("SSA changed", check(source, "decide", cases, candidate))
