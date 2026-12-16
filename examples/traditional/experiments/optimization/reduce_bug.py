"""Chapter 17. Reproduce a DSE defect in an isolated experiment, then shrink its input."""
from contextlib import nullcontext
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from toycc.transforms import construct
from toycc import interpreter
from toycc.transforms import memory_opt
from toycc.transforms import optimizer
from toycc.transforms import scalar
from toycc.ir.ssa_ir import dump, run
from toycc.driver import read_module

SOURCE = (Path(__file__).resolve().parents[2] / "programs/stamp.toy").read_text()


def faulty_total(inst):
    # Wrong assumption: even addr always completes. Only patch DSE's local binding.
    return inst[0] == "addr" or scalar.total(inst)


def observe(module, inputs, cells):
    args, memory = deepcopy((inputs, cells))
    value, calls, _ = run(module, "stamp", *args)
    return value, calls, memory


def replay(text, *, broken, index=1, make=construct.construct):
    bodies, functions = read_module(text)
    graphs = {k: f.graph for k, f in functions.items()}
    cells = [9]
    args = (interpreter.View(cells, 0, 1), index)
    expected = interpreter.compare(bodies, graphs, "stamp", args, cells)
    original = {k: make(f) for k, f in functions.items()}
    if observe(original, args, cells) != expected:
        raise AssertionError("input SSA already disagrees with the tree")
    steps = [(0, "input", original)]
    change = patch.object(memory_opt, "total", faulty_total) if broken else nullcontext()
    with change:
        _, report = optimizer.optimize(functions, original, trace=steps)
    if not report.converged:
        raise AssertionError("budget reached")
    return [(r, phase, module["stamp"], observe(module, args, cells))
            for r, phase, module in steps]


def first_change(steps):
    for i, step in enumerate(steps):
        if step[3] != steps[0][3]:
            return i
    return None


def classify(text):
    """Preserve the symptom, not a line number or a specific optimization round."""
    try:
        read_module(text)
    except ValueError:
        return "invalid"
    steps = replay(text, broken=True)
    k = first_change(steps)
    if k is None:
        return "no difference"
    expected, actual = steps[0][3], steps[k][3]
    if (expected[0] == actual[0] == "bounds" and expected[1] == actual[1]
            and expected[2] == [1] and actual[2] == [9]):
        return "reproduced"
    return "different symptom"


def candidates(text):
    # This file has one statement per line, one function, no nested blocks.
    lines = text.splitlines()
    for i in range(1, len(lines) - 1):
        yield lines[i].strip(), "\n".join(lines[:i] + lines[i+1:]) + "\n"


def reduce(text, log):
    if classify(text) != "reproduced":
        raise ValueError("expected a failing input")
    while True:
        for stmt, shorter in candidates(text):
            status = classify(shorter)
            log.append((stmt, status))
            if status == "reproduced":
                text = shorter
                break  # try again from the beginning, including earlier declarations
        else:
            return text


def demo():
    steps = replay(SOURCE, broken=True)
    k = first_change(steps)
    if k is None:
        raise AssertionError("fault not detected")
    print("tree = cfg = input", steps[0][3])
    for r, step, ir, result in steps[1:k+1]:
        print(r, step, result)
    print("last good")
    dump(steps[k-1][2])
    print("first bad")
    dump(steps[k][2])
    log = []
    reduced = reduce(SOURCE, log)
    for stmt, status in log:
        print("try removing", stmt, "->", status)
    print(reduced, end="")
    for tag, text in (("original", SOURCE), ("reduced", reduced)):
        for i in (0, 1):
            for broken in (True, False):
                trace = replay(text, broken=broken, index=i)
                k = first_change(trace)
                print(tag, "i", i, "broken" if broken else "fixed",
                      "first", trace[k][:2] if k is not None else None,
                      "final", trace[-1][3])


if __name__ == "__main__":
    demo()
