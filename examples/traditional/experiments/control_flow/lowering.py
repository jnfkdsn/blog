"""Compare ordinary control-flow graphs against the bound input trees."""
import json
import sys

from toycc.frontend import tree
from toycc.ir import paths
from toycc.ir.lower import lower
from experiments.control_flow.inputs import CHOOSE, GUARDED, SCAN


def show():
    for name, source in [("choose", CHOOSE), ("guarded", GUARDED), ("scan", SCAN)]:
        print(name)
        code = tree.bind(source)
        graph = lower(code)
        for label, insts in graph.items():
            print(label + ":")
            for inst in insts:
                print("  ", *inst)
        for c, x in [(False, 10), (True, 0), (True, 10), (True, 2**31 - 1)]:
            v, log, path = paths.run(graph, v0=c, v1=x)
            assert (v, log) == tree.run(code, c, x)
            print(c, x, "->".join(path), v, log)
    try:
        lower(tree.bind([(2, "if", "c", [(2, "return", 7)])]))
    except ValueError as error:
        print(error)
    else:
        raise AssertionError("partial return accepted")


if __name__ == "__main__":
    if sys.argv[1:] == ["--frames"]:
        trace = []
        lower(tree.bind(CHOOSE), trace)
        print(json.dumps(trace, indent=2))
    else:
        show()
