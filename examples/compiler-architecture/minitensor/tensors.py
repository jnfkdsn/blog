"""Three independently replayable programs for the static tensor language."""
import argparse
import json
from pathlib import Path

import mt

ROOT = Path(__file__).resolve().parent


@mt.function
def branches(x, w0, b0, w1, b1):
    h = mt.relu(mt.bias_add(x @ w0, b0))
    p = h @ w1
    q = mt.relu(h + mt.broadcast_in_dim(b1, h.shape, [1]))
    return p, q, p + q


@mt.function
def center(x):
    total = mt.reduce_sum(x, axis=-1, keepdims=True)
    mu = total / x.shape[1]
    return x - mu, mu


@mt.function
def order(x):
    t = mt.transpose(x)
    return t, mt.reshape(t, (6,)), mt.reshape(x, (6,))


cases = {
    "branches": (branches, [(2, 2), (2, 2), (2,), (2, 2), (2,)],
                 json.loads((ROOT / "inputs/fork.json").read_text()),
                 ([[10, 5], [32, 19]], [[3, 0], [7, 5]], [[13, 5], [39, 24]])),
    "center": (center, [(2, 2)], [[[1, 3], [5, 9]]], ([[-1, 1], [-2, 2]], [[2], [7]])),
    "order": (order, [(2, 3)], [[[0, 1, 2], [3, 4, 5]]],
              ([[0, 3], [1, 4], [2, 5]], [0, 3, 1, 4, 2, 5], [0, 1, 2, 3, 4, 5])),
}


def demo(name, directory, tool):
    fn, shapes, args, expected = cases[name]
    source = mt.trace(fn, [mt.TensorSpec(s) for s in shapes])
    graph = source.program.graph
    assert source.reference(*args) == expected
    print(name, [step["op"] for step in graph["steps"]])
    print("  returns", graph["returns"], expected)
    if directory:
        dest = directory / name
        dest.mkdir(parents=True)
        (dest/"input.json").write_text(json.dumps(args) + "\n")
        (dest/"program.mlir").write_text(source.program.mlir)
        (dest/"graph.json").write_text(json.dumps(graph, indent=2) + "\n")
        if tool:
            native = mt.compile(source, output=dest/"cpu", tool=tool)
            result = native(*args)
            assert result == expected
            print("  native", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("case", nargs="?", choices=[*cases, "all"], default="all")
    cli.add_argument("--output", type=Path, help="fresh destination for source files and optional builds")
    cli.add_argument("--tool", type=Path, help="also compile with this mt-opt")
    opts = cli.parse_args()
    if not __debug__ or (opts.tool and not opts.output):
        cli.error("run without -O and supply --output when using --tool")
    for name in (cases if opts.case == "all" else [opts.case]):
        demo(name, opts.output, opts.tool)
