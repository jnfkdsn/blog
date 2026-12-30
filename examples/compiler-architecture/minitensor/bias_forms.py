"""Compile the same column bias in two forms. Run from minitensor/ on Linux x86-64."""
import argparse
import json
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import mt
from mtc import ROOT
from reference.scalar import compare, interpret
from schedules import instrument, layer


@mt.function
def expanded(x, w, b):
    c = x @ w
    return mt.relu(c + mt.broadcast_in_dim(b, c.shape, [1]))


def inputs():
    x, w, b = json.loads((ROOT / "inputs/pair.json").read_text())
    yield x, w, b
    # Visit both sides of the activation threshold, and include cancellation.
    for a, weights in [
        (x, w),
        ([[2**24, -2**24, 0], [2**24, 1, -2**24]], [[1, -1]] * 3),
        ([[.1, -.7, .3], [.8, -.4, .1]], [[.2, .9], [-.5, .3], [.4, -.6]]),
    ]:
        for bias in ([0, 0], [1, -1], [-3, 16], [4, -.25]):
            yield a, weights, bias


def run(root, tool):
    specs = [mt.TensorSpec(s) for s in ((2, 3), (3, 2), (2,))]
    cases = list(inputs())
    reference = mt.trace(layer, specs).program.graph
    expected = [interpret(reference, data) for data in cases]
    print("first Y", expected[0][0])
    baseline = None
    for name, body in (("bias_add", layer), ("expanded", expanded)):
        source = mt.trace(body, specs)
        graph = source.program.graph
        for data, want in zip(cases, expected, strict=True):
            compare(graph, interpret(graph, data), want)
        for policy in ("off", "auto"):
            dest = root / f"{name}-{policy}"
            model = mt.compile(source, output=dest, tool=tool, opt=policy).library
            probe = instrument(dest)
            if policy == "off":
                scratch = [step["shape"] for step in graph["steps"]]
                states = "baseline"
            else:
                plan = json.loads((dest / "schedule.json").read_text())
                scratch = plan["scratch"]
                states = " ".join(f["state"] for f in plan["facts"])

            outputs = []
            for data, want in zip(cases, expected, strict=True):
                probe.lib.probe_reset()
                plain, = model.invoke(model.bind(data), prefill=-12.)
                counted, = probe.invoke(probe.bind(data), prefill=19.)
                compare(graph, [plain.read()], want)
                assert bytes(plain.data) == bytes(counted.data)
                outputs.append(bytes(plain.data))
                count, size = probe.lib.probe_count(), probe.lib.probe_bytes()
                assert count == len(scratch) and size == sum(4 * prod(s) for s in scratch)
            if baseline is None:
                baseline = outputs
            assert outputs == baseline
            print(name, policy, count, "allocations", size, "B per call |", states)
    print(len(cases), "inputs x 4 variants x (model + probe): identical output bytes")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool", type=Path, required=True)
    cli.add_argument("--out", type=Path, help="keep all four builds in a new directory")
    args = cli.parse_args()
    if not __debug__:
        cli.error("run without -O")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        run(args.out, args.tool)
    else:
        with TemporaryDirectory() as tmp:
            run(Path(tmp), args.tool)
