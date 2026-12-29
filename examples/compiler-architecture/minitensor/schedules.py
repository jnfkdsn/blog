"""Replay or rebuild the scheduling study. No MLIR installation needed for replay."""
import argparse
import ctypes as C
import json
from math import prod
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory

import mt
from mtc import compile_file, ROOT
from reference.scalar import compare, interpret
from runtime.host import Model
from tensors import cases

RECORD = ROOT / "results/schedules"


@mt.function
def layer(x, w, b):
    return mt.relu(mt.bias_add(x @ w, b))


def example(m, n):
    def matrix(rows, cols):
        return [[(5*i + 3*j) % 7 - 2 for j in range(cols)] for i in range(rows)]
    fn = mt.trace(layer, [mt.TensorSpec(s) for s in [(m, 3), (3, n), (n,)]])
    return fn.program.mlir, [matrix(m, 3), matrix(3, n), list(range(n))]


def samples():
    for name in ("one", "pair"):
        yield name, (ROOT / ("inputs/" + name + ".mlir")).read_text(), json.loads(
            (ROOT / "inputs/pair.json").read_text()), ["off", "auto", "pack", "tile"]
    for name, m, n in [("narrow", 5, 3), ("tail", 2, 7)]:
        yield name, *example(m, n), ["off", "auto", "fuse", "pack", "tile"]
    for name in ("center", "branches"):
        file = ROOT / "results" / name / "program.mlir"
        yield name, file.read_text(), cases[name][2], ["off", "fuse", "auto"]
    source = mt.trace(center_only, [mt.TensorSpec((2, 2))])
    yield "center-only", source.program.mlir, cases["center"][2], ["off", "fuse", "auto"]


@mt.function
def center_only(x):
    return x - mt.reduce_sum(x, axis=1, keepdims=True) / x.shape[1]


def instrument(path):
    run(["cc", "-std=c11", "-O2", "-fPIC", "-shared", "-Wl,-z,defs", "-I.",
         ROOT / "runtime/probe.c", "kernel.s", "-lm", "-o", "probe.so"], cwd=path, check=True)
    probe = Model(path / "probe.so")
    lib = probe.lib
    lib.probe_count.restype = lib.probe_bytes.restype = C.c_size_t
    lib.probe_reset.restype = None
    lib.probe_reset()
    return probe


def measure(path, data, graph, scratch):
    # Run the distributed entry first; then relink the same assembly with
    # a counter at the adapter's allocation site. Check both independently.
    model = Model(path / "model.so")
    assert model.graph == graph
    expected = interpret(graph, data)
    result = model.invoke(model.bind(data), prefill=-12.)
    compare(graph, [v.read() for v in result], expected)
    probe = instrument(path)
    lib = probe.lib
    result = probe.invoke(probe.bind(data), prefill=19.)
    compare(graph, [v.read() for v in result], expected)
    count, size = lib.probe_count(), lib.probe_bytes()
    assert count == len(scratch) and size == sum(4 * prod(s) for s in scratch)
    return count, size


def linear(directory, tool):
    """Count the front-end copy and native scratch for the same PyTorch call."""
    import torch
    from demo_frontends import ordinary
    torch.set_num_threads(1)
    for m in (2, 5):
        x = torch.arange(3*m, dtype=torch.float32).reshape(m, 3)
        ep = torch.export.export(ordinary(torch, 3, 2), (x,), strict=True)
        src = mt.from_export(ep, numerics="ordered_f32")
        expected = src.reference(x)
        dest = directory / str(m)
        fn = mt.compile(src, output=dest, tool=tool, opt="auto")
        assert torch.equal(fn(x), expected)
        probe = instrument(dest)
        got = mt.Executable(src, probe)(x)
        prep, = src.adapter.preparations
        assert torch.equal(got, expected) and prep["copied_bytes"] == 24
        plan = json.loads((dest / "schedule.json").read_text())
        mode = plan["regions"][0]["schedule"]
        count, size = probe.lib.probe_count(), probe.lib.probe_bytes()
        assert (mode, count, size) == (("scalar", 1, 16) if m == 2 else ("pack", 2, 64))
        print("M", m, "binding", prep["copied_bytes"], "B", mode, "native", count, size, "B")


def build(directory, tool, save):
    for name, source, data, policies in samples():
        file = directory / (name + ".mlir")
        file.write_text(source)
        if save:
            sub = save / name
            sub.mkdir(parents=True, exist_ok=False)
            (sub / "source.mlir").write_text(source)
            (sub / "inputs.json").write_text(json.dumps(data) + "\n")
        for policy in policies:
            dest = directory / (name + "-" + policy)
            graph = compile_file(file, dest, tool, opt=policy)
            if policy != "off":
                plan = json.loads((dest / "schedule.json").read_text())
                scratch = plan["scratch"]
                dots = [r["schedule"] for r in plan["regions"] if "product" in r]
                choices = [d["choice"] for d in plan["matches"]]
                choices.extend("rows+quotient" if r["emit_rows"] else "rows"
                               for r in plan["regions"] if "row_div" in r)
            else:
                scratch = [s["shape"] for s in graph["steps"]]
                dots, choices = ["baseline"], []
            count, size = measure(dest, data, graph, scratch)
            print(f"{name:8} {policy:5} {count:2} {size:4} B  {','.join(dots) or '-'}",
                  "; ".join(choices) or "-")
            if save and policy == "auto":
                for stage in ("graph.json", "schedule.json", "loops.mlir"):
                    (sub / stage).write_text((dest / stage).read_text().rstrip() + "\n")


def replay():
    for name, _, _, _ in samples():
        sub = RECORD / name
        read = lambda f: json.loads((sub / f).read_text())
        graph = read("graph.json")
        plan = read("schedule.json")
        result = interpret(graph, read("inputs.json"))
        expected = {"one": 16, "pair": 32, "tail": 56, "center": 28, "narrow": 96,
                    "center-only": 20, "branches": 80}
        scratch = plan["scratch"]
        size = sum(4 * prod(s) for s in scratch)
        assert size == expected[name]
        print(name, "static scratch", size, "B, reference", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tool", type=Path)
    parser.add_argument("--linear", action="store_true", help="optional PyTorch 2.7.1 CPU case")
    parser.add_argument("--save", type=Path, help="new directory for automatic schedules")
    args = parser.parse_args()
    if args.linear:
        if not args.tool or args.save:
            parser.error("--linear needs --tool without --save")
        with TemporaryDirectory() as tmp:
            linear(Path(tmp), args.tool)
    elif args.tool:
        if args.save and args.save.exists():
            parser.error("provide an unused destination")
        with TemporaryDirectory() as tmp:
            build(Path(tmp), args.tool, args.save)
    elif args.save:
        parser.error("--save requires --tool")
    else:
        replay()
