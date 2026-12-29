"""Test the source interpreter, and optionally freshly compiled CPU libraries."""
import argparse
import ctypes as C
import json
from pathlib import Path
from random import Random
from subprocess import run
from tempfile import TemporaryDirectory

from mtc import ROOT, compile_file
from reference.scalar import compare, interpret
from runtime.host import Model, Buffer, descriptors


def read(path):
    return json.loads((ROOT / path).read_text())


def examples():
    for name in ("pair", "fork"):
        graph = read(f"results/{name}/graph.json")
        args = read(f"inputs/{name}.json")
        actual = interpret(graph, args)
        print(name, "returns", graph["returns"], actual)
        want = ([[[3, -16], [7, 2]], [[4, 0], [8, 4]]] if name == "pair" else
                [[[10, 5], [32, 19]], [[3, 0], [7, 5]]])
        compare(graph, actual, want)


def check_result(model, graph, values, prefill):
    bound = model.bind(values)
    saved = [bytes(b.data) for b in bound]
    outputs = model.invoke(bound, prefill=prefill)
    compare(graph, [b.read() for b in outputs], interpret(graph, values))
    for b in outputs:
        old = [bytes(other.data) for other in outputs if other is not b]
        b.data[0] = -91. if b.data[0] != -91. else 42.
        assert [bytes(other.data) for other in outputs if other is not b] == old
    assert [bytes(b.data) for b in bound] == saved
    return outputs


def native(root, tool, name, source, cases, *, prefills=(None,)):
    dest = root / name
    graph = compile_file(source, dest, tool)
    model = Model(dest / "model.so")
    assert graph == model.graph
    if name in ("pair", "fork"):
        assert graph == read(f"results/{name}/graph.json")
    prior = []
    for values in cases:
        for prefill in prefills:
            current = check_result(model, graph, values, prefill)
            for buf, saved in prior:
                assert bytes(buf.data) == saved
            prior.extend((buf, bytes(buf.data)) for buf in current)
    print(name, len(cases) * len(prefills), "calls, returned buffers survive subsequent calls")
    return model


def abi(model):
    src = model.bind(read("inputs/pair.json"))
    dst = [Buffer(shape) for shape in model.outputs]
    old = [bytes(b.data) for b in src + dst]
    for case, code in [("arity", 1), ("device", 2), ("type", 2), ("shape", 3),
                       ("rank", 3), ("stride", 4), ("capacity", 5), ("null", 5),
                       ("misaligned", 5), ("input overlap", 6), ("partial", 6)]:
        ins, outs = descriptors(src), descriptors(dst)
        if case == "device":
            ins[0].device = 2
        if case == "type":
            outs[1].dtype = 0
        if case == "shape":
            ins[-1].size[0] = 1
        if case == "rank":
            outs[1].rank = 1
        if case == "stride":
            ins[0].stride[0] += 1
        if case == "capacity":
            outs[1].bytes -= 1
        if case == "null":
            ins[1].data = None
        if case == "misaligned":
            ins[0].data += 1
        if case == "input overlap":
            outs[0].data = ins[0].data
        if case == "partial":
            arena = (C.c_float * 5)(11, 12, 13, 14, 15)
            snapshot = bytes(arena)
            outs[0].data = C.addressof(arena)
            outs[1].data = outs[0].data + 4
        result = model.run(ins, 2 if case == "arity" else 3, outs, 2)
        assert result == code, (case, result)
        if case == "partial":
            assert bytes(arena) == snapshot
        assert [bytes(b.data) for b in src + dst] == old
    print("11 ABI rejections before publication")


def reject(root, tool):
    source = (ROOT / "inputs/pair.mlir").read_text()
    bad = [
        ((ROOT / "inputs/bad-bias.mlir").read_text(), "one bias per column"),
        (source.replace("3x2xf32", "4x2xf32"), "same K"),
        (source.replace("2x2xf32", "3x2xf32"), "inferred"),
        (source.replace("2x3xf32", "?x3xf32"), "positive static"),
        (source.replace("2x3xf32", "0x3xf32"), "positive static"),
        (source.replace("2x3xf32", "1152921504606846976x3xf32"), "representable"),
        (source.replace("@entry", "@other"), "public @entry"),
        (source.replace('(%z) :', '(%z) {wrong = true} :'), "outside the v1"),
        (source.replace("mt.relu", "mt.unknown"), "mt.unknown"),
        (source + source.replace("@entry", "@two"), "expected one function"),
        ("func.func @entry(%x: tensor<2xi32>) -> tensor<2xi32> { return %x : tensor<2xi32> }",
         "positive static")]
    for text, why in bad:
        file = root / "illegal.mlir"
        file.write_text(text)
        job = run([tool, "lower", file], capture_output=True, text=True)
        assert job.returncode == 1 and why in job.stderr and not job.stdout, job.stderr
    print(len(bad), "invalid programs rejected")


def exercise(root, tool):
    source = ROOT / "practice/request.mlir"
    data = read("practice/request.json")
    native(root, tool, "request", source, [data, [*data[:2], [0., 1.]]])


def integrated(root, tool):
    reject(root, tool)
    data = read("inputs/pair.json")
    e = 2. ** -13
    cases = [data, [*data[:2], [-9, 19]],
             [[[1, -(1+e), 0], [2**24, -(2**24), 0]], [[1, 1], [1-e, 1], [0, 0]], [0, 1]],
             [[[2.**-149, 0, 0], [2.**127, 0, 0]], [[1, 2], [0, 0], [0, 0]], [-0., 0.]]]
    rng = Random(203)
    def mat(r, c):
        return [[rng.uniform(-30, 30) for _ in range(c)] for _ in range(r)]
    cases += [[mat(2, 3), mat(3, 2), mat(1, 2)[0]] for _ in range(20)]
    pair = native(root, tool, "pair", ROOT / "inputs/pair.mlir", cases)
    abi(pair)
    native(root, tool, "one", ROOT / "inputs/one.mlir", cases)
    # Keep the graph topology. Change both the contraction size and the return order.
    reversed_file = root / "reversed.mlir"
    original = (ROOT / "inputs/pair.mlir").read_text()
    reversed_file.write_text(original.replace("2x3xf32", "2x1xf32").replace("3x2xf32", "1x2xf32")
                             .replace("return %c, %y", "return %y, %c"))
    reversed_model = native(root, tool, "reversed", reversed_file,
                            [[[[2], [-3]], [[1, -4]], bias] for bias in ([1, 3], [-2, -2])])
    assert reversed_model.graph["returns"] == [5, 3]
    fork = read("inputs/fork.json")
    native(root, tool, "fork", ROOT / "inputs/fork.mlir", [fork, [*fork[:-1], [-4, 21]]])
    # An unwritten 0xffffffff would pass the NaN comparison. Vary the initial contents.
    native(root, tool, "repeat", ROOT / "inputs/repeat.mlir",
           [[[[-0., float("nan"), -1., float("inf")]], [1, 2, 3, 4]],
            [[[1., 2., -2., -3.]], [5, 6, 7, 8]]], prefills=(-12., 19.))
    identity = root / "identity.mlir"
    identity.write_text("func.func @entry(%x: tensor<1xf32>) -> tensor<1xf32> "
                        "{ return %x : tensor<1xf32> }")
    native(root, tool, "identity", identity, [[[1.]], [[2.]]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool", type=Path, help="mt-opt executable, with LLVM tools in PATH")
    cli.add_argument("--practice", action="store_true", help="also run the independent submission case")
    args = cli.parse_args()
    if not __debug__:
        cli.error("run without -O so that test assertions are active")
    if args.practice and not args.tool:
        cli.error("--practice requires --tool")
    examples()
    if args.tool:
        with TemporaryDirectory() as work:
            integrated(Path(work), args.tool)
            if args.practice:
                exercise(Path(work), args.tool)
