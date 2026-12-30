"""One source, two schedules and a residual block. Native builds are optional."""
import argparse
import json
import math
from pathlib import Path
from random import Random


import mt
from reference.scalar import compare, f32, interpret
from targets.partition import Unsupported


def rms(x, gamma):
    ms = mt.reduce_sum(x*x, axis=1, keepdims=True) / x.shape[1]
    scale = mt.rsqrt(ms + 1e-5)
    return (x * scale) * gamma, scale


@mt.function
def norm(x, gamma):
    return rms(x, gamma)[0]


@mt.function
def both(x, gamma):
    return rms(x, gamma)


@mt.function
def block(x, gamma, w, b, v, d):
    y, scale = rms(x, gamma)
    h = mt.relu(mt.bias_add(y @ w, b))
    return mt.bias_add(h @ v, d) + x, scale


def trace(fn, *shapes):
    return mt.trace(fn, [mt.TensorSpec(s) for s in shapes])


def scratch(folder):
    graph = json.loads((folder/"graph.json").read_text())
    shapes = [s["shape"] for s in graph["steps"]]
    regions = []
    if (folder/"schedule.json").exists():
        plan = json.loads((folder/"schedule.json").read_text())
        shapes, regions = plan["scratch"], plan["regions"]
    return sum(map(math.prod, shapes)), [r for r in regions if "row_rsqrt" in r]


def native(src, cases, path, tool, fused):
    graph = src.program.graph
    for policy in ("off", "auto"):
        dest = path/policy
        compiled = mt.compile(src, output=dest, tool=tool, opt=policy)
        cells, found = scratch(dest)
        assert bool(found) == (fused and policy == "auto")
        for args in cases:
            expected = interpret(graph, args)
            inputs = compiled.library.bind(args)
            before = [bytes(x.data) for x in inputs]
            outputs = compiled.library.invoke(inputs)
            compare(graph, [out.read() for out in outputs], expected)
            assert before == [bytes(x.data) for x in inputs]
        print(path.name, policy, "cases", len(cases), "scratch_f32", cells,
              "scale", ("returned" if found[0]["emit_rows"] else "private") if found else "-")


def run_all(dest, tool):
    # A two-step result can differ from rounding the final reciprocal once.
    value = next(n for n in range(1,100) if f32(1/f32(math.sqrt(n))) != f32(1/math.sqrt(n)))
    print("rsqrt", value, "two steps", f32(1/f32(math.sqrt(value))),
          "one final rounding", f32(1/math.sqrt(value)))
    x = [[0.,-0.,0.,0.,0.], [1.,-3.,2.,4.,-5.]]
    g = [1.,-2.,.5,3.,-1.]
    src = trace(both, (2,5), (5,))
    y, scale = src.reference(x,g)
    print("Y", y, "scale", scale)
    assert scale[0][0] > 300 and y[1][1] > 0 and y[1][4] > 0
    if not dest:
        return
    dest.mkdir(parents=True)
    rng = Random(73)
    def data(m,n):
        return [[rng.uniform(-4,4) for _ in range(n)] for _ in range(m)]
    cases = [(x,g), ([[1e30,-2,3,4,5],[-0.,1e-20,1e-30,2,1]],g)]
    cases += [(data(2,5),data(1,5)[0]) for _ in range(24)]
    for name, fn in [("norm",norm),("both",both)]:
        native(trace(fn,(2,5),(5,)), cases, dest/name, tool, True)
    # N=1 needs no expansion for scale, so this matcher deliberately declines.
    native(trace(both,(2,1),(1,)), [([[0.],[-3.]],[2.])], dest/"one", tool, False)
    for m in (1, 4):
        weights = data(5,7), data(1,7)[0], data(7,5), data(1,5)[0]
        base = data(m,5)
        args = (base,g,*weights)
        changed = (base,g,data(5,7),*weights[1:])
        source = trace(block,(m,5),(5,),(5,7),(7,),(7,5),(5,))
        assert source.reference(*args)[0] != source.reference(*changed)[0]
        native(source, [args,changed,args], dest/f"block{m}",tool,True)
    fallback = mt.compile(src,output=dest/"fallback",tool=tool,target="auto")
    compare(src.program.graph, fallback(x,g), (y,scale))
    print("target auto", json.loads((dest/"fallback/decision.json").read_text()))
    try:
        mt.compile(src,output=dest/"gpu",tool=tool,target="cuda")
    except Unsupported as why:
        assert not (dest/"gpu").exists()
        print("target cuda refused", why)
    else:
        raise AssertionError("unimplemented CUDA region accepted")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--tool", type=Path, default=Path("runs/build/mt-opt"))
    cli.add_argument("--build", type=Path, help="also compile into this new directory")
    args = cli.parse_args()
    if not __debug__:
        cli.error("run without -O")
    run_all(args.build,args.tool)
