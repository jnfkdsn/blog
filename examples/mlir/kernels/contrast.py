"""Compare pass order, three well-typed changes, and two rounding effects."""
import math

import build
import execute
import reference as ref


def replace_once(text, before, after):
    assert text.count(before) == 1
    return text.replace(before, after)


def altered(name, text):
    build.lower(name, text)
    build.run("cc", "-O2", "-shared", "-fPIC", "-Wl,--wrap=malloc,-z,defs",
              str(build.ROOT / "requests.c"), name + ".o", "-lm", "-o", name + ".so")
    return execute.load(build.RUN / (name + ".so"))


def contrasts(lib):
    examples = dict(ref.examples())
    read = lambda name: (build.ROOT / name).read_text()
    lines = []

    # Each library exports the same name and consumes the same inputs.
    soft = examples["soft"]
    for tag, module, req in [("base", None, [124, 76]),
                             ("late", "destination.mlir", [124, 76]),
                             ("early", "early.mlir", [76])]:
        dll = lib if module is None else altered(tag, (build.RUN / module).read_text())
        (p,), sizes = execute.invoke(dll, "whole", soft)
        assert sizes == req
        want, _ = ref.soft(*soft)
        assert all(abs(x-y) <= 2e-5 for x, y in zip(p, want))
        lines.append(f"{tag} destination: P00={p[0]}, requests={sizes}")

    # The quiet NaN from the decomposition now propagates through every step.
    graph = (build.RUN / "buffers.mlir").read_text()
    bad = altered("propagate", replace_once(graph, "arith.maxnumf", "arith.maximumf"))
    ys = execute.invoke(bad, "whole", examples["soft"])[0][0]
    assert all(map(math.isnan, ys))
    lines.append(f"maximumf instead of maxnumf: {len(ys)} NaNs")

    # Restart the inner loop with the two original seeds on every block.
    before, after = "iter_args(%x = %p, %y = %q)", "iter_args(%x = %l, %y = %h)"
    left, right = read("panel.mlir").split("func.func @columns")
    bad = altered("restart", replace_once(left, before, after) + "func.func @columns" + right)
    for n in (2, 5):
        k, a, b, c = examples["panel"]
        args = ref.matrix_input(n, a[:n]+a[k:k+n], b[:4*n], c)
        entries = [execute.invoke(x, "pair", args)[0][0][0] for x in (lib, bad)]
        assert entries == ([6, 6] if n == 2 else [31, 27])
        lines.append(f"seed restart K={n}, C00 good/bad: {entries}")

    bad = altered("unscaled", replace_once(read("attention.mlir"),
                  "%s = %oldU", "%s = %u"))
    values = [execute.invoke(x, "stream", examples["head"])[0][0][-2:] for x in (lib, bad)]
    assert values == [[2.5, 0.5], [3., 1.5]]
    lines.append(f"skip scaling U, last row good/bad: {values}")

    # Exact softmax is uniform. Derive both f32 operation orders independently.
    n = 1000
    args = ref.head_input([0]*4, [0]*(4*n), [16, 1]*n, [1]*n, [n], 7)
    got = [execute.invoke(lib, name, args)[0][0] for name in ("full", "stream")]
    s = 0.
    for _ in range(n):
        s = ref.f(s + ref.f(1/n))
    assert got == [[16*s, s], [16, 1]]
    lines.append(f"uniform N=1000, full/stream: {got}")
    # Here the loss is in the dot product, before the algorithms diverge.
    args = ref.head_input([32,1,32,0], [32,2**-14,-32,0, 0,0,0,0],
                          [32,0, -32,0], [1,1], [2], 1)
    first = [execute.invoke(lib, name, args)[0][0][0] for name in ("full","table","stream")]
    target = ref.attention(*args)[0][0]
    assert first == [0., 0., 0.] and abs(target - 2**-11) < 1e-11
    lines.append(f"cancelled dot, full/table/stream: {first}, reference={target}")
    return build.stage("contrast.txt", "\n".join(lines))
