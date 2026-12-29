"""Controlled changes to existing MLIR inputs. The solver lives in chapter 26."""
from pathlib import Path
import argparse
import os
import re
import subprocess

HERE = Path(__file__).resolve().parent
SCALAR = HERE.parent / "scalar-compiler"
BUILD = SCALAR / "runs" / "analysis"
OBS = HERE / "runs" / "paths"


def prepare():
    global MLIR
    llvm = Path(os.environ["LLVM"]).resolve()
    MLIR = llvm / "bin" / "mlir-opt"
    OBS.mkdir(exist_ok=True, parents=True)
    subprocess.run(["cmake", "-S", SCALAR, "-B", BUILD, "-G", "Ninja",
                    "-DCMAKE_BUILD_TYPE=Release", "-DCOURSE_WITH_FLOW=ON",
                    "-DMLIR_DIR=" + str(llvm / "lib/cmake/mlir")], check=True)
    subprocess.run(["cmake", "--build", BUILD, "--target", "course-opt", "-j2"], check=True)


def run(source, *args, stock=False):
    cmd = [MLIR if stock else BUILD / "course-opt", "--verify-each", *args]
    p = subprocess.run(cmd, input=source, capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr)
    return p.stdout.strip() + "\n", p.stderr


def region():
    src = (HERE / "region.mlir").read_text()
    tile = "--transform-preload-library=transform-library-paths=" + str(HERE / "tile.mlir")
    tiled, _ = run(src, tile, "--transform-interpreter", "--canonicalize", "--cse", stock=True)
    assert tiled.index("scf.if") < tiled.index("scf.for") < tiled.index("linalg.generic")
    assert "affine.min" in tiled and tiled.count("tensor.extract_slice") == 2
    yield "tiled.mlir", tiled

    for effect in (False, True):
        unused = src.replace("return %y", "return %x")
        if effect:
            unused = unused.replace("// optional effect", "memref.store %hi, %flag[] : memref<i32>")
        dead, _ = run(unused, "--cse", stock=True)
        assert ("memref.store" in dead) == ("scf.if" in dead) == effect
        yield ("effect" if effect else "unused") + ".mlir", dead

    # Add a second result so that reachability is visible even for a tensor input.
    tag = (src.replace(") -> tensor<7xi32> {", ") -> (tensor<7xi32>, i32) {")
           .replace("%y = scf.if %enabled -> tensor<7xi32>", "%y:2 = scf.if %enabled -> (tensor<7xi32>, i32)")
           .replace("scf.yield %z : tensor<7xi32>", "scf.yield %z, %hi : tensor<7xi32>, i32")
           .replace("scf.yield %x : tensor<7xi32>", "scf.yield %x, %lo : tensor<7xi32>, i32")
           .replace("return %y : tensor<7xi32>", "return %y#0, %y#1 : tensor<7xi32>, i32"))
    for test, result in [("dynamic", "#1"), ("false", "%c-4_i32"), ("true", "%c99_i32")]:
        variant = tag if test == "dynamic" else tag.replace(
            "%y:2 = scf.if %enabled", f"%on = arith.constant {test}\n  %y:2 = scf.if %on")
        (OBS / f"tag-{test}.mlir").write_text(variant)
        after, _ = run(variant, "--sccp", stock=True)
        assert result in after.split("return ")[1].split(" :")[0]
        yield test + ".mlir", after


def case(name, high, threshold, path="direct"):
    extra, source, lhs = "", "%x", "%a"
    if path == "before":
        source = "%p"
        extra = "  %p = func.call @unknown(%x) : (i32) -> i32\n"
    ir = f"func.func @{name}(%x: i32) -> i1 {{\n{extra}"
    ir += f"  %a = my.clamp {source} bounds(-4, {high}) : i32\n"
    if path in ("after", "spare"):
        ir += "  %b = func.call @unknown(%a) : (i32) -> i32\n"
        if path == "after":
            lhs = "%b"
    return ir + f"""  %k = arith.constant {threshold} : i32
  %test = arith.cmpi slt, {lhs}, %k : i32
  return %test : i1
}}
"""


def grid():
    src = "func.func private @unknown(i32) -> i32\n"
    for path in ("direct", "before", "spare", "after"):
        for t in (99, 100, 101):
            for u in range(97, 102):
                src += case(f"{path}_{u}_{t}", u, t, path)
    return src


def returned(ir):
    # Inspect the actual return of each i1 function, not just dead constants.
    out = {}
    for name, block in re.findall(r"func.func @(\w+)\(.*?\) -> i1 \{(.*?)\n  \}", ir, re.S):
        value, = re.findall(r"return (%\S+) : i1", block)
        definition, = re.findall(r"^    " + re.escape(value) + r" = (.+)$", block, re.M)
        if definition not in ("arith.constant true", "arith.constant false") and not definition.startswith("arith.cmpi "):
            raise ValueError((name, definition))
        assert definition != "arith.constant false" and name not in out
        out[name] = int(definition == "arith.constant true")
    return out


def decide(src, rule, *flags):
    ir, diag = run(src, "--course-min=" + rule, *flags, "--course-solve", "--course-replace")
    states = {name: proof == "proved" for name, proof in
              re.findall(r"^(\w+) final .* (proved|keep)$", diag, re.M)}
    assert states == returned(ir) and states
    return ir, returned(ir)


def experiment():
    src = grid()
    low, _ = run(src, "--my-expand")
    for name, text in [("source", src), ("early", low)]:
        (OBS / (name + ".mlir")).write_text(text)
    columns = {}
    for name, text in [("high", src), ("early", low)]:
        for rule in ("ignore", "facts"):
            label = name + "-" + rule
            ir, columns[label] = decide(text, rule)
            assert ir.count("call @unknown(") == 45
            (OBS / (label + ".mlir")).write_text(ir)
    _, states = run(src, "--course-solve")
    yield "states.txt", states
    canon, _ = run(low, "--canonicalize", stock=True)
    columns["canon"] = returned(canon)
    stock, _ = run(low, "--int-range-optimizations", stock=True)
    assert stock.count("call @unknown(") == 45
    (OBS / "stock.mlir").write_text(stock)
    columns["stock"] = returned(stock)
    names = list(columns["high-ignore"])
    assert len(names) == 60 and all(set(x) == set(names) for x in columns.values())
    rows = ["case " + " ".join(columns)]
    for name in names:
        rows.append(name + " " + " ".join(str(c[name]) for c in columns.values()))
    yield "decisions.txt", "\n".join(rows) + "\n"

    # Same scalar users as chapter 26. Compare the results of the whole passes.
    inputs = SCALAR / "analysis" / "inputs"
    minimum = (inputs / "minimum.mlir").read_text()
    lines = []
    for rule in ("ignore", "right", "either", "facts", "stock"):
        if rule == "stock":
            code = run(minimum, "--int-range-optimizations", stock=True)[0]
            result = returned(code)
        else:
            code, result = decide(minimum, rule)
        assert len(result) == 6
        lines.append(rule + " " + " ".join(k for k, v in result.items() if v))
        (OBS / ("min-" + rule + ".mlir")).write_text(code)
    yield "meet.txt", "\n".join(line.rstrip() for line in lines) + "\n"

    # Caller context, with inlining performed before our intraprocedural analysis.
    body, _ = run((inputs / "calls.mlir").read_text(), "--my-expand")
    yield "outlined.mlir", body
    embedded, _ = run(body, "--inline", stock=True)
    assert "call @inner" not in embedded and "call @outside" in embedded
    yield "inline.mlir", embedded
    for name, ir, flags in [("local", body, ["--course-intra"]),
                            ("across", body, []), ("embedded", embedded, ["--course-intra"])]:
        _, log = run(ir, *flags, "--course-solve")
        yield name + ".txt", log

    feedback = (inputs / "feedback.mlir").read_text()
    first, log1 = run(feedback, "--course-solve", "--course-replace")
    second, log2 = run(first, "--course-solve", "--course-replace")
    yield "feedback.txt", "first\n" + log1 + "second\n" + log2
    yield "second.mlir", second


def deliver():
    pair = run((HERE / "clip.mlir").read_text(), "--int-range-optimizations", stock=True)[0]
    assert pair.count("constant true") == 1
    yield "pair.mlir", pair
    mutant = pair.replace("constant true", "constant false")
    run(mutant, stock=True)
    yield "pair-mutant.mlir", mutant


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--compare", action="store_true")
    args = p.parse_args()
    prepare()
    for group in (region, experiment, deliver):
        for name, result in group():
            (OBS / name).write_text(result)
            if args.compare and (HERE / "results" / name).read_text() != result:
                raise ValueError("differs: " + name)
            print(name)
