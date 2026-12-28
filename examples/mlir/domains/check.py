"""Read saved records with Python, or build fresh evidence with LLVM 20.1.8."""
import argparse
import ctypes
import math
import os
from pathlib import Path
import re
import subprocess

import native

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
SAVED = ROOT / "results"
BIN = Path(os.environ.get("LLVM", ".")).resolve() / "bin"
TOSA = "--pass-pipeline=builtin.module(func.func(tosa-to-linalg))"
SCALE = "--pass-pipeline=builtin.module(func.func(tosa-to-arith{include-apply-rescale}))"


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def run(*args, data=None, error=None):
    p = subprocess.run(args, input=data, cwd=ROOT, capture_output=True, text=True)
    if error:
        require(p.returncode > 0 and error in p.stderr, (args, p.stderr))
        return next(s.strip() for s in p.stderr.splitlines() if error in s)
    if p.returncode:
        raise RuntimeError(f"{args}\n{p.stderr}")
    return p.stdout


def opt(source, *flags, error=None):
    text = run(BIN / "mlir-opt", *flags, data=source, error=error)
    return text if error else text.rstrip() + "\n"


def library(name, text):
    low = opt(text, "--inline", "--one-shot-bufferize=bufferize-function-boundaries",
              "--buffer-deallocation-pipeline", "--convert-bufferization-to-memref",
              "--convert-linalg-to-loops", "--expand-strided-metadata", "--lower-affine",
              "--canonicalize", "--cse", "--convert-scf-to-cf", "--convert-to-llvm",
              "--reconcile-unrealized-casts")
    ll = run(BIN / "mlir-translate", "--mlir-to-llvmir", data=low)
    (RUN / (name + ".ll")).write_text(ll)
    obj, so = RUN / (name + ".o"), RUN / (name + ".so")
    run(BIN / "llc", "-filetype=obj", "-relocation-model=pic", "-o", obj, data=ll)
    run("cc", "-shared", "-o", so, obj)
    return ctypes.CDLL(str(so))


def graph(out):
    source = (ROOT / "broadcast.mlir").read_text()
    log = [opt(source.replace("?x3", "4x3"), error="broadcast-compatible"),
           opt(source, "--tosa-validate", error="is not profile-aligned")]
    log.append(opt(source.replace("1x3xf32", "3xf32"), error="matching ranks"))
    pair = source.split("\n\n")[0]
    unit = pair.replace("2x3xf32", "1x3xf32")
    zero = unit.replace("1x3xf32", "0x3xf32").replace("%b: tensor<0", "%b: tensor<1")
    zero = zero.replace(", tensor<0x3", ", tensor<1x3")
    log.append(opt(zero, error="tosa-conformant tensor"))
    one = opt(unit, TOSA)
    log.append("1x3 plus 1x3: " + one.splitlines()[0])
    require("[#map, #map, #map]" in one, "unit axes")
    opt(source, "--tosa-validate=profile=mi")
    log.append("profile=mi: accepted")
    out["broadcast-linalg.mlir"] = opt(source, TOSA)
    combined = source + (ROOT / "row-call.mlir").read_text()
    lib = library("rows", opt(combined, TOSA))
    log.extend(native.broadcast(lib))
    # This build of mlir-opt has no StableHLO. Only feed it saved text.
    allow = "--allow-unregistered-dialect"
    pretty = (SAVED / "matrix.mlir").read_text()
    generic = (SAVED / "generic.mlir").read_text()
    log.append(opt(pretty, allow, error="not found for custom op"))
    log.append(opt(generic, error="unregistered dialect"))
    for axis in [1, 0]:
        test = generic.replace("array<i64: 1>", f"array<i64: {axis}>")
        after = opt(test, allow, TOSA)
        require('"stablehlo.add"' in after, axis)
        log.append(next(line.strip() for line in after.splitlines()
                        if '"stablehlo.broadcast_in_dim"' in line))
    out["graph.txt"] = "\n".join(log) + "\n"


def quant(out):
    grid = (ROOT / "grid.mlir").read_text()
    out["stripped.mlir"] = opt(grid, "--strip-func-quant-types")
    out["grid-arith.mlir"] = opt(out["stripped.mlir"], "--lower-quant-ops", "--canonicalize")
    ir = (ROOT / "integer.mlir").read_text()
    validator = "--tosa-validate=strict-op-spec-alignment=true profile=bi"
    opt(ir, validator)
    # A negative control for the scope of this version's validation pass.
    opt((ROOT / "outside.mlir").read_text(), validator)
    out["scale.mlir"] = opt(ir, TOSA)
    out["integer-arith.mlir"] = opt(out["scale.mlir"], SCALE)
    lines = ["20.1.8 tosa-validate (bi, strict): integer.mlir accepted, outside.mlir also accepted"]
    lines.extend(native.casts(library("grid", out["grid-arith.mlir"])))
    lines.extend(native.integer(library("integer", out["integer-arith.mlir"])))
    out["codes.txt"] = "\n".join(lines) + "\n"


def sparse(out):
    a = (ROOT / "matvec.mlir").read_text()
    col = a.replace("(i : dense, j : compressed)", "(j : dense, i : compressed)")
    col = col.replace("#csr", "#csc")
    raw = opt(a, "--sparsification")
    require("linalg.generic" in raw and "scf.for" not in raw, "unexpected direct sparsification")
    bad = a.replace(" : compressed) }>", " : compressed), implicitVal = 2.0 : f32 }>")
    diagnostic = opt(bad, error="implicit value must be zero")
    out["encoding.txt"] = "sparsification only: linalg.generic retained\n" + diagnostic + "\n"
    out["columns.mlir"] = opt(col, "--sparse-reinterpret-map")
    inf = a.replace("5.0, 7.0, 11.0", "5.0, 0x7F800000, 11.0")
    dense = "\n".join(line for line in inf.splitlines()
                      if not any(s in line for s in ("#csr =", "sparse_tensor.",
                                                     "dealloc_tensor")))
    dense = dense.replace(", #csr", "").replace("@matvec(%s,", "@matvec(%a,") + "\n"
    for name, text in [("csr", a), ("csc", col), ("merge", (ROOT / "merge.mlir").read_text()),
                       ("nested", (ROOT / "nested.mlir").read_text()), ("sparse-inf", inf), ("dense-inf", dense)]:
        (RUN / (name + ".mlir")).write_text(text)
        if name in ("csr", "csc", "merge", "nested"):
            out[name + "-loops.mlir"] = opt(text, "--sparse-reinterpret-map", "--sparsification")
        lines = []
        for mode in ("true", "false"):
            low = opt(text, "--sparsifier=enable-runtime-library=" + mode)
            (RUN / f"{name}-{mode}.mlir").write_text(low)
            runtime = "_mlir_ciface_newSparseTensor" in low
            require(runtime == (mode == "true" and name != "dense-inf"), (name, mode))
            utils = BIN.parent / "lib" / "libmlir_c_runner_utils.so"
            stdout = run(BIN / "mlir-runner", "-e", "main", "-entry-point-result=void",
                         f"-shared-libs={utils}", data=low)
            lines.append(f"enable-runtime-library={mode} newSparseTensor={runtime}")
            lines.append(stdout.strip())
        out[name + ".txt"] = "\n".join(lines) + "\n"


def records(directory):
    def read(file):
        return (directory / file).read_text()

    def contains(file, *needles):
        source = read(file)
        for s in needles:
            require(s in source, (file, s))

    contains("broadcast-linalg.mlir", "-> (0, d1)", "-> (d0, 0)", "arith.addf", "scf.if")
    contains("graph.txt", "profile=mi: accepted", "rows=0 rejected", "rows=3 rejected",
             "[11.0, 22.0, 33.0, 14.0, 25.0, 36.0]", "[11.0, 22.0, 33.0, 44.0, 55.0, 66.0]",
             "array<i64: 0>", "not found for custom op", "matching ranks", "0x3xf32")
    contains("stripped.mlir", "quant.qcast", "quant.scast")
    contains("grid-arith.mlir", "arith.fptoui", "-> (d1)", "arith.uitofp")
    contains("scale.mlir", "arith.constant -128 : i32", "arith.constant 127 : i32",
             "arith.constant 16384 : i32", "arith.extsi")
    require(read("scale.mlir").count("tosa.apply_scale") == 2, "two integer scales")
    contains("integer-arith.mlir", "arith.shrsi", "arith.maxsi", "arith.minsi")
    codes = read("codes.txt")
    pairs = re.findall(r"u=(\d+) v=(\d+) n=(-?\d+) result=(\d+)", codes)
    require(len(pairs) == 10, pairs)
    for u, v, n, got in (map(int, p) for p in pairs):
        require(n == u+v-256 and got == native.oracle(u, v), (u, v))
    contains("codes.txt", "encode(0.1875)=128", "65536 pairs")
    contains("encoding.txt", "implicit value must be zero")
    contains("columns.mlir", '["reduction", "parallel"]', "sorted")
    contains("csr-loops.mlir", "iter_args", "sparse_tensor.positions")
    contains("csc-loops.mlir", "sparse_tensor.reinterpret_map", "memref.store")
    contains("merge-loops.mlir", "scf.while", "tensor.insert", "hasInserts")
    for name in ["csr", "csc", "sparse-inf", "dense-inf", "merge", "nested"]:
        lines = read(name + ".txt").splitlines()
        heads = [i for i, s in enumerate(lines) if s.startswith("enable-runtime-library=")]
        require(len(heads) == 2 and heads[0] == 0 and
                lines[1:heads[1]] == lines[heads[1]+1:], name)
        if name == "merge":
            contains("merge.txt", "crd[0] : ( 0, 1, 2, 4, 5 )", "values : ( 2, 5, 0, 10, 7 )",
                     "crd[0] : ( 2, 4 )", "values : ( -9, 24 )")
        elif name == "nested":
            contains("nested.txt", "crd[0] : ( 0, 2, 5 )", "values : ( 6, 0, 21 )")
            require(read("nested-loops.mlir").count("scf.while") == 3, "coiteration")
        elif name == "dense-inf":
            vals = lines[-1].strip("() ").split(",")
            require(len(vals) == 3 and all(math.isnan(float(x)) for x in vals), vals)
        else:
            require(lines[-1] == "( -4, 7, 18 )", name)
            if name == "csc":
                contains("csc.txt", "( 0, 1, 2, 2, 3, 3 )", "( 0, 2, 0 )", "( 2, 4, -1 )")
            else:
                contains(name + ".txt", "( 0, 2, 2, 3 )", "( 0, 3, 1 )", "( 2, -1, 4 )")
    require((SAVED / "matrix.mlir").read_bytes() == (SAVED / "restored.mlir").read_bytes(),
            "inspect StableHLO round trip")
    require("size of operand dimension 0" in (SAVED / "axis-error.txt").read_text(), "axis")
    log = (SAVED / "exchange.txt").read_text()
    for row in ("[14.0, 25.0, 36.0]", "[13.0, 24.0]", "[23.0, 24.0]"):
        require(log.count(row) == 2, row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true")
    parser.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.compare and not args.build:
        parser.error("--compare requires --build")
    if args.build:
        require("20.1.8" in run(BIN / "mlir-opt", "--version"), "set LLVM to a 20.1.8 build")
        RUN.mkdir(exist_ok=True)
        generated = {}
        graph(generated)
        quant(generated)
        sparse(generated)
        for file, data in generated.items():
            (RUN / file).write_text(data)
        records(RUN)
        if args.compare:
            for file in generated:
                require((RUN / file).read_bytes() == (SAVED / file).read_bytes(), file)
        print(f"LLVM native and JIT checks passed ({len(generated)} records)")
    else:
        records(SAVED)
        print("Saved observations and sample calculations agree. No compiler was run.")
