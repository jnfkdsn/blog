"""Read the observations, or rebuild the structured tensor experiment."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUN, RESULTS = HERE / "runs", HERE / "results"
TOOL = RUN / "tensor-opt"
OPT = "mlir-opt"
BUFFERIZE = ("--one-shot-bufferize=bufferize-function-boundaries "
             "function-boundary-type-conversion=identity-layout-map")


def run(*cmd, text=None, error=None, messages=False):
    proc = subprocess.run(cmd, cwd=HERE, input=text, text=True, capture_output=True)
    if error is not None:
        if proc.returncode <= 0 or error not in proc.stderr:
            raise RuntimeError(proc.stderr or "expected rejection")
        return next(line.split("error: ")[1] for line in proc.stderr.splitlines()
                    if "error: " in line)
    if proc.returncode:
        raise RuntimeError(proc.stderr or str(cmd))
    return proc.stderr if messages else proc.stdout


def input_text(name):
    return (HERE / "inputs" / (name + ".mlir")).read_text()


def native_code(name, module):
    # A test consumer. The structured module above this point is the reusable input.
    loops = run(OPT, BUFFERIZE,
                "--cse", "--canonicalize", "--buffer-deallocation-pipeline",
                "--convert-bufferization-to-memref", "--convert-linalg-to-loops",
                "--expand-strided-metadata", "--lower-affine", "--verify-each", text=module)
    (RUN / (name + "-loops.mlir")).write_text(loops)
    dialect = run(OPT, "--convert-scf-to-cf", "--convert-to-llvm",
                  "--reconcile-unrealized-casts", "--verify-each", text=loops)
    ir = run(BIN / "mlir-translate", "--mlir-to-llvmir", text=dialect)
    (RUN / (name + ".ll")).write_text(ir)
    obj = RUN / (name + ".o")
    run(BIN / "llc", "-O0", "-filetype=obj", "-relocation-model=pic", "-o", obj, text=ir)
    lib = str(BIN.parent / "lib")
    run("cc", "-shared", "-Wl,-z,defs", "-Wl,-Bsymbolic-functions", "-o",
        RUN / (name + ".so"), obj, "-L" + lib, "-Wl,-rpath," + lib, "-lmlir_c_runner_utils")
    return loops


def attach(module, *fragments):
    # Append standalone functions inside the single module printed by mlir-opt.
    start, end, trailer = module.rpartition("}")
    assert end and not trailer.strip()
    return start + "\n".join(fragments) + "\n}\n"


def empty_rows(out):
    # Inspect the same pair of functions by three independent paths.
    source = input_text("empty-rows")

    def transform(library):
        return run(OPT, "--transform-preload-library=transform-library-paths=" + library,
                   "--transform-interpreter", "--verify-each", text=source)

    canonical = run(OPT, "--canonicalize", "--verify-each", text=source)
    resolved = run(OPT, "--resolve-ranked-shaped-type-result-dims", "--verify-each",
                   text=source)
    folded = transform("inputs/concat.mlir")
    empty = RUN / "empty-patterns.mlir"
    empty.write_text(input_text("concat").replace(
        "      transform.apply_patterns.tensor.decompose_concat\n", ""))
    assert "decompose_concat" not in empty.read_text()
    assert transform(str(empty)) == folded
    # These expectations document a discrepancy in 20.1.8, not desired semantics.
    for key, module, concrete, explicit in [
            ("resolved", resolved, 7, True), ("canonical", canonical, 7, False),
            ("folded", folded, 4, False)]:
        fixed, dynamic = module.split("func.func @rows(")
        assert f"return %c{concrete} : index" in fixed
        if explicit:
            assert "return %arg1 : index" in dynamic
        else:
            assert "tensor.dim %arg0," in dynamic and "return %dim : index" in dynamic
        out[f"rows-{key}.mlir"] = module


def iterator_check(maps, out):
    # Isolate one operation and change only the declaration of the first axis.
    source = maps[:maps.index("func.func @stamp")] + maps[
        maps.index("func.func @sum"):maps.index("func.func @dot")]
    wrong = source.replace('"reduction"', '"parallel"')
    assert source.count('"reduction"') == 1
    serial, parallel, notes = [], [], []
    for name, program in [("sum", source), ("misdeclared", wrong)]:
        (RUN / (name + ".mlir")).write_text(program)
        notes.append(run(TOOL, "--inspect-structured", text=program, messages=True))
        # Neither variant is executed. In particular the second parallel loop races.
        serial.append(run(OPT, BUFFERIZE, "--convert-linalg-to-loops",
                          "--verify-each", text=program))
        parallel.append(run(OPT, BUFFERIZE, "--convert-linalg-to-parallel-loops",
                            "--verify-each", text=program))
    assert notes[0].replace("iterators reduction", "iterators parallel") == notes[1]
    assert serial[0] == serial[1] and serial[0].count("scf.for ") == 2
    assert parallel[0].count("scf.for ") == 1 and "scf.parallel (%arg3)" in parallel[0]
    assert "scf.for " not in parallel[1] and "scf.parallel (%arg2, %arg3)" in parallel[1]
    assert all("%arg1[%arg3]" in code for code in parallel)
    out["iterators.txt"] = "original\n" + notes[0] + "\nmisdeclared (IR only)\n" + notes[1]
    out["sum-serial.mlir"], out["sum-parallel.mlir"] = serial[0], parallel[0]
    out["sum-misdeclared.mlir"] = "// IR only. Conflicting writes. Do not execute.\n" + parallel[1]


def delivery(loops):
    lines = ["Excerpts from main-loops.mlir in program order. Unrelated operations omitted."]
    for name, count in [("last", 1), ("both", 2)]:
        for fn in (name, "read_" + name):
            body = loops.split("func.func @" + fn + "(")[1].split("\n  }")[0]
            assert body.count("memref.copy") == count
            if fn != name:
                assert body.index("call @" + name + "(") < body.index("memref.copy")
            lines.append("\n@" + fn)
            ops = ("memref.copy", "memref.store", "return %") if fn == name else (
                "call @" + name + "(", "memref.copy")
            lines.extend(line.strip() for line in body.splitlines()
                         if any(part in line for part in ops))
    return "\n".join(lines)


def generate():
    import native
    out = {}

    values = run(OPT, "inputs/values.mlir",
                 "--transform-preload-library=transform-library-paths=inputs/concat.mlir",
                 "--transform-interpreter")
    assert "tensor.concat" not in values and values.count("tensor.insert_slice") == 3
    folded = values.split("func.func @restore(")[1]
    assert "return %arg0" in folded and "tensor.expand_shape" not in folded
    out["values.mlir"] = values
    # Bypass the folding that occurs during the concat transformation.
    source = input_text("values")
    direct = run(OPT, BUFFERIZE,
                 text=source[source.index("func.func @restore("):])
    assert all(op in direct for op in ("memref.collapse_shape", "arith.divsi",
                                       "memref.expand_shape"))
    out["direct.mlir"] = direct
    empty_rows(out)
    out["restore.mlir"] = run(OPT, "inputs/two-dynamic.mlir", "--verify-each")
    native_code("values", attach(values, input_text("observe")))
    out["elements.txt"] = "\n".join(native.values())

    maps = input_text("maps")
    iterator_check(maps, out)
    facts = run(TOOL, "--inspect-structured", text=maps, messages=True)
    assert "bounds 2 3 2" in facts and facts.count("contraction=1") == 1
    out["maps.txt"] = facts
    # The column length of the input is known even with a dynamic destination.
    stamp = maps.split("func.func @transpose")[0]
    dynamic = stamp.replace("2x3xi32", "2x?xi32")
    inferred = run(TOOL, "--inspect-structured", text=dynamic, messages=True)
    assert "bounds 2 3" in inferred
    mismatch = run(OPT, text=stamp.replace("2x3xi32", "2x4xi32"),
                   error="to be 3, but found 4")
    out["width.txt"] = inferred + mismatch

    # A counterexample to relying on the verifier alone. Inspect IR only.
    zero = stamp.replace("2x3xi32", "2x0xi32")
    inferred = run(TOOL, "--inspect-structured", text=zero, messages=True)
    assert "bounds 2 3" in inferred
    loops = run(OPT, BUFFERIZE,
                "--convert-linalg-to-loops", "--canonicalize", text=zero)
    assert "memref.store" in loops and "memref<2x0xi32>" in loops
    out["zero-width.txt"] = inferred + loops

    generic = run(OPT, "--linalg-generalize-named-ops", text=maps)
    out["generic.mlir"] = generic
    assert generic.count("arith.muli") == 1
    named = run(OPT, "--linalg-specialize-generic-ops", text=generic)
    assert "linalg.matmul" in named and "linalg.broadcast" in named
    out["special.mlir"] = named
    changed = generic.replace("arith.muli", "arith.addi")
    alt = run(OPT, "--linalg-specialize-generic-ops", text=changed)
    assert "linalg.matmul" not in alt and "arith.addi" in alt
    out["changed.mlir"] = alt
    out["changed.txt"] = run(TOOL, "--inspect-structured", text=changed, messages=True)
    assert "contraction=1" not in out["changed.txt"]
    # Recognition as a contraction and recovery of a name are two decisions.
    products = input_text("products")
    tags = run(TOOL, "--inspect-structured", text=products, messages=True)
    assert tags.count("contraction=1") == tags.count("bounds 2 3 4") == 4
    chosen = run(OPT, "--linalg-specialize-generic-ops", text=products)
    for fn, op in [("a_b", "matmul"), ("at_b", "matmul_transpose_a"),
                   ("a_bt", "matmul_transpose_b"), ("at_bt", "generic")]:
        body = chosen.split("func.func @" + fn + "(")[1].split("\n  }")[0]
        assert f"= linalg.{op} " in body
    out["products.txt"], out["products.mlir"] = tags, chosen

    out["conv.txt"] = run(TOOL, "--inspect-structured", text=input_text("conv"), messages=True)
    assert "bounds 1 988 64 3 32" in out["conv.txt"]
    tiled = run(OPT, "inputs/conv.mlir",
                "--transform-preload-library=transform-library-paths=inputs/tile-conv.mlir",
                "--transform-interpreter", "--canonicalize", "--cse")
    assert tiled.count("scf.for") == 4 and "linalg.conv_1d_nwc_wcf" in tiled
    out["tiled-conv.mlir"] = tiled
    # Preserve the output width. 2 * (988 - 1) + 3 = 1977.
    stride = input_text("conv").replace("x990x", "x1977x").replace(
        "strides = dense<1>", "strides = dense<2>")
    (RUN / "stride.mlir").write_text(stride)
    stepped = run(OPT, "--transform-preload-library=transform-library-paths=inputs/tile-conv.mlir",
                  "--transform-interpreter", "--canonicalize", "--cse", "--verify-each",
                  text=stride)
    assert all(part in stepped for part in ("d0 * 2 + d1", "d0 * 2 - 1",
                                           "[1, %6, 8] [1, 1, 1]", "strides = dense<2>"))
    out["tiled-stride.mlir"] = stepped

    errors = [run(OPT, "inputs/missing-axis.mlir", error="shape-to-loops"),
              run(TOOL, "inputs/bad-width.mlir", error="N mismatch: 4 vs 5")]
    # Re-enter through a narrow import of torch.mm. Hold the example fixed
    # across a generic form and a subsequent attempt to recover named ops.
    mm = run(OPT, "inputs/mm.mlir")
    body = run(OPT, "--linalg-generalize-named-ops", text=mm)
    again = run(OPT, "--linalg-specialize-generic-ops", text=body)
    assert "linalg.matmul" not in body and "linalg.matmul" in again
    out["mm-generic.mlir"], out["mm-again.mlir"] = body, again
    rows = []
    for label, code in [("mm", mm), ("generic", body), ("again", again)]:
        native_code(label, attach(code, input_text("mm-at")))
        rows.append(f"{label} {native.mm(label)}")
    out["mm.txt"] = "\n".join(rows)

    # Verify that a fully static input needs no assertions.
    source = input_text("contract")
    fixed = input_text("bad-width").replace("5xi32", "4xi32").replace("2x?x", "2x4x")
    assert "cf.assert" not in run(TOOL, "--split-bias", text=fixed)
    main = run(TOOL, "--split-bias", "--verify-each", text=source)
    assert main.count("cf.assert") == 8 and "lesson.matmul_bias" not in main
    out["structured.mlir"] = main
    out["structured.txt"] = run(TOOL, "--inspect-structured", text=main, messages=True)

    caller = input_text("caller")
    # Same two-output wrapper, now observing the two placements of bias.
    pair = caller[caller.index("func.func @read_both"):caller.index("func.func @read_last")]
    orders = pair.replace("read_both", "read_orders").replace("@both(", "@orders(")
    loops = native_code("main", attach(main, caller, input_text("placement"), orders))
    for name in ("both", "last"):
        body = loops.split("func.func @" + name + "(")[1].split("\n  }")[0]
        assert body.count("cf.assert") == 4
        assert all(body.rindex("cf.assert") < body.index(op)
                   for op in ("memref.load", "memref.copy", "memref.store"))
    out["delivery.txt"] = delivery(loops)
    out["calls.txt"] = "\n".join(native.valid())
    out["rejections.txt"] = "\n".join(errors + native.invalid())
    return {k: v.rstrip() + "\n" for k, v in out.items()}


def read():
    # Small independent pencil-and-paper check of the recorded cell.
    cells = (RESULTS / "calls.txt").read_text()
    for k in range(3):
        c = 8 + sum(a * b for a, b in list(zip([3, 4], [2, 1]))[:k])
        line = next(x for x in cells.splitlines() if x.startswith(f"K={k} "))
        assert list(map(int, line.split()[1:])) == [c, c + 10, c + 10, c + 10*k]
    print((RESULTS / "elements.txt").read_text() + cells, end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--compare", action="store_true")
    args = ap.parse_args()
    if not __debug__:
        ap.error("Run without -O; the lab checks use assertions.")
    if args.build:
        if "LLVM" not in os.environ:
            ap.error("Set LLVM to the LLVM/MLIR 20.1.8 build directory")
        root = Path(os.environ["LLVM"]).resolve()
        BIN = root / "bin"
        OPT = BIN / "mlir-opt"
        subprocess.run(["cmake", "-S", HERE, "-B", RUN, "-G", "Ninja",
                        "-DMLIR_DIR=" + str(root / "lib/cmake/mlir"),
                        "-DCMAKE_BUILD_TYPE=Release"], check=True)
        subprocess.run(["cmake", "--build", RUN, "--target", "tensor-opt", "-j2"], check=True)
        obs = RUN / "observed"
        obs.mkdir(exist_ok=True)
        # Some LLVM 20 custom printers leave spaces at the end of a line.
        records = {name: "\n".join(line.rstrip(" \t") for line in text.split("\n"))
                   if name.endswith(".mlir") else text
                   for name, text in generate().items()}
        for name, text in records.items():
            (obs / name).write_text(text)
        print(records["calls.txt"], end="")
        if args.compare:
            for name, text in records.items():
                if text != (RESULTS / name).read_text():
                    sys.exit(f"{name} differs; inspect {obs}")
            print(len(records), "records match")
    elif args.compare:
        ap.error("--compare needs --build")
    else:
        read()
