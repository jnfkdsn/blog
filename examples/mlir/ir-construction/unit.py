"""Run the complete unit in the blog checkout. Requires the traditional tree and CFG modules."""
import argparse
import ctypes as ct
from itertools import product
import json
from math import isqrt
from pathlib import Path
import sys

from pair import check as check_pair
from run import BUILD, HERE, OUT, RUN, compile_cpu, main, observe, run, save

# The download provides just the front end, CFG and the hand-built tree fixtures.
sys.path.insert(0, str(HERE.parents[1] / "traditional"))
from experiments.control_flow import inputs
from toycc.frontend import tree
from toycc.ir import lower
from toycc.ir import paths
from toycc.frontend.source import Source, Parser


def encode(node):
    """Serialize binding IDs, types, lines and nested blocks, preserving evaluation order."""
    op, args = node.op, node.args
    row = dict(op=op, ty=node.ty or "", line=node.line, number=0, args=[], yes=[], no=[])
    if op in ("const", "read", "write"):
        row["number"], args = int(args[0]), args[1:]
    elif op in ("if", "while"):
        row["yes"] = list(map(encode, args[1]))
        if len(args) == 3:
            row["no"] = list(map(encode, args[2]))
        args = args[:1]
    elif op not in ("+", "<", ">", "outside", "return", "discard"):
        raise ValueError(f"line {node.line}: unsupported {op}")
    row["args"] = list(map(encode, args))
    return row


def encode_trees(trees):
    return json.dumps({name: list(map(encode, nodes)) for name, nodes in trees.items()})


def cases():
    plus = ("+", "x", 1)
    note = ("outside", "x")
    return {
        "choose": inputs.CHOOSE,
        "shadow": inputs.source((3, "var", "x", plus)),
        "update": inputs.source((3, "assign", "x", plus)),
        "early": [(2, "if", "c", [(3, "return", "x")]), (5, "return", note)],
        "both": [(2, "if", "c", [(3, "return", note)], [(5, "return", plus)])],
        "together": [
            (2, "var", "y", "x"),
            (3, "if", "c", [(4, "assign", "x", plus)], [(6, "assign", "y", 1)]),
            (8, "discard", note), (9, "return", "y")],
        "nested": [
            (2, "if", "c", [(3, "if", (">", "x", 0), [(4, "return", note)]),
                             (6, "assign", "x", plus)]),
            (8, "discard", note), (9, "return", ("outside", 7))],
        "same": [(2, "if", "c", [(3, "assign", "x", 1)], [(5, "assign", "x", 1)]),
                 (7, "return", "x")],
        "order": [(2, "return", ("+", note, ("outside", plus)))],
        "count": [
            (2, "var", "i", 0),
            (3, "while", ("<", "i", 3), [
                (4, "assign", "x", plus), (5, "assign", "i", ("+", "i", 1))]),
            (7, "return", "x")],
        "steps": [
            (2, "var", "i", 0), (3, "var", "s", 0),
            (4, "while", ("<", ("outside", "i"), "x"), [
                (5, "if", "c", [(6, "assign", "s", ("+", "s", "i"))]),
                (8, "assign", "i", ("+", "i", 1))]),
            (10, "return", "s")],
        "stop": [(2, "while", "c", [(3, "assign", "c", False),
                                     (4, "discard", note)]), (6, "return", "x")],
    }


def translate(bin_dir):
    trees = {k: tree.bind(v) for k, v in cases().items()}
    data = encode_trees(trees)
    (RUN / "trees.json").write_text(data + "\n")
    graphs = {k: lower.lower(t) for k, t in trees.items()}
    versions = {}
    for mode in ["cf", "scf"]:
        tool = BUILD / "from_tree"
        ir = run(tool, mode, ir=data)
        name = "trees-" + mode
        save(name + ".mlir", ir)
        debug = run(tool, mode, "--locations", ir=data)
        run(bin_dir / "mlir-opt", ir=debug)
        assert 'loc("update":3:1)' in debug
        (RUN / (name + "-locations.mlir")).write_text(debug)
        versions[mode] = compile_cpu(bin_dir, name, ir, keep_cf=mode == "scf")
        for body, complaint in [
            ([(2, "if", "c", [(3, "return", 1)])], "missing return"),
            ([(2, "while", "c", [(3, "return", 1)]), (4, "return", 2)], "return in loop")
        ]:
            error = run(tool, mode, ir=encode_trees({"bad": tree.bind(body)}), error=complaint)
            print(mode, error)

    log = ["function     c     x    returned  calls in order"]
    total = 0
    for name, nodes in trees.items():
        for c, x in product([True, False], range(-12, 13)):
            ref = tree.run(nodes, c, x)
            assert paths.run(graphs[name], v0=c, v1=x)[:2] == ref
            for mode, lib in versions.items():
                got = observe(lib, name, c, x)
                assert got == ref, (name, mode, c, x, got, ref)
            if x in (-1, 0, 3, 10):
                log.append(f"{name:12} {int(c)} {x:5} {ref[0]:11}  {ref[1]}")
            total += 1
    save("trees.txt", "\n".join(log))
    print(f"{len(trees)} trees x 2 flags x 25 inputs = {total} cases; AST, CFG, CF and SCF agree")


def source_pipeline(bin_dir):
    """Follow the three printed programs all the way from UTF-8 to a CPU call."""
    trees = {}
    for name in ("shadow", "update", "nested"):
        text = (HERE / "inputs" / (name + ".toy")).read_text(encoding="utf-8")
        source, parser = Source(text), Parser(text)
        module = parser.file()
        if parser.errors:
            raise ValueError(parser.errors)
        bound = source.bind(module)
        if list(bound) != [name] or source.signatures[name] != tree.Signature(("bool", "i32"), "i32"):
            raise ValueError(f"{name}: expected one (bool, i32) -> i32 definition")
        if bound[name] != tree.bind(cases()[name]):
            raise ValueError(f"{name}: source and hand-built trees differ")
        trees.update(bound)

    data = encode_trees(trees)
    (RUN / "source.json").write_text(json.dumps(json.loads(data), indent=2) + "\n")
    libraries = []
    for mode in ("cf", "scf"):
        ir = run(BUILD / "from_tree", mode, ir=data)
        save("source-" + mode + ".mlir", ir)
        libraries.append(compile_cpu(bin_dir, "source-" + mode, ir, keep_cf=False))
    log = ["function   c     x    returned  calls in order"]
    for name, code in trees.items():
        graph = lower.lower(code)
        for c, x in product([True, False], range(-12, 13)):
            y = x + int(c)
            expected = {
                "shadow": (x, [y] if c else []),
                "update": (y, [y] if c else []),
                "nested": (x, [x]) if c and x > 0 else (7, [y, 7]),
            }[name]
            got = [tree.run(code, c, x), paths.run(graph, v0=c, v1=x)[:2],
                   *(observe(lib, name, c, x) for lib in libraries)]
            if any(v != expected for v in got):
                raise AssertionError((name, c, x, expected, got))
            if x in (-1, 0, 10):
                log.append(f"{name:10} {int(c)} {x:5} {expected[0]:11}  {expected[1]}")
    save("source.txt", "\n".join(log))
    print("3 source files x 50 inputs: expected = AST = CFG = CF/CPU = SCF/CPU")


def growth(bin_dir):
    # Two continuing exits for each guard, one shared tail in cf.
    log = ["guards  static calls to outside (cf, scf)"]
    for k in range(7):
        guard = "if c { if x > 0 { return x } }\n"
        text = "fn probe(c:bool,x:i32)->i32 {\n" + k * guard + "return outside(x)\n}"
        parser = Parser(text)
        module = parser.file()
        if parser.errors:
            raise ValueError(parser.errors)
        data = encode_trees(Source(text).bind(module))
        counts = []
        for mode in ("cf", "scf"):
            ir = run(BUILD / "from_tree", mode, ir=data)
            run(bin_dir / "mlir-opt", ir=ir)
            counts.append(ir.count("call @outside("))
        if counts != [1, 2**k]:
            raise AssertionError((k, counts))
        log.append(f"{k:6}  {counts[0]:4} {counts[1]:4}")
    save("growth.txt", "\n".join(log))
    print("checked static call counts for 0 through 6 nested-guard pairs")


def bad_edges(bin_dir):
    # A wrong but well-typed argument on one edge. Leave the counter alone.
    cfg = (OUT / "trees-cf.mlir").read_text()
    for name, before, after in [
        ("count", "cf.br ^bb1(%3, %4", "cf.br ^bb1(%0, %4"),
        ("nested", "cf.br ^bb5(%2", "cf.br ^bb5(%arg1")
    ]:
        start = cfg.index("func.func @" + name + "(")
        body = cfg[start:cfg.index("\n  }", start)+4]
        if body.count(before) != 1:
            raise ValueError("printed block names changed; recheck the selected edge")
        module = "module {\n  func.func private @outside(i32) -> i32\n  " + body + "\n}"
        lib = compile_cpu(bin_dir, "wrong-" + name, module.replace(before, after), keep_cf=False)
        nodes = tree.bind(cases()[name])
        rows = ["c x   source (result, log)   changed edge (result, log)"]
        for c, x in product([True, False], [-1, 0, 3, 10]):
            ref = tree.run(nodes, c, x)
            got = observe(lib, name, c, x)
            if name == "count":
                assert got == (x, []) and ref == (x + 3, [])
            else:
                assert got[0] == ref[0]
                assert (got[1] != ref[1]) == (c and x <= 0)
            rows.append(f"{int(c)} {x:2}  {str(ref):23} {got}")
        save("wrong-" + name + ".txt", "\n".join(rows))


def objects(bin_dir):
    tool = BUILD / "model"
    rows = [run(tool, path) for path in [OUT / "choose.mlir", "choices.mlir",
                                         "loops.mlir", "names.mlir"]]
    assert sorted(line.strip() for line in rows[0].splitlines() if "x used" in line) == [
        "x used by arith.addi inside scf.if", "x used by scf.yield inside scf.if"]
    assert "same target=1 block parameters=1\n  entry parameters by edge: 0 1" in rows[1]
    assert "scf.for  4 1 1 0" in rows[2]
    assert "@direct calls outer @step\n@inner calls same as @lib::@step" in rows[3]
    assert rows[3].count("@step reference:") == 2
    save("model.txt", "\n".join(rows))
    src = (HERE / "inputs" / "names.mlir").read_text()
    changed = run(tool, "names.mlir", "--rename")
    expected = src.split("  module @lib")[0].replace("@step", "@advance") + \
        "  module @lib" + src.split("  module @lib")[1]
    opt = bin_dir / "mlir-opt"
    assert run(opt, ir=changed) == run(opt, ir=expected)
    save("renamed.mlir", changed)
    print(run(opt, ir=src.replace("private @step", "private @advance"),
              error="reference to undefined function"))
    for i, source in enumerate([src, changed]):
        # Only the three top-level functions, not the nested symbol table.
        flat = source.split("  module @lib")[0] + "}\n"
        native = compile_cpu(bin_dir, f"names{i}", flat, keep_cf=False)
        for method in ["direct", "indirect"]:
            for x in [-3, 0, 10]:
                assert observe(native, method, x, types=(ct.c_int32,)) == (x + 1, [])


I = ct.c_int32
P = ct.POINTER(I)


class Vector(ct.Structure):
    _fields_ = [("base", P), ("data", P), ("offset", ct.c_int64),
                ("size", ct.c_int64), ("stride", ct.c_int64)]


def loops(bin_dir):
    source = (HERE / "inputs" / "loops.mlir").read_text()
    assert source.count("yield %next") == 1
    correct = compile_cpu(bin_dir, "loops", source)
    old = compile_cpu(bin_dir, "old", source.replace("yield %next", "yield %s"))
    rows = ["input  prefix-sum  yield-old"]
    for items in [[], [3, -2, 4], [-2, 0], [5], [0, 1, 0], [-2**31, 2**31 - 1]]:
        buf = (I * len(items))(*items)
        view = Vector(buf, buf, 0, len(items), 1)
        answers = []
        for lib in [correct, old]:
            fn = lib._mlir_ciface_positive
            fn.argtypes, fn.restype = [ct.POINTER(Vector)], I
            answers.append(fn(ct.byref(view)))
            assert list(buf) == items
        assert answers == [sum(v for v in items if v > 0), 0]
        rows.append(f"{items}  {answers[0]}  {answers[1]}")
    sq = correct.first_square
    sq.argtypes, sq.restype = [ct.c_int64], ct.c_int64
    for n in [0, 1, 2, 9, 10, 100_000]:
        expected = 0 if not n else (isqrt(n-1) + 1)**2
        result = sq(n)
        assert result == expected
        rows.append(f"first_square({n}) = {result}")
    save("loops.txt", "\n".join(rows))


class Matrix(ct.Structure):
    _fields_ = [("base", P), ("data", P), ("offset", ct.c_int64),
                ("sizes", ct.c_int64 * 2), ("strides", ct.c_int64 * 2)]


def matrices(bin_dir):
    free = ct.CDLL(None).free
    free.argtypes, free.restype = [ct.c_void_p], None
    rows = []
    for tag, path in [("original", HERE / "inputs" / "product.mlir"),
                      ("tile_only", OUT / "tile-only.mlir"), ("tiled", OUT / "tiled.mlir")]:
        native = compile_cpu(bin_dir, tag, path.read_text(), tensor=True)
        fn = native._mlir_ciface_product
        fn.argtypes, fn.restype = [ct.POINTER(Matrix)] * 3, None
        for seed in (0, 1, 7):
            a = [seed * (i - 3) for i in range(12)]
            b = [(i * 3 - seed) % 11 - 5 for i in range(20)]
            x, y = (I * 12)(*a), (I * 20)(*b)
            ad, bd = Matrix(x, x, 0, (3, 4), (4, 1)), Matrix(y, y, 0, (4, 5), (5, 1))
            out = Matrix()
            fn(ct.byref(out), ct.byref(ad), ct.byref(bd))
            try:
                assert list(out.sizes) == [3, 5] and list(x) == a and list(y) == b
                vals = []
                for i, j in product(range(3), range(5)):
                    v = out.data[out.offset + i*out.strides[0] + j*out.strides[1]]
                    assert v == 2 * (5 + sum(a[4*i+k] * b[5*k+j] for k in range(4)))
                    vals.append(v)
                rows.append(f"{tag} seed={seed}   {vals}")
            finally:
                free(out.base)
    save("matrices.txt", "\n".join(rows))
    print("CPU: two loop variants, first_square, direct and indirect calls, 135 matrix elements")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("prefix", type=Path)
    prefix = parser.parse_args().prefix.resolve()
    main(prefix)
    for check in (objects, loops, check_pair, matrices, translate, source_pipeline, growth, bad_edges):
        check(prefix / "bin")
