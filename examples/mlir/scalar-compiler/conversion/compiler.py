"""Compile a trusted, checked scalar .toy source through two MLIR pipelines."""
import argparse
import ctypes as ct
import os
import json
from pathlib import Path
import re
import subprocess
import tempfile
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BUILD = ROOT / "runs" / "conversion"
OUT = BUILD / "observed"
sys.path.insert(0, str(ROOT.parent / "ir-construction"))
import unit
import run as cpu

cpu.RUN = cpu.OUT = OUT


def tools():
    if "LLVM" not in os.environ:
        raise SystemExit("Set LLVM to the build prefix of LLVM/MLIR 20.1.8.")
    return Path(os.environ["LLVM"]).resolve() / "bin"


def opt(ir, *flags, expect=None):
    p = subprocess.run([BUILD / "course-opt", "--mlir-disable-threading",
                        "--verify-each", *flags], input=ir, capture_output=True,
                       text=True, timeout=60)
    if expect is not None:
        if p.returncode != 1 or expect not in p.stderr:
            raise AssertionError((flags, p.returncode, p.stderr[:900]))
    elif p.returncode:
        raise RuntimeError(f"{flags} failed\n{p.stderr[:900]}")
    return p.stdout, p.stderr


def source(text):
    parser = unit.Parser(text)
    module = parser.file()
    if parser.errors:
        raise ValueError(parser.errors)
    binder = unit.Source(text)
    trees = binder.bind(module)
    if len(trees) != 1:
        raise ValueError("supply one scalar function")
    name, code = next(iter(trees.items()))
    if (not re.fullmatch("[a-z][a-z0-9_]*", name) or
            name in {"outside", "calls", "reset", "argument", "main"} or
            binder.signatures[name] != unit.tree.Signature(("bool", "i32"), "i32")):
        raise ValueError("use a fresh lowercase name and (bool,i32) -> i32")
    data = unit.encode_trees(trees)
    # Do not silently map checked overflow or possible nontermination to a
    # wrapping integer or a hanging test. The exercise has neither operation.
    def unsupported(nodes):
        return any(n["op"] in ("+", "while") or
                   any(unsupported(n[k]) for k in ("args", "yes", "no"))
                   for n in nodes)
    if unsupported(json.loads(data)[name]):
        raise ValueError("this driver excludes addition and loops")
    raw = cpu.run(BUILD / "from_tree", "scf", ir=data)
    return name, code, raw


def integer_ir(text):
    if "my." in text or "unrealized_conversion_cast" in text or "tuple<" in text:
        raise ValueError("nonterminal representation")
    return text


def deliver(name, tag, text, extra=()):
    """Closed teaching subset. Only host_<name> is used by the Python caller."""
    out = OUT / tag
    out.mkdir(parents=True, exist_ok=True)
    binary = tools()
    cfg = cpu.run(binary / "mlir-opt", "--convert-scf-to-cf", "--verify-each",
                  ir=integer_ir(text))
    wrapper = f"""
  func.func @host_{name}(%flag: i32, %x: i32) -> i32 {{
    %z = arith.constant 0 : i32
    %c = arith.cmpi ne, %flag, %z : i32
    %y = func.call @{name}(%c, %x) : (i1, i32) -> i32
    return %y : i32
  }}
}}
"""
    wrapped = cfg.rstrip()[:-1] + wrapper if name else cfg
    dialect = cpu.run(binary / "mlir-opt", "--convert-to-llvm",
                      "--reconcile-unrealized-casts", "--verify-each", ir=wrapped)
    if "unrealized_conversion_cast" in dialect:
        raise ValueError("unresolved ABI boundary")
    llvm = cpu.run(binary / "mlir-translate", "--mlir-to-llvmir", ir=dialect)
    for file, value in (("converted.mlir", text), ("host.mlir", wrapped),
                        ("llvm.mlir", dialect), ("host.ll", llvm)):
        (out / file).write_text(value)
    obj, lib = out / "code.o", out / "code.so"
    cpu.run(binary / "llc", "-O0", "-filetype=obj", "-relocation-model=pic",
            "-o", obj, ir=llvm)
    # dlopen can return a live handle for a path loaded earlier in this
    # process. Load under a fresh name before publishing the stable file.
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        fresh = Path(tmp) / "code.so"
        cpu.run("cc", "-shared", "-fPIC", "-Wl,-z,defs", "-Wl,-Bsymbolic-functions",
                obj, cpu.HERE / "src/runtime.c", *extra, "-o", fresh)
        handle = ct.CDLL(str(fresh))
        fresh.replace(lib)
    return handle


def compile_source(text, label):
    name, code, raw = source(text)
    out = OUT / label
    out.mkdir(parents=True, exist_ok=True)
    (out / "tree.mlir").write_text(raw)
    high, _ = opt(raw, "--course-recognize", "--canonicalize")
    (out / "high.mlir").write_text(high)
    libraries = {}
    for strategy in ("base", "fast"):
        mid, report = high, ""
        if strategy == "fast":
            mid, report = opt(high, "--course-solve", "--course-replace", "--canonicalize")
        (out / (strategy + ".mlir")).write_text(mid)
        if strategy == "fast":
            (out / "proof.txt").write_text(report)
        lowered, _ = opt(mid, "--course-convert")
        libraries[strategy] = deliver(name, Path(label) / strategy, lowered)
    return name, code, libraries


def observe(program, flag, x):
    if any(not -(2**31) <= v < 2**31 for v in (flag, x)):
        raise ValueError("host arguments must fit signed i32")
    name, code, libraries = program
    ref = unit.tree.run(code, flag != 0, x)
    if len(ref[1]) > 64:
        raise ValueError("event buffer exceeded")
    results = {k: cpu.observe(lib, name, flag, x) for k, lib in libraries.items()}
    if any(pair != ref for pair in results.values()):
        raise AssertionError((name, flag, x, ref, results))
    return ref


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("flag", type=int)
    parser.add_argument("x", type=int)
    args = parser.parse_args()
    if not (BUILD / "course-opt").is_file():
        parser.error("run python3 check.py --build first")
    program = compile_source(args.path.read_text(), "local")
    print("tree = base = fast", observe(program, args.flag, args.x))
    print("intermediates in ../runs/conversion/observed/local/")
