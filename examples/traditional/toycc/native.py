"""Compare the tree and ordinary CFG with native code on Linux x86-64. Trusted, bounded inputs only."""
import argparse
import ctypes as ct
from pathlib import Path
import subprocess
import tempfile

from toycc.interpreter import View, argument, compare, integer
from toycc.driver import compile_asm, read_module
from toycc.backend.x86.x86 import symbol

ROOT = Path(__file__).resolve().parents[1]
INT = ct.c_int32
PTR = ct.POINTER(INT)


def load(assembly):
    with tempfile.TemporaryDirectory() as d:
        source, library = Path(d)/"module.s", Path(d)/"module.so"
        source.write_text(assembly)
        subprocess.run(["gcc", "-shared", "-fPIC", "-Wl,-z,defs,-Bsymbolic", source,
                        ROOT / "runtime/outside.s", ROOT / "runtime/runtime.c", ROOT / "runtime/probe.s", "-o", library],
                       check=True)
        lib = ct.CDLL(str(library))
        lib.reset_host.restype = None
        return lib


def invoke(lib, fn, name, args, cells):
    if len(args) != len(fn.params):
        raise ValueError("argument count")
    flat, types = [], []
    buf = None
    if cells is not None:
        if any(type(i) is not int or not -(2**31) <= i < 2**31 for i in cells):
            raise ValueError("expected i32 storage")
        buf = (INT * len(cells))(*cells)
    for ty, arg in zip(fn.params.values(), args):
        if ty == "[i32]":
            if not isinstance(arg, View) or arg.cells is not cells or arg.length >= 2**31:
                raise ValueError("view must borrow the supplied host buffer")
            if not 0 <= arg.start <= arg.start + arg.length <= len(cells):
                raise ValueError("invalid host view")
            types.extend([PTR, INT])
            flat.extend([ct.cast(ct.byref(buf, 4 * arg.start), PTR), arg.length])
        else:
            if type(arg) is not (bool if ty == "bool" else int) or not -(2**31) <= arg < 2**31:
                raise ValueError("scalar argument")
            types.append(INT)
            flat.append(arg)
    callee = getattr(lib, symbol(name))
    callee.argtypes, callee.restype = types, INT
    lib.reset_host()
    result = callee(*flat)
    if not lib.aligned():
        raise AssertionError("wrong stack alignment at outside")
    if lib.error_code():
        result = {1: "bounds", 2: "overflow"}[lib.error_code()]
    elif fn.result == "bool":
        if result not in (0, 1):
            raise AssertionError("non-canonical boolean")
        result = bool(result)
    events = [lib.event_at(i) for i in range(lib.n_events())]
    return result, events, None if buf is None else list(buf)


def check(text, calls, **options):
    bodies, functions = read_module(text)
    graphs = {k: f.graph for k, f in functions.items()}
    lib = load(compile_asm(text, **options))
    for name, args, cells in calls:
        expected = compare(bodies, graphs, name, args, cells)
        actual = invoke(lib, functions[name], name, args, cells)
        if actual != expected or type(actual[0]) is not type(expected[0]):
            raise AssertionError((name, args, options, expected, actual))
        yield actual


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--entry", required=True)
    parser.add_argument("--memory")
    parser.add_argument("--run", nargs="*", required=True)
    args = parser.parse_args()
    text = args.path.read_text()
    params = read_module(text)[1][args.entry].params
    if len(params) != len(args.run):
        parser.error("incorrect number of arguments")
    memory = None if args.memory is None else [integer(i) for i in args.memory.split(",") if i]
    inputs = [argument(t, arg, memory) for t, arg in zip(params.values(), args.run)]
    for method in ("idf", "sealed"):
        for opt in (False, True):
            for mode in ("stack", "scan", "color"):
                case = (args.entry, inputs, memory)
                result, = check(text, [case], method=method, opt=opt, mode=mode)
                print(method, "opt" if opt else "raw", mode, result)
