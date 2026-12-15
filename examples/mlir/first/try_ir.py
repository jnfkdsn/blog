"""Observe one call to your own trusted MLIR. No reference solution is loaded."""
import argparse
from pathlib import Path
import platform
import tempfile

import run

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prefix", type=Path)
    p.add_argument("module", type=Path)
    p.add_argument("function", help="Name without @, signature (i1, i32) -> i32")
    p.add_argument("c", type=int, choices=(0, 1))
    p.add_argument("x", type=int)
    args = p.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        p.error("Use Linux x86-64 for this experiment.")
    if not -(2**31) <= args.x < 2**31:
        p.error("x must fit into i32")
    with tempfile.TemporaryDirectory() as directory:
        run.RUN = run.OUT = Path(directory)
        lib = run.compile_cpu(args.prefix.resolve() / "bin", "trial", args.module.read_text())
        result, calls = run.observe(lib, args.function, args.c, args.x)
        print("returned", result, "outside", calls)
