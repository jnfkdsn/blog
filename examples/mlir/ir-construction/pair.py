"""Run the literal multi-result loop, then change its yield and finally its return."""
import ctypes as ct
from pathlib import Path
import sys
from run import HERE, OUT, compile_cpu, save


def check(bins):
    OUT.mkdir(parents=True, exist_ok=True)
    src = (HERE / "inputs" / "pair.mlir").read_text()
    swapped = src.replace("scf.yield %sum_next, %count_next", "scf.yield %count_next, %sum_next")
    both = swapped.replace("return %r#0, %r#1", "return %r#1, %r#0")
    if src == swapped or swapped == both:
        raise ValueError("loop changed: check mutation sites")
    # Scalar projections avoid relying on a platform ABI for returning two indices.
    wrappers = "".join(f"""
  func.func @part{k}(%n: index) -> index {{
    %r:2 = func.call @sum_and_count(%n) : (index) -> (index, index)
    return %r#{k} : index
  }}""" for k in range(2))
    variants = []
    for name, text in [("original", src), ("yield", swapped), ("both", both)]:
        lib = compile_cpu(bins, "pair-" + name, text.rstrip()[:-1] + wrappers + "\n}\n", keep_cf=False)
        parts = lib.part0, lib.part1
        for fn in parts:
            fn.argtypes, fn.restype = [ct.c_int64], ct.c_int64
        variants.append(parts)
    output = ["n    original    swap yield    swap yield + return"]
    a, b = 0, 0
    for n in range(9):
        got = [tuple(fn(n) for fn in parts) for parts in variants]
        expected = [(n*(n-1)//2, n), (a, b), (b, a)]
        if got != expected:
            raise ValueError((n, got, expected))
        output.append(f"{n}    {str(got[0]):12}{str(got[1]):14}{got[2]}")
        a, b = b+1, a+n
    save("pair.txt", "\n".join(output))
    print("\n".join(output))


if __name__ == "__main__":
    check(Path(sys.argv[1]).resolve() / "bin")
