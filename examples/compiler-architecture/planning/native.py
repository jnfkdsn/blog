"""Try real GCC implementations, then call two schedules of a shared producer."""
import argparse
import ctypes as c
from pathlib import Path
import os
import re
import struct
import subprocess as sp
from tempfile import TemporaryDirectory

FLAGS = ["-std=c11", "-O2", "-fPIC", "-fno-tree-vectorize", "-ffp-contract=off",
         "-fno-fast-math", "-march=x86-64"]
SOURCE = Path(__file__).with_name("kernels.c")
Ptr = c.POINTER(c.c_float)


def compile_one(out, lanes):
    cmd = ["gcc", *FLAGS, "-fdiagnostics-color=never", "-fno-diagnostics-show-caret",
           f"-DLANES={lanes}", "-S", SOURCE.name, "-o", out/"kernel.s"]
    job = sp.run(cmd, cwd=SOURCE.parent, capture_output=True, text=True, env={**os.environ, "LC_ALL":"C"})
    if job.returncode:
        (out/"diagnostic.txt").write_text(job.stderr)
        # Fall back only on the known diagnostic; never mask a broken toolchain.
        width_error = (r"kernels\.c:\d+:\d+: error: number of components of "
                       r"the vector not a power of two")
        if lanes == 3 and re.fullmatch(width_error, job.stderr.strip()):
            print("reject", lanes, job.stderr.strip())
            return None
        raise RuntimeError(job.stderr)
    sp.run(["gcc", "-shared", "kernel.s", "-o", "kernel.so"], check=True, cwd=out)
    lib = c.CDLL(str(out/"kernel.so"))
    names = ["project", "post", "join"]
    if lanes == 1:
        names.append("project_join")
    for name in names:
        fn = getattr(lib, name)
        fn.argtypes = [c.c_int, c.c_int, Ptr, Ptr, Ptr]
        fn.restype = c.c_int if name == "project" else None
    return lib


def select(root, proposals):
    for width in proposals:
        dest = root/f"w{width}"
        dest.mkdir()
        candidate = compile_one(dest, width)
        if candidate is not None:
            return width, candidate
    raise RuntimeError("no applicable implementation")


def execute(lib, lanes, h0, w0, bias, order, limit):
    m, rem = divmod(len(h0), len(bias))
    n = len(bias)
    assert not rem and len(w0) == n*n and order in ("PQ", "QP", "QF")
    if order == "QF" and lanes != 1:
        raise ValueError("the fused entry requires the scalar library")
    need = 3 if order == "QP" else 2
    if need > limit:
        raise ValueError("insufficient matrix slots before execution")
    make = lambda xs: (c.c_float * len(xs))(*xs)
    h, w, b = map(make, (h0, w0, bias))
    if order == "QF":
        qr = (c.c_float * (m*n))()
        lib.post(m, n, h, b, qr)
        lib.project_join(m, n, h, w, qr)
        assert c.addressof(h) != c.addressof(qr)
        print("  w1 Q(0->1) PR(0,1->1) matrix_bytes", c.sizeof(h)+c.sizeof(qr))
        return qr
    p = (c.c_float * (m*n))()
    q = h if order == "PQ" else (c.c_float * (m*n))()
    r = p
    slots = {c.addressof(x): i for i, x in enumerate([h, p] if q is h else [h, p, q])}
    def slot(buf):
        return str(slots[c.addressof(buf)])
    trace = []
    for name in order:
        if name == "P":
            packs = lib.project(m, n, h, w, p)
            trace.append("P("+slot(h)+"->"+slot(p)+")")
        else:
            lib.post(m, n, h, b, q)
            trace.append("Q("+slot(h)+"->"+slot(q)+")")
    lib.join(m, n, p, q, r)
    trace.append("R("+slot(p)+","+slot(q)+"->"+slot(r)+")")
    assert packs == (0 if lanes == 1 else m * (n // lanes))
    print(f"  w{lanes}", *trace, "matrix_bytes", len(slots)*m*n*4,
          "packs", packs, "single outputs", m*n - packs*lanes)
    return r


def expected(h, w, b):
    n = len(b)
    rnd = lambda x: c.c_float(x).value
    # The caller converts all three arrays to binary32 before the first op.
    h, w, b = ([rnd(x) for x in array] for array in (h, w, b))
    result = []
    for i in range(0, len(h), n):
        for j in range(n):
            p = 0.0
            for k in range(n):
                p = rnd(p + rnd(h[i+k] * w[k*n+j]))
            q = rnd(h[i+j] + b[j])
            result.append(rnd(p + (0.0 if q < 0 else q)))
    return struct.pack(f"={len(result)}f", *result)


def main(root):
    print(sp.check_output(["gcc", "-dumpfullversion"], text=True).strip(), *FLAGS)
    scalar = select(root, [1])
    width, fast = select(root, [3, 4])
    print("selected", width)
    cases = [([1,3,5,9], [1,2,3,1], [2,-4])]
    for n in [4, 5, 7]:
        h = [i%5+1 for i in range(2*n)]
        w = [(i%7)-3 for i in range(n*n)]
        # First dot: 2^24 + 1 - 2^24, sensitive to changing k order.
        h[:3] = [1,1,1]
        w[0::n] = [2**24,1,-(2**24)] + [0]*(n-3)
        cases.append((h, w, [-4]*n))
    keep = []
    for h, w, b in cases:
        want = expected(h, w, b)
        print("N", len(b))
        for lanes, lib in (scalar, (width, fast)):
            for order in ("PQ", "QP"):
                r = execute(lib, lanes, h, w, b, order, limit=3)
                assert bytes(r) == want and all(bytes(v) == ref for v, ref in keep)
                keep.append((r, want))
        r = execute(scalar[1], 1, h, w, b, "QF", limit=2)
        assert bytes(r) == want and all(bytes(v) == ref for v, ref in keep)
        keep.append((r, want))
        print("  R", list(r))
    try:
        execute(fast, width, *cases[0], "QP", limit=2)
    except ValueError as err:
        print("QP limit 2:", err)
    else:
        raise AssertionError("slot limit ignored")
    print(len(keep), "calls match the ordered result; retained outputs intact")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, help="new directory for assembly and libraries")
    args = cli.parse_args()
    if not __debug__:
        cli.error("run without -O")
    if args.out:
        args.out.mkdir(parents=True)
        main(args.out.resolve())
    else:
        with TemporaryDirectory() as tmp:
            main(Path(tmp))
