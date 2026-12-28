"""CPU observations of the three tensor programs. Only the dense lab ABI."""
from ctypes import CDLL, Structure, POINTER, c_float, c_int32, c_int64, c_void_p, addressof
from itertools import product
from math import prod
from pathlib import Path
from random import Random
import resource
import signal
import subprocess
import sys

HERE = Path(__file__).resolve().parent
RUN = HERE / "runs"
I, Index = c_int32, c_int64


def descriptor(rank):
    class Memref(Structure):
        _fields_ = [("allocated", c_void_p), ("aligned", c_void_p),
                    ("offset", Index), ("sizes", Index * rank),
                    ("strides", Index * rank)]
    return Memref


Vector, Matrix = descriptor(1), descriptor(2)


class Buffer:
    def __init__(self, shape, data=None):
        self.shape = shape
        assert len(shape) in (1, 2) and min(shape) >= 0
        n = prod(shape)
        if data is None:
            data = [-99999] * n
        assert len(data) == n
        # Keep a distinct, non-null backing array even when n = 0.
        self.cells = (I * (n + 2))(12345, *data, -54321)
        address = addressof(self.cells) + 4
        desc = Vector if len(shape) == 1 else Matrix
        strides = (1,) if len(shape) == 1 else (shape[1], 1)
        self.ref = desc(address, address, 0, shape, strides)

    def read(self):
        assert self.cells[0] == 12345 and self.cells[-1] == -54321
        return self.cells[1:-1]


def call(lib, name, inputs):
    """Testing only. Output shapes follow init; orders assumes compatible inputs."""
    a, b, seed, bias = inputs
    out = [Buffer(seed.shape) for _ in range(1 if name == "last" else 2)]
    fn = getattr(lib, "_mlir_ciface_read_" + name)
    fn.argtypes = [POINTER(Matrix)] * 3 + [POINTER(Vector)] + [POINTER(Matrix)] * len(out)
    fn.restype = None
    data = [v.read() for v in inputs]
    fn(*(buf.ref for buf in [a, b, seed, bias, *out]))
    assert data == [v.read() for v in inputs], name
    result = [v.read() for v in out]
    if len(out) == 2 and prod(seed.shape):
        out[1].cells[1] += 1
        assert out[0].read() == result[0]
    return result


def reference(inputs):
    a, b, init, bias = inputs
    m, k = a.shape
    n = b.shape[1]
    assert b.shape[0] == k and (m, n) == init.shape and (n,) == bias.shape
    x, y, c, d = [buf.read() for buf in inputs]
    for i, j in product(range(m), range(n)):
        c[i*n+j] += sum(x[i*k+r] * y[r*n+j] for r in range(k))
    return c, [v + d[t % n] for t, v in enumerate(c)]


def example(k):
    assert k in (0, 1, 2)
    a = [r * 2 + s + 1 for r in range(2) for s in range(k)]
    return [Buffer((2, k), a), Buffer((k, 3), [2, 0, -1, 1, 3, 2][:3*k]),
            Buffer((2, 3), [5, 6, 7, 8, 9, 10]), Buffer((3,), [10, -2, 4])]


def compare(lib, args):
    c, z = reference(args)
    both = call(lib, "both", args)
    assert both == [c, z] and call(lib, "last", args) == [z]
    before, inside = call(lib, "orders", args)
    bias, k = args[3].read(), args[0].shape[1]
    assert before == z
    assert inside == [x + k * bias[t % len(bias)] for t, x in enumerate(c)]
    return c, z, before, inside


def valid():
    lib = CDLL(str(RUN / "main.so"))
    rows = ["cell (1,0)    C   Z   before   inside"]
    for k in (0, 1, 2):
        c, z, before, inside = compare(lib, example(k))
        rows.append(f"K={k}          {c[3]:2}  {z[3]:2}    {before[3]:2}       {inside[3]:2}")
    rows += [f"K=2 C={c}", f"K=2 Z={z}"]
    rng = Random(312)
    count = 0
    for m, k, n in product(range(4), (0, 1, 2, 3, 5), range(4)):
        shapes = [(m, k), (k, n), (m, n), (n,)]
        args = [Buffer(s, [rng.randint(-9, 9) for _ in range(prod(s))]) for s in shapes]
        compare(lib, args)
        count += 1
    rows.append(f"{count} shapes + 3 examples; both, last and orders checked")
    return rows


# Each negative changes just one equality. Run the native assertion in a child.
INVALID = {"rows": (2, (3, 3), "M"), "inner": (1, (3, 3), "K"),
           "columns": (2, (2, 4), "N"), "bias": (3, (1,), "N")}


def invalid():
    rows = []
    for fname in ("both", "last"):
        for test, (_, _, axis) in INVALID.items():
            p = subprocess.run([sys.executable, "-u", __file__, fname, test],
                               stdout=subprocess.PIPE, text=True)
            assert p.returncode == -signal.SIGABRT and p.stdout.strip() == axis + " mismatch", p
            rows.append(f"{fname} {test}: {p.stdout.strip()}")
    return rows


def mm(label):
    fn = CDLL(str(RUN / (label + ".so"))).mm_at
    fn.argtypes, fn.restype = [Index, Index], c_float
    cells = [[fn(i, j) for j in range(2)] for i in range(2)]
    assert cells == [[3., -16.], [7., 2.]]
    return cells


def values():
    lib = CDLL(str(RUN / "values.so"))
    lib.old_or_new.argtypes = [Index, I]
    lib.stripe_at.argtypes = [Index, Index]
    lib.restored_at.argtypes = [Index, Index, Index]
    triple = [lib.old_or_new(i, 99) for i in range(3)]
    stripe = [[lib.stripe_at(i, j) for j in range(5)] for i in range(2)]
    restore = [lib.restored_at(i, j, k)
               for i, j, k in product(range(2), range(3), range(3))]
    assert triple == [12, 99, 2]
    assert stripe == [[10, 1, 12, 3, 14], [10, 11, 12, 13, 14]]
    assert restore == list(range(18))
    return [f"old, new, rows = {triple}", f"stripe = {stripe}", f"restore = {restore}"]


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    name, which = sys.argv[1:]
    assert name in ("both", "last")
    idx, shape, _ = INVALID[which]
    args = example(2)
    args[idx] = Buffer(shape)
    call(CDLL(str(RUN / "main.so")), name, args)
    raise RuntimeError("shape guard did not fire")
