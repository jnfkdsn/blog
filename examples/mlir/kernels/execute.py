"""Trusted ABI adapter for this lab, called only on normalized, checked arguments."""
import ctypes as ct
from math import prod

I = ct.c_int64
F = ct.c_float
P = ct.c_void_p


class Vector(ct.Structure):
    _fields_ = [("allocated", P), ("aligned", P), ("offset", I), ("size", I), ("stride", I)]


class Matrix(ct.Structure):
    _fields_ = [("allocated", P), ("aligned", P), ("offset", I),
                ("sizes", I*2), ("strides", I*2)]


class Array:
    def __init__(self, dims, data=None, kind=F):
        n = prod(dims)
        if data is None:
            data = [float("nan")] * n
        assert len(data) == n
        self.raw = (kind * (n+2))(-17, *data, -27)
        self.initial = bytes(self.raw)
        addr = ct.addressof(self.raw) + ct.sizeof(kind)
        if len(dims) == 1:
            self.desc = Vector(addr, addr, 0, n, 1)
        else:
            self.desc = Matrix(addr, addr, 0, dims, (dims[1], 1))

    def result(self):
        assert self.raw[0] == -17 and self.raw[-1] == -27
        return self.raw[1:-1]


def load(path):
    lib = ct.CDLL(str(path))
    lib.begin_call.restype = None
    lib.requests.restype = lib.requested.restype = ct.c_size_t
    lib.requested.argtypes = [ct.c_size_t]
    return lib


def invoke(lib, name, args):
    """Construct new disjoint storage for each invocation, including fresh C."""
    extra = []
    if name in ("whole", "scratch", "borrow", "redo", "both"):
        r, n, x = args
        inputs = [Array((r, n), x)]
        outputs = [Array((r, n)) for _ in range(2 if name == "both" else 1)]
    elif name in ("plain", "single", "pair", "columns"):
        k, a, b, c = args
        if name == "columns":
            right = Array((4, k), [b[4*t+j] for j in range(4) for t in range(k)])
        else:
            right = Array((k, 4), b)
        inputs = [Array((2, k), a), right]
        outputs = [Array((2, 4), c)]
    else:
        assert name in ("full", "table", "stream")
        q, k, v, keep, limit, width = args
        r, n = len(limit), len(keep)
        inputs = [Array((r, 4), q), Array((n, 4), k), Array((n, 2), v),
                  Array((n,), keep, ct.c_int8), Array((r,), limit, ct.c_int32)]
        outputs = [Array((r, 2))]
        if name == "table":
            outputs.append(Array((r, n)))
        if name == "stream":
            extra.append(I(width))

    descriptors = inputs + outputs
    func = getattr(lib, "_mlir_ciface_" + name)
    func.restype = None
    func.argtypes = [ct.POINTER(type(a.desc)) for a in descriptors] + [I]*len(extra)
    lib.begin_call()
    func(*(ct.byref(a.desc) for a in descriptors), *extra)
    requested = [lib.requested(i) for i in range(lib.requests())]
    assert all(bytes(a.raw) == a.initial for a in inputs)
    results = [a.result() for a in outputs]
    if len(outputs) == 2 and results[0]:
        # Caller changes its first result while retaining the other.
        outputs[0].raw[1] = 37
        assert outputs[1].result() == results[1]
    return results, requested
