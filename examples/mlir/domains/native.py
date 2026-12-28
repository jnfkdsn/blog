"""Native observations for the caller, casts and integer add (Linux x86-64)."""
import ctypes as c
from fractions import Fraction
from math import floor


def vector(ctype, values):
    n = len(values)
    data = (ctype * n)(*values)
    return data


def descriptor(data, *shape):
    rank = len(shape)
    dims = c.c_int64 * rank

    class MemRef(c.Structure):
        _fields_ = [("base", c.c_void_p), ("aligned", c.c_void_p),
                    ("offset", c.c_int64), ("sizes", dims), ("strides", dims)]

    strides = []
    size = 1
    for extent in reversed(shape):
        strides.insert(0, size)
        size *= extent
    if size != len(data):
        raise ValueError(shape)
    ptr = c.addressof(data)
    # The caller retains the backing arrays until return.
    return MemRef(ptr, ptr, 0, dims(*shape), dims(*strides))


def call(fn, *inputs):
    fn.argtypes = [c.c_void_p] * len(inputs)
    fn.restype = None
    fn(*(c.byref(x) for x in inputs))


def rows(lib, a, b):
    if len(a) != 6 or len(b) not in (3, 6):
        raise ValueError("need 1 or 2 rows of width 3")
    x, y = vector(c.c_float, a), vector(c.c_float, b)
    result = vector(c.c_float, [float("nan")] * 6)
    call(lib._mlir_ciface_row_call, descriptor(x, 2, 3),
         descriptor(y, len(b) // 3, 3), descriptor(result, 2, 3))
    return list(result)


def broadcast(lib):
    a = [1, 2, 3, 4, 5, 6]
    b = [10, 20, 30, 40, 50, 60, 70, 80, 90]
    for m in [1, 2, 0, 3]:
        try:
            got = rows(lib, a, b[:3*m])
        except ValueError:
            if m in (1, 2):
                raise
            yield f"rows={m} rejected by caller"
        else:
            if m not in (1, 2) or got != [v + b[i % (3*m)] for i, v in enumerate(a)]:
                raise AssertionError((m, got))
            yield f"rows={m} result={got}"


def casts(lib):
    lib.encode.argtypes, lib.encode.restype = [c.c_float], c.c_uint8
    lib.decode.argtypes, lib.decode.restype = [c.c_uint8], c.c_float
    lib.bits.argtypes, lib.bits.restype = [c.c_uint8], c.c_uint8
    for q in range(256):
        if (lib.bits(q), lib.decode(q), lib.encode(lib.decode(q))) != (q, (q-128)/4, q):
            raise AssertionError(q)
    yield "grid: 256 codes round-trip"
    # All four inputs stay inside the representable range of fptoui.
    for x in [-0.125, 0.0, 0.1875, 0.75]:
        got = lib.encode(x)
        if got != int(4*x + 128):
            raise AssertionError((x, got))
        yield f"encode({x})={got} decoded={lib.decode(got)}"


def oracle(u, v):
    # Reference in exact real units, rounded only at the chosen output grid.
    x = Fraction(3, 8) * (u - 128)
    y = Fraction(3, 8) * (v - 128)
    raw = floor((x + y) / Fraction(1, 4) + Fraction(1, 2)) + 128
    return min(255, max(0, raw))


def integer(lib):
    samples = {(0, 0), (42, 128), (43, 128), (127, 128), (128, 128),
               (129, 128), (131, 128), (212, 128), (213, 128), (255, 255)}
    b = vector(c.c_uint8, range(256))
    for u in range(256):
        a = vector(c.c_uint8, [u] * 256)
        expected = [oracle(u, v) for v in range(256)]
        result = vector(c.c_uint8, [255 - x for x in expected])
        call(lib._mlir_ciface_add_codes, descriptor(a, 256), descriptor(b, 256),
             descriptor(result, 256))
        for v, got in enumerate(result):
            if got != expected[v]:
                raise AssertionError((u, v, expected[v], got))
            if (u, v) in samples:
                yield f"u={u} v={v} n={u+v-256} result={got}"
    yield "native rescale: 65536 pairs checked against exact fractions"
