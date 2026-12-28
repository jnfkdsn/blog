"""Execute only the modules generated from the lab, on the documented host ABI."""
import ctypes as ct
from itertools import product
from math import prod, exp, erf, isclose
from pathlib import Path
from random import Random
import resource
import signal
import subprocess
import sys

RUN = Path(__file__).resolve().parent / "runs"
I, J, F, P = ct.c_int32, ct.c_int64, ct.c_float, ct.c_void_p


def descriptor(rank):
    class Desc(ct.Structure):
        _fields_ = [("allocated", P), ("aligned", P), ("offset", J),
                    ("sizes", J * rank), ("strides", J * rank)]
    return Desc


Vec, Mat = descriptor(1), descriptor(2)


class Pair(ct.Structure):
    _fields_ = [("c", Mat), ("z", Mat)]


class Cell(ct.Structure):
    _fields_ = [("a", I), ("b", I)]


class Witness(ct.Structure):
    _fields_ = [("new", Mat), ("old", F)]


class Input:
    """Construct legal, disjoint, positive-stride input views, including empty ones."""
    def __init__(self, shape, data, padded=False, dtype=I):
        assert len(data) == prod(shape) and len(shape) in (1, 2) and min(shape) >= 0
        step, offset = (2, 2) if padded else (1, 0)
        if len(shape) == 1:
            cls, strides = Vec, [step]
        else:
            cls, strides = Mat, [max(1, shape[1]*step + (2 if padded else 0)), step]
        end = offset + sum(max(n-1, 0)*s for n, s in zip(shape, strides))
        self.storage = (dtype * (end + 2))(*([-77] * (end + 2)))
        for indices, x in zip(product(*map(range, shape)), data):
            self.storage[offset + sum(i*s for i,s in zip(indices, strides))] = x
        base = ct.addressof(self.storage)
        self.desc = cls(base, base, offset, shape, tuple(strides))
        self.original = self.storage[:]

    def unchanged(self):
        assert self.storage[:] == self.original


def fn(lib, name, result, *args):
    function = getattr(lib, name)
    function.restype, function.argtypes = result, list(args)
    return function


def load(name):
    lib = ct.CDLL(str(RUN / (name + ".so")))
    fn(lib, "release", None, P)
    fn(lib, "owns", I, P)
    fn(lib, "reset_counts", None)
    return lib


def take(lib, mat, shape, dtype=I):
    assert lib.owns(mat.allocated) and mat.aligned
    assert tuple(mat.sizes) == shape and mat.offset == 0
    assert list(mat.strides) == [shape[1], 1]
    p = ct.cast(mat.aligned, ct.POINTER(dtype))
    return [p[i] for i in range(prod(shape))]


def invoke(lib, inputs, both, writable=False):
    result = Pair() if both else Mat()
    params = [ct.POINTER(Mat)] * 3 + [ct.POINTER(Vec)]
    name = "_mlir_ciface_" + ("both" if both else "last")
    run = fn(lib, name, None, ct.POINTER(type(result)), *params)
    run(result, *(x.desc for x in inputs))
    for i,x in enumerate(inputs):
        if i != 2 or not writable:
            x.unchanged()
    return result


def one_case(lib, dims, data, mask):
    m,k,n = dims
    a,b,d,v = data
    shapes = [(m,k), (k,n), (m,n), (n,)]
    inputs = [Input(s, x, mask & (1 << i)) for i,(s,x) in enumerate(zip(shapes,data))]
    c = [d[i*n+j] + sum(a[i*k+r]*b[r*n+j] for r in range(k))
         for i,j in product(range(m), range(n))]
    z = [x + v[j % n] for j,x in enumerate(c)]
    lib.reset_counts()
    pair = invoke(lib, inputs, True)
    assert lib.outstanding() == 2 and pair.c.allocated != pair.z.allocated
    assert take(lib, pair.c, (m,n)) == c and take(lib, pair.z, (m,n)) == z
    second = invoke(lib, inputs, False)
    assert lib.outstanding() == 3 and take(lib, second, (m,n)) == z
    # A later call must not have changed either of the first two results.
    assert take(lib, pair.c, (m,n)) == c and take(lib, pair.z, (m,n)) == z
    if m*n:
        ct.cast(pair.z.aligned, ct.POINTER(I))[0] += 1
        assert take(lib, pair.z, (m,n)) == [z[0]+1, *z[1:]]
    assert take(lib, pair.c, (m,n)) == c and take(lib, second, (m,n)) == z
    lib.release(second.allocated)
    lib.release(pair.z.allocated)
    assert take(lib, pair.c, (m,n)) == c
    lib.release(pair.c.allocated)
    assert lib.outstanding() == 0
    for x in inputs:
        x.unchanged()


def trace_initial(lib):
    """Read the same D as @at, this time through the entire @both computation."""
    a = Input((2,2), [1,2,3,4])
    b = Input((2,3), [2,0,-1,1,3,2])
    v = Input((3,), [10,-2,4])
    d = Input((2,3), list(range(5,11)), True)
    columns = Input((2,3), [5,8,6,9,7,10])
    for source, strides, expected in [
        (d,(8,2),10), (d,(6,2),9), (d,(8,1),9), (d,(3,1),-77),
        (columns,(1,2),10),
    ]:
        source.desc.strides[:] = strides
        s,t = strides
        initial = [source.original[source.desc.offset+i*s+j*t]
                   for i,j in product(range(2),range(3))]
        assert initial[-1] == expected
        if source is columns:
            assert initial == [5,6,7,8,9,10]
        c = [x+y for x,y in zip(initial, [4,6,3,10,12,5])]
        z = [x+y for x,y in zip(c, [10,-2,4]*2)]
        pair = invoke(lib,[a,b,source,v],True)
        assert take(lib,pair.c,(2,3)) == c and take(lib,pair.z,(2,3)) == z
        lib.release(pair.z.allocated)
        lib.release(pair.c.allocated)
        assert not lib.outstanding()
        yield f"D offset {source.desc.offset} strides {strides}: D,C,Z[1,2] = {initial[-1]},{c[-1]},{z[-1]}"


def baseline():
    lib = load("base")
    rng = Random(37)
    shape_list = list(product([0,1,2], [0,1,2,5], [0,1,3]))
    for m,k,n in shape_list:
        data = [[rng.randint(-5,5) for _ in range(size)] for size in (m*k,k*n,m*n,n)]
        for mask in range(16):
            one_case(lib, (m,k,n), data, mask)
    yield f"{len(shape_list)} shapes x 16 input layouts: both and last, returned shapes and values OK"
    yield "kept C and Z across last, changed Z, released last, Z, C; inputs and padding unchanged"
    yield from trace_initial(lib)
    for entry, fault in product(["both", "last"], ERRORS):
        p = subprocess.run([sys.executable, "-u", __file__, entry, fault],
                           capture_output=True, text=True)
        expected = ERRORS[fault][2] + " mismatch"
        assert p.returncode == -signal.SIGABRT and expected in p.stdout+p.stderr, p
        yield f"{entry} {fault}: {expected}"


ERRORS = {"rows": (0,(1,2),"M"), "inner": (1,(1,3),"K"),
          "columns": (2,(2,2),"N"), "bias": (3,(1,),"N"),
          "empty": (2,(0,3),"M")}


def views():
    lib = load("views")
    x = Input((32,), list(range(32)))
    run = fn(lib,"_mlir_ciface_views",None,ct.POINTER(Cell),ct.POINTER(Vec),J)
    cells = []
    for i in range(4):
        y = Cell()
        run(y,x.desc,i)
        cells.append((y.a,y.b))
    assert cells == [(4,1),(10,4),(16,7),(22,10)]
    yield f"subview vs reinterpret: {cells}"
    at = fn(lib,"_mlir_ciface_at",I,ct.POINTER(Mat),J,J)
    d = Input((2,3), list(range(5,11)), True)
    right = at(d.desc,1,2)
    # A different, still in-bounds view of exactly the same backing array.
    d.desc.strides[:] = (3,1)
    other = at(d.desc,1,2)
    assert (right,other) == (10,-77)
    # Vary just one stride of D and hold the offset and backing data fixed.
    d.desc.strides[:] = (6,2)
    assert at(d.desc,1,2)==9
    d.desc.strides[:] = (8,1)
    assert at(d.desc,1,2)==9
    d.unchanged()
    yield f"D[1,2] strides (8,2): {right}; (3,1): {other}"


def variants():
    dims = (2,2,3)
    data = [[1,2,3,4],[2,0,-1,1,3,2],[5,6,7,8,9,10],[10,-2,4]]
    c, z = [9,12,10,18,21,15], [19,10,14,28,19,19]
    lib = load("separate")
    for mask in range(16):
        one_case(lib,dims,data,mask)
    yield "separate: values and caller checks OK on 16 layouts"

    lib = load("scratch")
    for both in (False,True):
        inputs = [Input(s,x,True) for s,x in zip([(2,2),(2,3),(2,3),(3,)], data)]
        res = invoke(lib,inputs,both,writable=True)
        d = inputs[2]
        expected = d.original[:]
        for i in range(6):
            expected[2+8*(i//3)+2*(i%3)] = (c if both else z)[i]
        assert d.storage[:] == expected
        if both:
            assert take(lib,res.c,(2,3)) == c
            lib.release(res.c.allocated)
        end = res.z if both else res
        assert take(lib,end,(2,3)) == z
        lib.release(end.allocated)
        assert lib.outstanding()==0
        yield f"scratch {'both' if both else 'last'}: D[1,2]={d.storage[14]}, Z[1,2]=19, live 0"


def ownership():
    lib = load("owner")
    x = Input((4,), [6,8,3,5])
    y = Vec()
    fn(lib,"_mlir_ciface_identity",None,ct.POINTER(Vec),ct.POINTER(Vec))(y,x.desc)
    assert lib.owns(y.allocated) and y.allocated != x.desc.allocated
    assert ct.cast(y.aligned, ct.POINTER(I))[:4] == x.original[:4]
    lib.release(y.allocated)
    yield "identity returned an owned copy"
    choose = fn(lib,"_mlir_ciface_choose",I,ct.POINTER(Vec),ct.c_bool,I)
    carry = fn(lib,"_mlir_ciface_carry",I,ct.POINTER(Vec),J)
    for f in [False, True]:
        lib.reset_counts()
        ans = choose(x.desc,f,19)
        assert ans == (19 if f else 6) and lib.allocated()==int(f) and not lib.outstanding()
        yield f"choose {f}: result {ans} allocations {lib.allocated()} live 0"
    for n in (0,1,2,5,13):
        lib.reset_counts()
        ans = carry(x.desc,n)
        assert (ans,lib.allocated(),lib.maximum(),lib.outstanding()) == (6+n,n,min(n,2),0)
        yield f"carry {n}: result {ans} allocations {n} peak {lib.maximum()} live 0"
    x.unchanged()


def models():
    for h in ("top-down","bottom-up"):
        lib = load(h)
        x = Input((2,2), [2,4,6,8], dtype=F)
        res = Witness()
        fn(lib,"_mlir_ciface_witness",None,ct.POINTER(Witness),ct.POINTER(Mat))(res,x.desc)
        assert res.old == 2 and take(lib,res.new,(2,2), F) == [3,5,7,9]
        lib.release(res.new.allocated)
        x.unchanged()
        out = Pair()
        fn(lib,"_mlir_ciface_fork",None,ct.POINTER(Pair),ct.POINTER(Mat),F)(out,x.desc,20)
        left, right = take(lib,out.c,(2,2),F), take(lib,out.z,(2,2),F)
        assert left == [3,5,7,9] and right == [20]*4
        lib.release(out.c.allocated)
        lib.release(out.z.allocated)
        assert not lib.outstanding()
        yield f"{h}: old {res.old}, fork {left}, {right}; scratch {x.storage[:4]}"


def arithmetic():
    lib = load("scalar")
    u = ct.c_uint32
    for n in (0,1,4,5,2**32-4,2**32-1):
        good, bad = [fn(lib,name,u,u)(n) for name in ("tiles","naive")]
        assert good == (n+3)//4 and bad == ((n+3) % (2**32))//4
        yield f"{n}: ceildiv {good}, naive {bad}"
    assert fn(lib,"signed",ct.c_bool,I)(-1) and not fn(lib,"unsigned",ct.c_bool,u)(2**32-1)
    assert all(fn(lib,"cover",J,J)(n)==n for n in range(14))
    yield "0xffffffff < 1: signed true, unsigned false; cover 0..13 OK"
    lib = load("math")
    d = ct.c_double
    assert fn(lib,"real",d,d,d,d,d)(2,3,4,5) == -7
    for name,ref in [("exp64",exp), ("erf64",erf)]:
        assert all(isclose(fn(lib,name,d,d)(x), ref(x), rel_tol=1e-13, abs_tol=1e-15)
                   for x in (-1.0,0.0,0.25,2.0))
    yield "real((2+3i)*(4+5i)) = -7; exp and erf: 4 finite inputs OK"


if __name__ == "__main__":
    resource.setrlimit(resource.RLIMIT_CORE, (0,0))
    shape = [(2,2),(2,3),(2,3),(3,)]
    i, replacement, _ = ERRORS[sys.argv[2]]
    shape[i] = replacement
    invoke(load("base"), [Input(s, [1]*prod(s), True) for s in shape], sys.argv[1]=="both")
    raise SystemExit("expected shape rejection")
