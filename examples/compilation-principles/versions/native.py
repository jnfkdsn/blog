"""Call the emitted C using ordinary views from chapter 13 and chapter 15's host."""

import ctypes as ct
from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import time

from dispatch import View, matrices
from host import bind, Ptr, MAX
from plans import Plan, choose, emit

FLAGS = ["-O3", "-std=c11", "-ffp-contract=off", "-march=x86-64", "-fPIC"]


def build(plan, directory):
    src = directory / (plan.name + ".c")
    obj = directory / (plan.name + ".so")
    src.write_text(emit(plan))
    start = time.perf_counter_ns()
    run(["gcc", *FLAGS, "-shared", src, "-o", obj], check=True)
    fn = getattr(ct.CDLL(str(obj)), plan.name)
    fn.argtypes = [ct.c_size_t] * 5 + [Ptr] * 4
    fn.restype = ct.c_int
    return fn, time.perf_counter_ns() - start


def validate(x, b):
    if type(x) is not View or type(b) is not View:
        raise TypeError("use two views")
    if not x.n or b.m != 1 or b.n != x.n or x.m * x.n > MAX // ct.sizeof(ct.c_float):
        raise ValueError("invalid shape")
    for v in (x, b):
        # A backing list may have been shortened since the view was made.
        if v.m and v.index(v.m - 1, v.n - 1) >= len(v.data):
            raise ValueError("backing storage no longer covers this view")


def address(owner, offset):
    return ct.cast(ct.byref(owner, offset * ct.sizeof(ct.c_float)), Ptr)


class Session:
    """One process, compiler, numerical contract and target. Cache native functions only."""

    def __init__(self, directory):
        self.directory = directory
        self.library = {}
        self.trace = []

    def get(self, plan):
        if plan not in self.library:
            self.library[plan] = build(plan, self.directory)[0]
        return self.library[plan]

    def call(self, x, b, signature, readable=True, preferred=17, *, recommendation=None):
        validate(x, b)
        xmem, _ = bind(x)
        bmem, _ = bind(b)
        count = x.m * x.n
        out = {"y": (ct.c_float * count)()}
        # The graph and caller set the contract. An offline policy only suggests a plan.
        fallback = choose(signature, readable)
        plan = (
            choose(signature, readable, preferred) if recommendation is None else recommendation
        )
        if type(plan) is not Plan:
            raise TypeError("expected a Plan")
        if plan.pair != fallback.pair or (plan.save and not readable) or not plan.accepts(x, b):
            plan = fallback
        if plan.pair:
            out["t"] = (ct.c_float * count)()
        if count:
            hit = plan in self.library
            fn = self.get(plan)
            status = fn(
                x.m,
                x.n,
                x.row,
                x.col,
                b.col,
                address(xmem, x.offset),
                address(bmem, b.offset),
                out["y"],
                out.get("t"),
            )
            if status:
                raise RuntimeError("dispatcher and generated guard disagree")
            self.trace.append((signature, fn.__name__, "hit" if hit else "built"))
        else:
            self.trace.append((signature, "empty", "skip"))
        return out["y"] if not plan.pair else tuple(out[key] for key in signature)


def check_refs(actual, signature, x, b):
    t = [[x.read(i, j) + b.read(0, j) for j in range(x.n)] for i in range(x.m)]
    ref = {"t": [a for row in t for a in row], "y": [a - max(row) for row in t for a in row]}
    values = (actual,) if signature == "y" else actual
    assert len(values) == len(signature)
    for key, v in zip(signature, values):
        assert list(v) == ref[key]
    if len(values) == 2 and x.m:
        values[0][0] = 80
        assert list(values[1]) == ref[signature[1]]


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        session = Session(Path(tmp))
        x, f = matrices()
        b = View([0] * 17, 1, 17, 0, 0, 1)
        for view, sig, readable in [
            (x, "yt", True),
            (x, "ty", True),
            (f, "ty", True),
            (x, "y", False),
            (x, "y", True),
            (x, "yt", True),
        ]:
            value = session.call(view, b, sig, readable)
            check_refs(value, sig, view, b)
            print(*session.trace[-1])
        for plan in session.library:
            dest = Path("runs")
            dest.mkdir(exist_ok=True)
            (dest / (plan.name + ".c")).write_text(emit(plan))
