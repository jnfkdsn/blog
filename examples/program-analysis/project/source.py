"""Read the fixed scan ABI. The only source edit is the literal in put."""
from dataclasses import dataclass
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
paths = sys.path.copy()
sys.path.insert(0,str(HERE.parent/"calls"))
try:
    from inputs import read_module, build_ssa, verify, run, View, substitute, dump
    from effects import solve
finally:
    sys.path[:] = paths

SOURCE = (HERE/"scan.toy").read_text()


@dataclass(frozen=True)
class Contract:
    # Three indices start at cell 1. dst shares the seven-cell storage.
    start: int
    length: int
    max_bias: int = 2
    max_count: int = 3

    def __post_init__(self):
        if any(type(n) is not int for n in (self.start,self.length,self.max_bias,self.max_count)):
            raise TypeError("integer contract required")
        if not (0 <= self.start <= self.start+self.length <= 7 and
                0 <= self.max_bias <= 2 and 1 <= self.max_count <= 3):
            raise ValueError("outside the scan experiment")

    def accepts(self,actual,count,bias):
        return ((actual.start,actual.length)==(self.start,self.length)
                and 0<=count<=self.max_count and 0<=bias<=self.max_bias)


CASES = {
    "overlap": Contract(0,3),
    "small bias": Contract(0,3,1),
    "one trip": Contract(0,3,2,1),
    "separate": Contract(4,3),
    "short": Contract(4,1),
    "same start": Contract(1,3),
}


def compile_input(offset):
    if type(offset) is not int or offset not in (0,1,2):
        raise ValueError("choose a put literal in 0..2")
    if SOURCE.count("dst[0] = v") != 1:
        raise ValueError("expected the original scan.toy")
    _, fs = read_module(SOURCE.replace("dst[0] = v",f"dst[{offset}] = v"))
    m = build_ssa(fs)
    for name in m:
        verify(fs[name],m[name])
    return fs,m


def fingerprint(body):
    # Include phi sources and values. Only used for this single fixed ABI.
    return (repr(body.graph),repr(body.phis),repr(body.types))


def summary(fs,m):
    # The may-write analysis says where. Inspect the body separately for what.
    ir = m["put"]
    row = solve({"put":fs["put"]},{"put":ir})[0]["put"]
    if not row or len(row)!=1:
        raise ValueError("need a singleton summary")
    (kind,param,j), = row
    code = ir.graph["A"]
    address = code[0][1]
    if (kind,param)!=("W",0) or type(j) is not int or list(ir.graph)!=["A"] or code!=[
        ("addr",address,"v0",j), ("store",address,"v1"), ("ret",0)
    ]:
        raise ValueError("not a direct argument store")
    return j
