"""Use the same parser, SSA constructor, verifier and interpreter as chapters 13–17."""
from collections import Counter
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

# The two experiments both have a lab.py. Resolve only the shared dependencies here.
ORIGINAL_PATH = sys.path.copy()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sparse"))

from common import (LO, HI, TOY, cfg, definition, dominance, dump, uses, observe,
                    verify, View, build_ssa, read_module)
from toycc.ir.ssa_ir import Function
from toycc.transforms.scalar import total
sys.path[:] = ORIGINAL_PATH


def build(fn):
    return build_ssa({"demo": fn})["demo"]


def examples():
    files = (TOY/"programs/scalar.toy", HERE.parent/"sparse/cases.toy", HERE/"loops.toy")
    _, fns = read_module("\n".join(p.read_text(encoding="utf8") for p in files))
    return fns, build_ssa(fns)


def execute(ir, *args):
    """Count instructions as the interpreter fetches them, including a failing one."""
    counts = Counter()

    class Code(list):
        def __iter__(self):
            for inst in super().__iter__():
                counts[inst[0]] += 1
                yield inst

    watched = replace(ir, graph={b: Code(code) for b, code in ir.graph.items()})
    result, path = observe("demo", watched, args)
    return result, counts, path


def split(ir, src, dst, new):
    """Replace one edge in place. A phi uses its operand on the new edge."""
    term = ir.graph[src][-1]
    start = {"jump": 1, "br": 2}[term[0]]
    if new in ir.graph or term[start:].count(dst) != 1:
        raise ValueError("expected one existing edge and a fresh block name")
    ir.graph[src][-1] = term[:start] + tuple(new if s == dst else s for s in term[start:])
    ir.graph[new] = [("jump", dst)]
    ir.phis[new] = {}
    for incoming in ir.phis[dst].values():
        incoming[new] = incoming.pop(src)


def names(ir):
    """Issue fresh names deterministically in a private namespace."""
    seen = set(ir.types) | set(ir.graph)

    def fresh(stem):
        s = stem
        while s in seen:
            s += "_"
        seen.add(s)
        return s
    return fresh
