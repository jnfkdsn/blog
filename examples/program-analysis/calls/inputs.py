"""Use the same built and checked IR and interpreter as the previous group."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
paths = sys.path.copy()
sys.path[:0] = [str(HERE.parent/"memory"), str(HERE.parents[1]/"traditional")]
from inclusion import components
from toycc.driver import read_module, build_ssa
from toycc.ir.ssa_ir import verify, dump, run
from toycc.interpreter import View
from toycc.transforms.memory_opt import writers, locations
from toycc.transforms.optimizer import optimize
from toycc.transforms.scalar import substitute
sys.path[:] = paths


def compile_files(*files):
    _, functions = read_module("\n".join((HERE/f).read_text(encoding="utf8") for f in files))
    bodies = build_ssa(functions)
    for name, body in bodies.items():
        verify(functions[name], body)
    return functions, bodies
