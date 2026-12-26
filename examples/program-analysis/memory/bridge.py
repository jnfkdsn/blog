from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
saved = sys.path.copy()
sys.path.insert(0, str(HERE.parents[1]/"traditional"))
from toycc.driver import read_module, build_ssa
from toycc.ir.ssa_ir import dump, run, verify
from toycc.analysis.dataflow import cfg, dominance, uses
from toycc.interpreter import View
from toycc.transforms.optimizer import optimize
sys.path[:] = saved
