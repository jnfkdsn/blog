"""Reuse the course package, without requiring an installed compiler."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
paths = sys.path.copy()
sys.path[:0] = [str(HERE.parent / d) for d in ("abstract", "calls")]
try:
    from words import Bits, families, best, mul_rules, add
    from inputs import compile_files, components, View, dump, run, verify
    from effects import solve as effects, show
finally:
    sys.path[:] = paths
