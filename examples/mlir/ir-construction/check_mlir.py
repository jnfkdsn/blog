"""Optional comparison with MLIR Chapter 8. Run only the five fixed, bounded cases."""
from itertools import product
from pathlib import Path
import sys
from unit import encode_trees
from run import HERE, run, compile_cpu, observe, BUILD
from toycc.frontend.source import compile_text
from toycc.frontend import tree
from toycc.ir import lower, paths

PROGRAMS = HERE.parents[1] / "traditional/programs"
OUT = HERE / "runs"


def check(bins):
    examples = {}
    for filename in ("shadow", "update", "branches"):
        code, errors = compile_text((PROGRAMS / (filename + ".toy")).read_text(encoding="utf-8"))
        assert not errors, errors
        examples.update(code)
    assert set(examples) == {"shadow", "update", "choose", "early", "count"}
    data = encode_trees(examples)
    OUT.mkdir(parents=True, exist_ok=True)
    libraries = []
    for mode in ("cf", "scf"):
        ir = run(BUILD / "from_tree", mode, ir=data)
        (OUT / f"frontend-{mode}.mlir").write_text(ir.rstrip() + "\n")
        libraries.append(compile_cpu(bins, "frontend-" + mode, ir, keep_cf=False))
    for name, code in examples.items():
        graph = lower.lower(code)
        for c, x in product([False, True], range(-12, 13)):
            expected = {
                "shadow": (x, [7] if c else []),
                "update": (7 if c else x, [7] if c else []),
                "choose": (x + int(c), []),
                "early": (x, [] if c else [x]),
                "count": (x + 3, []),
            }[name]
            got = [tree.run(code, c, x), paths.run(graph, v0=c, v1=x)[:2],
                   *(observe(lib, name, c, x) for lib in libraries)]
            assert all(v == expected for v in got), (name, c, x, expected, got)
        print(f"{name}: 50 inputs, expected = AST = CFG = CF/CPU = SCF/CPU (return and calls)")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Please enable assertions")
    check(Path(sys.argv[1]).resolve())
