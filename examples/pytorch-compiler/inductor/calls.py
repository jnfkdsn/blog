"""Find direct matrix calls in saved wrappers without importing or executing them."""
import ast
from pathlib import Path

SAMPLE = Path(__file__).resolve().parent / "pre_grad/results/gpu/batch_small"


def calls(path):
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            target = node.func
            if (isinstance(target.value, ast.Name) and target.value.id == "extern_kernels"
                    and target.attr in ("mm", "bmm")):
                yield node.lineno, target.attr


if __name__ == "__main__":
    for version in ("before", "after"):
        path = SAMPLE / version / "output_code.py"
        for number, name in sorted(calls(path)):
            print(f"{version}/output_code.py:{number}  extern_kernels.{name}")
