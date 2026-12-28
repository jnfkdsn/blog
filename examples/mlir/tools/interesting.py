"""Predicate for reductions of report.mlir, not an interpreter for arbitrary IR."""
from pathlib import Path
import re
import subprocess
import sys

OPT = Path(__file__).resolve().parent / "runs/build/opt2"
PATHS = {
    "direct": "canonicalize,my-expand,canonicalize",
    "no-prefix": "my-mix,canonicalize,my-expand,canonicalize",
    "fault": "canonicalize,my-mix,canonicalize,my-expand,canonicalize",
    "repair": "canonicalize,my-combine,canonicalize,my-expand,canonicalize",
}


def result(text, name="lookup"):
    """Recognize only a nullary i32 function returning its single constant."""
    ssa = r"%[-a-zA-Z0-9_.$]+"
    match = re.search(
        rf"func\.func @{re.escape(name)}\(\) -> i32 \{{\s*"
        rf"({ssa}) = arith\.constant (-?\d+) : i32\s+return \1 : i32\s*\}}", text)
    return int(match[2]) if match else None


def classify(source):
    observed = {}
    for label in ("direct", "no-prefix", "fault"):
        path = PATHS[label]
        run = subprocess.run([OPT, source, f"--pass-pipeline=builtin.module({path})"],
                             capture_output=True, text=True, timeout=10)
        if run.returncode != 0:
            return None
        observed[label] = result(run.stdout)
    return observed


def interesting(source):
    try:
        return classify(source) == {"direct": 24, "no-prefix": 24, "fault": 18}
    except (OSError, UnicodeError, subprocess.TimeoutExpired):
        return False


if __name__ == "__main__":
    print("keep" if interesting(sys.argv[1]) else "discard")
