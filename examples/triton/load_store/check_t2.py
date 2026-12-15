"""Check native C++ load/store lowering after the bounded T2 edit.

Inspects inline PTX emitted by the supplied triton-opt. It does not invoke the
installed Python compiler, so a custom C++ binary cannot be silently bypassed.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--triton-opt", type=Path, required=True)
    p.add_argument("--expect", choices=["baseline", "cap64"], default="cap64")
    p.add_argument("--output", type=Path, default=HERE.parent / "runs/t2")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    expectations = {"baseline": {"wide": [4], "mask2": [2, 2], "mask1": [1]*4, "address1": [1]*4, "half": [4]},
                    "cap64": {"wide": [2, 2], "mask2": [2, 2], "mask1": [1]*4, "address1": [1]*4, "half": [2, 2]}}[args.expect]
    rows = []
    for case, expected in expectations.items():
        command = [str(args.triton_opt.resolve()), str(HERE / (case + ".mlir")),
                   "--allocate-shared-memory-nv=compute-capability=89 ptx-version=88",
                   "--convert-triton-gpu-to-llvm=compute-capability=89 ptx-version=88",
                   "--reconcile-unrealized-casts", "--verify-each"]
        result = subprocess.run(command, check=True, capture_output=True, text=True)
        (args.output / (case + ".mlir")).write_text(result.stdout)
        loads = re.findall(r"ld\.global(?:\.v(\d+))?\.b32", result.stdout)
        widths = [int(x or 1) for x in loads]
        stores = [int(x or 1) for x in re.findall(r"st\.global(?:\.v(\d+))?\.b32", result.stdout)]
        expected_store = [4] if args.expect == "baseline" else [2, 2]
        # Both load and store use the same address-width helper.
        assert widths == expected, (case, "load", widths, expected)
        assert stores == expected_store, (case, "store", stores, expected_store)
        rows.append({"case": case, "load_word_widths": widths, "store_word_widths": stores, "command": command})
        print(f"{case}: load words {widths}; store words {stores}")
    report = {"expected": args.expect, "binary_sha256": hashlib.sha256(args.triton_opt.read_bytes()).hexdigest(),
              "cases": rows, "scope": "native LLVM dialect and embedded PTX; no device execution"}
    (args.output / "checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
