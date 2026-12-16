"""Compare two saved compiler outputs. No Triton import, device access or timing."""
import argparse
import json
from pathlib import Path
import re

SAVED = Path(__file__).resolve().parents[1] / "results/gemm_pipeline"


def inspect(root):
    report = json.loads((root / "report.json").read_text())
    print("Triton", report["triton"], report["target"], "M=64 N=128 K=128")
    first = None
    for stages in (1, 3):
        name = f"tile32x64_s{stages}"
        row = report["cases"][name]
        if row["config"] != [32, 64, stages, 0, False] or row["compile_shape"] != [64, 128, 128]:
            raise ValueError(f"Unexpected shape, epilogue or register limit: {name}")
        folder = root / name
        source = (folder / "kernel.ttir").read_bytes()
        if not source or (first is not None and source != first):
            raise ValueError("TTIR differs or is empty. Check the inputs before comparing stages.")
        first = source
        lines = (folder / "kernel.ttgir").read_text().splitlines()
        copies = [i for i, line in enumerate(lines, 1) if "ttg.async_copy_global_to_local " in line]
        llir = (folder / "kernel.llir").read_text()
        ptx = (folder / "kernel.ptx").read_text()
        move = r"\bcp\.async\.c[ag]\.shared\.global\b"
        if not any("tt.dot " in line for line in lines) or not llir or not ptx:
            raise ValueError(f"Incomplete GEMM output: {name}")
        count = len(re.findall(move, ptx))
        if count != row["cp_async_static"]:
            raise ValueError(f"PTX and report disagree for {name}")
        print(f"{name}: TTGIR copies={len(copies)} lines={copies}")
        print(f"  cp.async copies: LLVM inline assembly={len(re.findall(move, llir))}, PTX={count}")
    print("TTIR identical. Static occurrences only.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, default=SAVED)
    inspect(parser.parse_args().directory)
