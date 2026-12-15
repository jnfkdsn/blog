"""Run an isolated LLVM pass on the saved real pre-O3 module (CPU only)."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    workspace = here.parents[3]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--opt", type=Path, default=workspace / "artifacts/cache/triton-build/llvm/llvm-5f07f818-ubuntu-x64-1/bin/opt")
    parser.add_argument("--input", type=Path, default=here.parent / "results/target_toolchain/fusion_on/before_o3.llir")
    parser.add_argument("--out", type=Path, default=here / "runs/instcombine")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    version = subprocess.check_output([str(args.opt), "--version"], text=True)
    output = args.out / "after_instcombine.llir"
    command = [str(args.opt), "-S", "-passes=instcombine", "-verify-each", str(args.input), "-o", str(output)]
    result = subprocess.run(command, check=True, text=True, capture_output=True)
    content = output.read_text().splitlines()
    if content and content[0].startswith("; ModuleID ="):
        content[0] = "; ModuleID = 'saved-before-o3'"
    output.write_text("\n".join(content) + "\n")
    report = {
        "scope": "isolated InstCombine on saved compiler output; no GPU or full O3 rerun",
        "opt_version": version.strip(),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "arguments": ["-S", "-passes=instcombine", "-verify-each", "before_o3.llir"],
        "stderr": result.stderr,
        "output": output.name,
    }
    (args.out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
