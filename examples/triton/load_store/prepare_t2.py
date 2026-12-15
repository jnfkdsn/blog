"""Prepare a separate source tree for the T2 native C++ vector-width task."""
import argparse
from pathlib import Path
import shutil
import subprocess

COMMIT = "c01b6774b1865984607d89d89d3a10833de92037"
REL = "third_party/nvidia/lib/TritonNVIDIAGPUToLLVM/LoadStoreOpToLLVM.cpp"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--destination", required=True, type=Path)
    args = p.parse_args()
    src, dst = args.source.resolve(), args.destination.resolve()
    if dst.exists() or src == dst or src in dst.parents:
        p.error("Use a new destination outside the baseline tree; existing work is preserved")
    commit = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"], text=True).strip()
    status = subprocess.check_output(["git", "-C", str(src), "status", "--porcelain"], text=True).strip()
    if commit != COMMIT or status:
        p.error("Expected the clean, pinned source checkout")
    original = (src / REL).read_text()
    old = "return std::min<unsigned>(128 / pointeeBitWidth, contiguity);"
    if original.count(old) != 1:
        p.error("Expected one baseline vector-width decision")
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(".git", "build", "__pycache__", ".cache", "*.egg-info"))
    replacement = ("// TODO T2: cap this path at 64 bits while retaining the\n"
                   "    // address/layout bound in contiguity. Mask handling stays below.\n"
                   "    return 1;")
    (dst / REL).write_text(original.replace(old, replacement))
    (dst / "COURSE_TASK.txt").write_text(f"T2 isolated source from {COMMIT}\nImplement the 64-bit cap in {REL}.\n")
    print("Edit:", dst / REL)
    print("Build triton-opt in a separate directory; run check_t2.py with that binary.")


if __name__ == "__main__":
    main()
