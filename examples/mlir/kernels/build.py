"""Compile the four independent modules, keeping intermediate forms under runs/."""
from pathlib import Path
import subprocess
import shutil

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs"
TARGET = ["-mtriple=x86_64-pc-linux-gnu", "-mcpu=x86-64"]
RECORDS = ["expanded.mlir", "buffers.mlir", "destination.mlir", "panel-loops.mlir",
           "panel.ll", "panel.txt", "avx.txt", "requests.txt", "calls.txt", "contrast.txt", "whole.ll",
           "early-tensor.mlir", "early.mlir", "attention.ll", "attention.txt"]


def run(*args, source=None):
    return subprocess.run(args, input=source, cwd=RUN, text=True, check=True,
                          stdout=subprocess.PIPE).stdout


def stage(name, text):
    (RUN / name).write_text("\n".join(x.rstrip() for x in text.rstrip().splitlines()) + "\n")
    return text


def transform(text, *args):
    return run("mlir-opt", "--verify-each", *args, source=text)


def softmax():
    # Pass options use their own whitespace-separated syntax. Resolve the
    # library relative to RUN so spaces in the parent path cannot split it.
    decompose = ["--transform-preload-library=transform-library-paths=../decompose.mlir",
                 "--transform-interpreter", "--canonicalize", "--cse"]
    src = (ROOT / "softmax.mlir").read_text()
    graph = stage("expanded.mlir", transform(src, *decompose))
    passes = ["--one-shot-bufferize", "--buffer-deallocation-pipeline",
              "--convert-bufferization-to-memref", "--canonicalize", "--cse"]
    base = stage("buffers.mlir", transform(graph, *passes))
    # Move the same pass across the decomposition. contrast.py calls both controls.
    provide = "--eliminate-empty-tensors"
    stage("destination.mlir", transform(graph, provide, *passes))
    early = stage("early-tensor.mlir", transform(src, provide))
    stage("early.mlir", transform(early, *decompose, *passes))
    return base


def lower(name, src):
    loops = stage(name + "-loops.mlir", transform(src, "--inline", "--convert-linalg-to-loops",
                  "--canonicalize", "--cse"))
    llvm = stage(name + "-llvm.mlir", transform(loops, "--convert-vector-to-llvm",
                 "--expand-strided-metadata", "--lower-affine", "--convert-scf-to-cf",
                 "--convert-to-llvm", "--reconcile-unrealized-casts"))
    raw = run("mlir-translate", "--mlir-to-llvmir", source=llvm)
    ir = stage(name + ".ll", run("opt", "-S", "-passes=default<O2>", *TARGET,
               "-vectorize-slp=false", "-vectorize-loops=false", "-disable-loop-unrolling",
               "-o", "-", source=raw))

    def emit(*extra):
        return run("llc", "-O3", *TARGET, *extra, "-relocation-model=pic", "-o", "-", source=ir)

    asm = stage(name + ".txt", emit())
    if name == "panel":
        stage("avx.txt", emit("-mattr=+avx,+fma"))
    run("cc", "-x", "assembler", "-c", "-", "-o", name + ".o", source=asm)


def build():
    RUN.mkdir(exist_ok=True)
    for tool in ("mlir-opt", "mlir-translate", "opt", "llc"):
        if not shutil.which(tool) or "20.1.8" not in run(tool, "--version"):
            raise SystemExit("Expected LLVM/MLIR 20.1.8 in PATH: " + tool)
    lower("whole", softmax())
    for name in ("rows", "panel", "attention"):
        lower(name, (ROOT / (name + ".mlir")).read_text())
    run("cc", "-O2", "-shared", "-fPIC", "-Wl,--wrap=malloc,-z,defs", str(ROOT / "requests.c"),
        "whole.o", "rows.o", "panel.o", "attention.o", "-lm", "-o", "cases.so")
    return RUN / "cases.so"


def compare():
    for name in RECORDS:
        if (RUN / name).read_bytes() != (ROOT / "results" / name).read_bytes():
            raise SystemExit("Record differs: " + name + " (inspect both versions)")
    print(len(RECORDS), "records match")


if __name__ == "__main__":
    print(build())
