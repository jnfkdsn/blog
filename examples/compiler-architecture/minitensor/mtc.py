"""Compile one verified source file to a directory of readable stages and a CPU library."""
import argparse
import json
from pathlib import Path
from shutil import copyfile
from subprocess import run, CalledProcessError
from tempfile import TemporaryDirectory

from tools.binding import generate

ROOT = Path(__file__).resolve().parent
PASSES = ("--convert-scf-to-cf", "--convert-cf-to-llvm", "--convert-arith-to-llvm",
          "--convert-math-to-llvm",
          "--finalize-memref-to-llvm", "--convert-func-to-llvm", "--reconcile-unrealized-casts")


def compile_file(source, output, tool, *, program=None, opt="off"):
    dest = Path(output).resolve()
    tool = Path(tool).resolve()
    if dest.exists():
        raise FileExistsError(f"choose a new output directory: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        # Only publish a complete bundle. All actions read the same snapshot.
        path = Path(tmp) / "bundle"
        path.mkdir()
        copyfile(source, path / "source.mlir")

        def invoke(*args, save=None):
            if save:
                with (path / save).open("w") as f:
                    run(args, cwd=path, check=True, stdout=f)
            else:
                run(args, cwd=path, check=True)

        for action, name in (("verify", "typed.mlir"), ("graph", "graph.json")):
            invoke(tool, action, "source.mlir", save=name)
        graph = json.loads((path / "graph.json").read_text())
        if program is not None:
            if graph != program.graph:
                raise ValueError("serialized MLIR and front-end graph differ")
            (path / "call.json").write_text(json.dumps(program.schema, indent=2) + "\n")
        scratch = None
        if opt == "off":
            invoke(tool, "lower", "source.mlir", save="loops.mlir")
        else:
            invoke(tool, "schedule", "source.mlir", opt, "schedule.json", save="loops.mlir")
            scratch = json.loads((path / "schedule.json").read_text())["scratch"]
        (path / "binding.inc").write_text(generate(graph, scratch))
        invoke("mlir-opt", "loops.mlir", *PASSES, "-o", "llvm.mlir")
        invoke("mlir-translate", "--mlir-to-llvmir", "llvm.mlir", "-o", "kernel.ll")
        invoke("llc", "--fp-contract=off", "-O2", "-relocation-model=pic",
               "kernel.ll", "-o", "kernel.s")
        (path / "symbols.map").write_text("{ global: mt_run_v1; mt_graph_v1; local: *; };\n")
        invoke("cc", "-std=c11", "-O2", "-fPIC", "-shared", "-Wl,-z,defs",
               "-Wl,--version-script=symbols.map", "-I.", ROOT / "runtime/checked.c",
               "kernel.s", "-lm", "-o", "model.so")
        path.rename(dest)
    return graph


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--opt", choices=("off", "fuse", "pack", "tile", "auto"), default="off")
    cli.add_argument("-o", "--output", type=Path, required=True)
    cli.add_argument("--tool", type=Path, default=ROOT / "runs/build/mt-opt")
    args = cli.parse_args()
    try:
        result = compile_file(args.source, args.output, args.tool, opt=args.opt)
    except (CalledProcessError, OSError) as exc:
        cli.exit(1, f"{args.source}: {exc}\n")
    print(len(result["steps"]), "expressions, returns", result["returns"], "->", args.output / "model.so")
