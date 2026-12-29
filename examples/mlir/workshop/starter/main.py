"""Copy this directory. Keep stdout for the response, stderr for diagnostics."""
import json
from pathlib import Path
import subprocess
import sys


def emit(document, destination):
    # TODO: build one MLIR module from the binding tree.
    raise NotImplementedError("emit 尚未实现。请从自己的工程读取绑定树并生成模块。")


def rewrite(source, destination):
    tool = Path(__file__).resolve().parent / "runs" / "build" / "ws-opt"
    subprocess.run([tool, source, "--pass-pipeline=builtin.module(func.func(ws-cap))",
                    "--verify-each", "-o", destination], check=True)


def checked(document, output_dir, stage, mode):
    # For "dialect" return {"artifact": "program.mlir"}.
    # For "scalar" keep an IR checkpoint and return both paths.
    raise NotImplementedError(f"请实现 v2 {stage}{' ' + mode if mode else ''}，入口为 {document['entry']}")


def loops(document, output_dir, stage, mode):
    # Reuse your scalar pipeline. "recognize" only needs the IR and a decision.
    # "arrays" uses the same object + checkpoint response as "scalar".
    raise NotImplementedError(f"请实现 v3 {stage}，入口为 {document['entry']}")


def schedule(document, output_dir, mode, width):
    # Apply your schedule to the same candidate as in "dispatch".
    raise NotImplementedError(f"请实现 {mode}，分组宽度为 {width}")


def evolve(document, output_dir, stage, mode):
    # Implement the change you chose. Preserve the v1-v3 entries.
    raise NotImplementedError(f"请实现 v4 {stage} {mode}，入口为 {document['entry']}")


def main():
    request = json.load(sys.stdin)
    if request["version"] == 4 and request["stage"] in ("scalar", "arrays"):
        tree = json.loads(Path(request["input"]).read_text(encoding="utf-8"))
        return evolve(tree, Path(request["output_dir"]), request["stage"], request["mode"])
    if request["version"] == 3 and request["stage"] in ("scalar", "recognize", "arrays"):
        tree = json.loads(Path(request["input"]).read_text(encoding="utf-8"))
        if request.get("mode") in ("scheduled", "scheduled-trace"):
            return schedule(tree, Path(request["output_dir"]), request["mode"], request["width"])
        return loops(tree, Path(request["output_dir"]), request["stage"], request.get("mode"))
    if request["version"] == 2 and request["stage"] in ("dialect", "scalar"):
        tree = json.loads(Path(request["input"]).read_text(encoding="utf-8"))
        return checked(tree, Path(request["output_dir"]), request["stage"], request.get("mode"))
    if request["version"] != 1:
        raise ValueError("unknown protocol")
    src = Path(request["input"])
    dest = Path(request["output_dir"]) / "program.mlir"
    if request["stage"] == "emit":
        emit(json.loads(src.read_text(encoding="utf-8")), dest)
    elif request["stage"] == "rewrite":
        rewrite(src, dest)
    else:
        raise ValueError("unknown stage")
    return {"artifact": dest.name}


if __name__ == "__main__":
    try:
        print(json.dumps(main()))
    except (OSError, NotImplementedError, ValueError, subprocess.CalledProcessError) as error:
        print(json.dumps({"error": str(error)}, ensure_ascii=False))
