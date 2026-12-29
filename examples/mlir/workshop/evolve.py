"""Lab 10: one protocol for new programs, separate old drivers for regression."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

from arrays import cli
from frontend import HERE
from native import CheckError, dump


CHANGES = {p.stem: p for p in sorted((HERE / "changes").glob("*.toy"))}


def regressions(track):
    # Exercise the old protocols with the same compiler. No v4 tree is substituted.
    for name in ("step", "edge", "higher", "twice", "unused"):
        yield "scalar.py", "compare", name
    if track == "arrays":
        for name in ("count", "indices", "prefix"):
            yield "arrays.py", "baseline", name
        for name in ("sweep", "renamed"):
            yield "arrays.py", "compare", name


def regress(argv):
    p = argparse.ArgumentParser(description="用同一个编译器重跑旧入口")
    p.add_argument("--regress", choices=("scalar", "arrays"), required=True)
    p.add_argument("--opt", required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    a = p.parse_args(argv)
    if a.command[:1] == ["--"]:
        a.command = a.command[1:]
    if not a.command:
        p.error("需要 -- 和个人编译命令")
    (HERE / "runs").mkdir(exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix="regress-", dir=HERE / "runs"))
    print("回归记录", root, flush=True)
    runs = []
    for script, stage, name in regressions(a.regress):
        cmd = [sys.executable, str(HERE / script), "--stage", stage, "--case", name,
               "--opt", a.opt, "--", *a.command]
        result = subprocess.run(cmd, capture_output=True, text=True)
        log = root / (name + ".log")
        log.write_text(result.stdout + result.stderr, encoding="utf-8")
        runs.append(dict(command=cmd, log=log.name, status=result.returncode))
        dump(root / "commands.json", runs)
        if result.returncode:
            raise CheckError(f"旧入口未通过 {name}，请查 {log}")
        print(script, name, "通过")
    print("旧入口抽查结束。请另行重跑自己的用例与新需求。")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--regress"]:
        try:
            regress(sys.argv[1:])
        except (CheckError, OSError) as error:
            sys.exit(f"[check] {error}")
    else:
        cli(CHANGES)
