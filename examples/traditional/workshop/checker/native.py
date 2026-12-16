"""Compile a trusted assembly submission separately from its caller and observe it."""
import json
from pathlib import Path
import platform
import subprocess

from checker.graph import require
from checker.observe import expected

HOST = Path(__file__).resolve().parents[1] / "host"


def run(folder, *cmd, data=None):
    proc = subprocess.run(cmd, cwd=folder, text=True, capture_output=True, timeout=10, input=data)
    require(proc.returncode == 0, f"{' '.join(cmd)}: exit {proc.returncode} {proc.stderr[:600]}")
    return proc.stdout


def check(folder, asm, m, tests):
    require((platform.system(), platform.machine()) == ("Linux", "x86_64"),
            "native test requires Linux x86-64")
    require(len(m.args) <= 6, "at most six ABI arguments")
    require(isinstance(asm, str) and asm.strip(), "emit must return JSON string of GNU assembly")
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "f.s").write_text(asm + "\n", encoding="utf-8")
    run(folder, "gcc", "-c", "f.s", "-o", "f.o")
    info = run(folder, "readelf", "-Wsr", "f.o")
    (folder / "symbols.txt").write_text(info, encoding="utf-8")
    run(folder, "gcc", "-O2", "-c", str(HOST / "host.c"), "-o", "host.o")
    run(folder, "gcc", "-c", str(HOST / "caller.s"), "-o", "caller.o")
    run(folder, "gcc", "-no-pie", "-Wl,-z,noexecstack", "host.o", "caller.o", "f.o", "-o", "run")
    for i, t in enumerate(tests, 1):
        mem = t.get("memory", [])
        args = []
        for v, x in zip(m.params, t["args"]):
            if v in m.views:
                args.extend([f"p{x[0]}", f"i{x[1]}"])
            else:
                args.append(f"i{int(x)}")
        data = " ".join(map(str, [len(mem), *mem, *args, *(["i0"] * (6 - len(args)))])) + "\n"
        (folder / f"{i}.in").write_text(data, encoding="utf-8")
        got = run(folder, "./run", data=data)
        (folder / f"{i}.out").write_text(got, encoding="utf-8")
        require(json.loads(got) == expected(t), f"native #{i}: expected {expected(t)}, got {got}")
